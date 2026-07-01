"""
Conversation state reconstruction — Milestone 4.

Since the API is stateless, every call must reconstruct context from `messages` alone.
We use a structured-extraction LLM call (temperature 0, small/fast model) to extract:
  - facts about the hiring need
  - prior shortlist from the last assistant recommendation
  - last agent intent

Also parses prior shortlists from assistant message content.
"""

import json
import re
import logging
from dataclasses import dataclass, field

from app.schemas import Message

logger = logging.getLogger("state")


@dataclass
class ConversationFacts:
    """Structured facts extracted from the conversation history."""
    role: str = ""              # e.g. "Java developer", "contact centre agent"
    seniority: str = ""         # e.g. "senior", "entry-level", "mid-level"
    skills: list[str] = field(default_factory=list)   # e.g. ["Python", "SQL", "Java"]
    language: str = ""          # language requirement (e.g. "Spanish", "French")
    job_level: str = ""         # SHL job level (e.g. "Graduate", "Manager")
    declined_components: list[str] = field(default_factory=list)  # things user wants removed
    notes: str = ""             # any other relevant context
    max_duration: int | None = None  # maximum duration in minutes if mentioned
    required_test_types: list[str] = field(default_factory=list)  # e.g. ["Personality & Behavior"]


@dataclass
class PriorShortlistItem:
    """An item from a previous recommendation shortlist."""
    entity_id: str = ""
    name: str = ""
    url: str = ""
    test_type: str = ""


@dataclass
class ConversationState:
    """Full reconstructed conversation state."""
    facts: ConversationFacts = field(default_factory=ConversationFacts)
    prior_shortlist: list[PriorShortlistItem] = field(default_factory=list)
    last_agent_intent: str = "null"  # clarify|recommend|refine|compare|refuse|null
    turn_index: int = 0              # 0-based index of the current user turn
    clarify_count: int = 0           # how many clarify turns in a row without a shortlist
    has_shortlist: bool = False       # whether any shortlist has been committed


def extract_state_from_messages(messages: list[Message]) -> ConversationState:
    """
    Extract conversation state from message history WITHOUT an LLM call.
    This is a fast, deterministic extraction that:
    1. Counts turns and tracks clarification count
    2. Extracts any prior shortlist from the last assistant message with recommendations
    3. Detects basic facts from the conversation text
    
    For the actual LLM-based fact extraction, see extract_facts_with_llm().
    """
    state = ConversationState()
    
    # Count user turns (0-based)
    user_turns = [m for m in messages if m.role == "user"]
    state.turn_index = len(user_turns)
    
    # Scan assistant messages for prior shortlists and intents
    for msg in reversed(messages):
        if msg.role == "assistant":
            # Try to detect shortlist in the content
            shortlist = _parse_shortlist_from_content(msg.content)
            if shortlist:
                state.prior_shortlist = shortlist
                state.has_shortlist = True
                break
    
    # Count consecutive clarifying questions (assistant messages with no shortlist)
    state.clarify_count = 0
    for msg in reversed(messages):
        if msg.role == "assistant":
            shortlist = _parse_shortlist_from_content(msg.content)
            if shortlist:
                break
            # Check if it was a clarifying question
            if "?" in msg.content:
                state.clarify_count += 1
        elif msg.role == "user":
            pass
    
    return state


def _parse_shortlist_from_content(content: str) -> list[PriorShortlistItem]:
    """
    Parse recommendation shortlist from an assistant message.
    We look for our structured JSON block or markdown table.
    """
    items = []
    
    # Try to find JSON-structured recommendations in the content
    # We embed recommendations as a special marker in assistant replies
    marker = "<!--RECS:"
    if marker in content:
        try:
            start = content.index(marker) + len(marker)
            end = content.index("-->", start)
            recs_json = content[start:end]
            recs = json.loads(recs_json)
            for r in recs:
                items.append(PriorShortlistItem(
                    entity_id=r.get("entity_id", ""),
                    name=r.get("name", ""),
                    url=r.get("url", ""),
                    test_type=r.get("test_type", ""),
                ))
            return items
        except (ValueError, json.JSONDecodeError):
            pass
    
    # Try to parse markdown table format
    # Look for rows like: | 1 | Name | Type | ... | URL |
    lines = content.split("\n")
    for line in lines:
        if "|" in line and "http" in line:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            if len(parts) >= 3:
                name = ""
                url = ""
                for p in parts:
                    p_clean = p.strip("<>")
                    if p_clean.startswith("http"):
                        url = p_clean
                    elif not p.isdigit() and not p.startswith("-") and not p.startswith("—") and len(p) > 2:
                        # Skip common test type codes
                        if p not in ["A", "B", "C", "D", "K", "P", "S", "A,S", "K,S", "P,C", "B,S", "B,P,S", "C,P"]:
                            if not name:
                                name = p
                if name and url:
                    items.append(PriorShortlistItem(name=name, url=url))
    
    return items


def build_facts_extraction_prompt(messages: list[Message]) -> str:
    """Build the prompt for LLM-based fact extraction."""
    conversation = "\n".join(
        f"{'USER' if m.role == 'user' else 'ASSISTANT'}: {m.content}"
        for m in messages
    )
    
    return f"""Analyze this conversation and extract structured facts about the hiring need.

CONVERSATION:
{conversation}

Return a JSON object with exactly these fields (use empty string/list for unknown):
{{
  "role": "the job role being hired for",
  "seniority": "seniority level mentioned (entry-level, mid-level, senior, manager, etc.)",
  "skills": ["list of technical or domain skills mentioned"],
  "language": "required assessment language if mentioned",
  "job_level": "SHL job level if inferable (Entry-Level, Graduate, Mid-Professional, Manager, etc.)",
  "declined_components": ["any assessment types or items the user wants removed"],
  "notes": "any other relevant context",
  "max_duration": null,
  "required_test_types": ["required assessment categories like Personality & Behavior, Simulations, etc."]
}}

Return ONLY the JSON, no other text."""
