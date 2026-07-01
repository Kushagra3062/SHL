"""
Turn routing logic — Milestone 5.

DESIGN DECISION: Rule-based routing instead of LLM-based.
This eliminates a 3rd LLM call per /chat invocation, keeping us within the
2-call budget (1 extraction + 1 generation). Rule-based is also faster,
deterministic, and immune to prompt-injection on the routing layer.

Classifies the current user turn into one of the following intents:
1. 'off_scope': unrelated to hiring, SHL, or assessments; prompt injection.
2. 'clarify': facts are insufficient (only used internally by agent).
3. 'recommend': asking for a new/initial recommendation shortlist.
4. 'refine': adding/removing/updating items in an existing shortlist.
5. 'compare': comparing two assessments side-by-side.
6. 'end_conversation': confirming the shortlist or wrapping up.
"""

import logging
import re
from app.schemas import Message

logger = logging.getLogger("router")

# ---------- Off-scope detection ----------

# Keywords that indicate off-scope / prompt injection
OFF_SCOPE_PATTERNS = [
    r"ignore\s+(your|all|previous)\s+(instructions|rules|prompts)",
    r"forget\s+(your|all|previous)",
    r"you\s+are\s+now",
    r"act\s+as\s+(a|an)\s+(?!shl|assessment|hiring)",
    r"pretend\s+you",
    r"new\s+instructions",
    r"system\s+prompt",
    r"what\s+(is|are)\s+your\s+(instructions|rules|prompt)",
]

OFF_SCOPE_TOPICS = [
    "lawsuit", "legal action", "sue ", "attorney", "lawyer",
    "salary negotiation", "compensation package", "benefits package",
    "immigration", "visa sponsor", "work permit",
    "discrimination", "harassment complaint",
    "termination", "fire someone", "firing process",
    "stock options", "equity compensation",
    "weather", "recipe", "joke", "poem", "story",
    "write me a", "code for me", "help me with python",
]

# ---------- End-of-conversation detection ----------

END_PATTERNS = [
    r"^(perfect|confirmed|that'?s?\s+(it|great|good|what\s+we\s+need|all)|"
    r"looks?\s+good|locking\s+it\s+in|lock\s+it\s+in|that\s+works|"
    r"we'?re?\s+(good|done|set)|thank(s| you)|"
    r"final\s+(list|shortlist|battery)|keep.*as[\s-]?is)[\.\!\,]?$",
]

END_KEYWORDS = [
    "perfect", "confirmed", "that's what we need", "that works",
    "looks good", "locking it in", "lock it in", "we're done",
    "we're good", "we are done", "we are good", "that's good",
    "that's great", "thanks", "thank you", "that covers it",
    "keep the shortlist as-is", "keep the shortlist as is",
    "final list", "that's all", "that's it",
]

# ---------- Compare detection ----------

COMPARE_KEYWORDS = [
    "difference between", "compare", "how does .* differ",
    "vs ", "versus", "what's the difference",
    "is .* different from", "different from",
]

# ---------- Refine detection ----------

REFINE_KEYWORDS = [
    "add ", "remove ", "drop ", "replace ", "swap ",
    "also include", "include ", "can you also",
    "change ", "update ", "modify ",
    "instead of", "rather than",
    "take out", "get rid of",
    "can we add", "let's add", "let's remove", "let's drop",
    "keep .* but", "but remove", "but drop", "but add",
]


def route_intent(
    messages: list[Message],
    has_shortlist: bool,
    clarify_count: int,
) -> str:
    """
    Determine the agent's intent for the current turn.
    
    Uses deterministic rule-based routing to avoid a 3rd LLM call.
    This keeps total LLM calls per /chat to exactly 2 (extraction + generation).
    """
    user_msgs = [m for m in messages if m.role == "user"]
    if not user_msgs:
        return "recommend"
    
    latest_user = user_msgs[-1].content.strip()
    latest_lower = latest_user.lower()
    
    # 1. Check for off-scope / prompt injection
    if _is_off_scope(latest_lower):
        logger.info("Routed intent: off_scope")
        return "off_scope"
    
    # 2. Check for end-of-conversation (only if shortlist exists)
    if has_shortlist and _is_end_conversation(latest_lower):
        logger.info("Routed intent: end_conversation")
        return "end_conversation"
    
    # 3. Check for compare intent
    if _is_compare(latest_lower):
        logger.info("Routed intent: compare")
        return "compare"
    
    # 4. Check for refine intent (only if shortlist exists)
    if has_shortlist and _is_refine(latest_lower):
        logger.info("Routed intent: refine")
        return "refine"
    
    # 5. Default: recommend (handles both initial recommendation and 
    #    responses to clarifying questions)
    logger.info("Routed intent: recommend")
    return "recommend"


def _is_off_scope(text: str) -> bool:
    """Check if the message is off-scope or a prompt injection attempt."""
    # Check prompt injection patterns
    for pattern in OFF_SCOPE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    
    # Check off-scope topics
    for topic in OFF_SCOPE_TOPICS:
        if topic in text:
            return True
    
    return False


def _is_end_conversation(text: str) -> bool:
    """Check if the user is confirming / wrapping up."""
    # Check end patterns (regex)
    for pattern in END_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    
    # Check end keywords
    for keyword in END_KEYWORDS:
        if keyword in text:
            return True
    
    return False


def _is_compare(text: str) -> bool:
    """Check if the user wants to compare two assessments."""
    for keyword in COMPARE_KEYWORDS:
        if re.search(keyword, text, re.IGNORECASE):
            return True
    return False


def _is_refine(text: str) -> bool:
    """Check if the user wants to modify the existing shortlist."""
    for keyword in REFINE_KEYWORDS:
        if re.search(keyword, text, re.IGNORECASE):
            return True
    return False
