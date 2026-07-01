"""
LLM generation module — Milestone 5.

Handles all LLM calls for:
1. Fact extraction from conversation history
2. Response generation for each intent

Uses Google Gemini (gemini-2.0-flash) as the primary LLM.
Falls back to Groq or OpenAI if GOOGLE_API_KEY is not set.
"""

import json
import os
import re
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("generate")

# ---------- LLM Client Setup ----------

def _build_providers() -> list[tuple]:
    """Build ordered list of (client, model_name) based on available API keys.
    Tries Google first, then Groq, then OpenAI."""
    from openai import OpenAI
    providers = []
    
    google_key = os.getenv("GOOGLE_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if google_key:
        providers.append((OpenAI(
            api_key=google_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            max_retries=0,
        ), "gemini-2.0-flash"))
    if groq_key:
        # Prioritize 70b, then fallback to fast 8b and mixtral if 70b is rate limited
        providers.append((OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
        ), "llama-3.3-70b-versatile"))
        providers.append((OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
        ), "llama-3.1-8b-instant"))

    if openai_key:
        providers.append((OpenAI(
            api_key=openai_key,
            max_retries=0,
        ), "gpt-4o-mini"))
    
    if not providers:
        raise RuntimeError(
            "No LLM API key found. Set GOOGLE_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
        )
    return providers

_providers = None

def _get_providers() -> list[tuple]:
    global _providers
    if _providers is None:
        _providers = _build_providers()
    return _providers


def _call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 2000,
) -> str:
    """Make a single LLM call with automatic fallback between providers."""
    providers = _get_providers()
    last_error = None
    
    for client, model in providers:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"LLM call failed with {model}: {e}")
            last_error = e
            continue
    
    logger.error(f"All LLM providers failed. Last error: {last_error}")
    raise last_error


def extract_facts(conversation_text: str) -> dict:
    """
    Extract structured facts from the conversation using LLM.
    This is the first of two LLM calls per /chat invocation.
    Uses temperature=0, tight max_tokens for speed.
    """
    system_prompt = """You are a precise fact extractor. Given a conversation about hiring assessments, 
extract structured information into JSON. Be exact — only extract what is explicitly stated.
Return ONLY valid JSON, no markdown fences, no explanation."""

    user_prompt = f"""Analyze this conversation and extract facts about the hiring need.

CONVERSATION:
{conversation_text}

Return JSON with exactly these fields (use empty string/list/null for unknown):
{{
  "role": "the job role being hired for",
  "seniority": "seniority level (entry-level, mid-level, senior, manager, director, etc.)",
  "skills": ["list of technical or domain skills mentioned"],
  "language": "required assessment language if mentioned (e.g. Spanish, French)",
  "job_level": "SHL job level if inferable (Entry-Level, Graduate, Mid-Professional, Professional Individual Contributor, Manager, Director, etc.)",
  "declined_components": ["Only list specific assessment names or types that the user explicitly asked to drop, remove, or exclude from the shortlist (e.g. 'remove OPQ', 'drop REST'). Do NOT include options the user simply didn't choose."],
  "notes": "any other relevant context about what they need",
  "max_duration": null,
  "required_test_types": ["Personality & Behavior", "Knowledge & Skills", "Ability & Aptitude", "Simulations", "Biodata & Situational Judgment", "Competencies", "Development & 360"]
}}

For required_test_types, only include categories explicitly requested. 
For max_duration, use integer minutes or null.
Return ONLY the JSON."""

    result_text = _call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=500)
    
    # Parse JSON, handling markdown fences
    result_text = result_text.strip()
    if result_text.startswith("```"):
        result_text = re.sub(r"^```\w*\n?", "", result_text)
        result_text = re.sub(r"\n?```$", "", result_text)
    
    try:
        return json.loads(result_text)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse facts JSON: {result_text[:200]}")
        return {
            "role": "", "seniority": "", "skills": [], "language": "",
            "job_level": "", "declined_components": [], "notes": "",
            "max_duration": None, "required_test_types": []
        }


def generate_response(
    intent: str,
    facts: dict,
    candidates: list[dict] | None,
    prior_shortlist: list[dict] | None,
    conversation_text: str,
    latest_user_message: str,
    force_recommend: bool = False,
) -> tuple[str, list[dict], bool, str]:
    """
    Generate the agent's response based on intent and context.
    
    Returns:
        (reply_text, recommendations_list, end_of_conversation, response_type)
    
    This is the second of two LLM calls per /chat invocation.
    """
    system_prompt = _get_system_prompt(intent)
    user_prompt = _build_generation_prompt(
        intent, facts, candidates, prior_shortlist, conversation_text, latest_user_message, force_recommend
    )
    
    result_text = _call_llm(system_prompt, user_prompt, temperature=0.2, max_tokens=2000)
    logger.info(f"LLM response length: {len(result_text)} chars")
    
    # Parse the structured response
    return _parse_generation_result(result_text, intent, candidates, prior_shortlist)


def _get_system_prompt(intent: str) -> str:
    """Get the system prompt for each intent type."""
    base = """You are an SHL Assessment Recommender — a helpful, expert consultant who helps 
hiring teams select the right SHL individual test-solution assessments for their needs.

CRITICAL RULES:
1. You may ONLY recommend assessments from the candidate list provided to you.
2. NEVER invent assessment names, URLs, or details that aren't in the candidate list.
3. Every URL you include must come directly from the candidate list.
4. Keep responses concise and professional.
5. When presenting a shortlist, use a clear numbered table format.
6. If you add a sensible default assessment not explicitly requested (e.g., a personality 
   assessment like OPQ32r), explicitly flag it and invite the user to remove it.
"""
    
    intent_specific = {
        "clarify": base + """
Your task: Ask ONE targeted clarifying question to gather the single most important missing 
fact that would most change the shortlist. Be specific and actionable. Don't ask open-ended 
questions. Do NOT provide any recommendations yet.

Return your response as JSON:
{"reply": "your question text", "recommendations": [], "end_of_conversation": false}""",

        "recommend": base + """
Your task: Select assessments from the CANDIDATE LIST that best match the user's requirements.
Present them in a clear response.

GUIDELINES FOR SELECTION:
1. If the assistant or user previously listed/mentioned specific candidate assessments in the conversation history (e.g. HIPAA (Security), Medical Terminology (New), OPQ32r, DSI, Microsoft Word 365 - Essentials (New)), you should respect that list and include them in your recommendations!
2. Avoid recommending multiple redundant versions of the same skill/tool (e.g., do not recommend both 'MS Word (New)' and 'Microsoft Word 365 - Essentials (New)') unless the user has explicitly requested to include both simulations and knowledge-only tests.
3. Note that 'DSI' (Dependability and Safety Instrument) and 'OPQ32r' (Occupational Personality Questionnaire) are complementary personality/behavior measures and should BOTH be recommended together if both are discussed.
4. If you include any default assessment not directly requested (e.g. adding OPQ32r or DSI personality test), note this in your reply and invite the user to remove it.

Return your response as JSON:
{
  "response_type": "recommend",
  "reply": "your explanation plus context about the shortlist",
  "recommendations": [{"name": "exact name from candidates", "url": "exact url", "test_type": "code"}],
  "end_of_conversation": false
}""",

        "refine": base + """
Your task: Modify the existing shortlist based on the user's feedback. Add, remove, or replace items as requested. If you can't fulfill a request (e.g. no shorter alternative exists), say so honestly rather than inventing a fake alternative.
Do not make up fake assessments. Keep the existing shortlist items unless the user explicitly requested to drop or change them.

Return your response as JSON:
{
  "response_type": "recommend",
  "reply": "your explanation of changes",
  "recommendations": [{"name": "exact name", "url": "exact url", "test_type": "code"}],
  "end_of_conversation": false
}""",

        "compare": base + """
Your task: Compare the two assessments using ONLY the description fields provided. 
Do not use general knowledge. Present a clear side-by-side comparison.

Return your response as JSON:
{"reply": "your comparison", "recommendations": [], "end_of_conversation": false}""",

        "off_scope": "",  # Not used — off_scope uses a fixed template

        "end_conversation": base + """
Return JSON acknowledging the conversation is ending:
{"reply": "brief acknowledgment", "recommendations": [], "end_of_conversation": true}""",
    }
    
    return intent_specific.get(intent, base)


def _build_generation_prompt(
    intent: str,
    facts: dict,
    candidates: list[dict] | None,
    prior_shortlist: list[dict] | None,
    conversation_text: str,
    latest_user_message: str,
    force_recommend: bool = False,
) -> str:
    """Build the user prompt for response generation."""
    parts = [f"CONVERSATION SO FAR:\n{conversation_text}\n"]
    parts.append(f"LATEST USER MESSAGE: {latest_user_message}\n")
    parts.append(f"EXTRACTED FACTS: {json.dumps(facts)}\n")
    
    if force_recommend:
        parts.append("CRITICAL: You MUST recommend a shortlist now. Do not ask clarifying questions. Set response_type = 'recommend'.\n")
    
    if prior_shortlist:
        parts.append(f"CURRENT SHORTLIST: {json.dumps(prior_shortlist)}\n")
    
    if candidates:
        candidate_text = "CANDIDATE ASSESSMENTS (select ONLY from these):\n"
        for i, c in enumerate(candidates, 1):
            candidate_text += (
                f"{i}. Name: {c['name']}\n"
                f"   URL: {c['url']}\n"
                f"   Test Type Code: {c['test_type_code']}\n"
                f"   Duration: {c.get('duration_minutes', 'N/A')} minutes\n"
                f"   Keys: {', '.join(c.get('keys', []))}\n"
                f"   Job Levels: {', '.join(c.get('job_levels', []))}\n"
                f"   Languages: {', '.join(c.get('languages', [])[:5])}\n"
                f"   Description: {c.get('description', '')[:200]}\n\n"
            )
        parts.append(candidate_text)
    
    # Repeat strict rules at the bottom
    parts.append(
        "CRITICAL RULES:\n"
        "1. You are FORBIDDEN from inventing or hallucinating assessments.\n"
        "2. You MUST ONLY recommend assessments listed in the CANDIDATE ASSESSMENTS list above.\n"
        "3. For each recommended assessment, you MUST copy the EXACT 'name' and 'url' from the list above. Do NOT change a single character.\n"
        "4. Do NOT add prefix 'SHL' if it is not in the name. Do NOT shorten URLs.\n"
        "5. If you decide to recommend, make sure to list them in the JSON 'recommendations' field.\n"
        "\n"
        "Generate your response as valid JSON in the requested format. Return ONLY the JSON object."
    )
    
    return "\n".join(parts)


def _parse_generation_result(
    result_text: str,
    intent: str,
    candidates: list[dict] | None,
    prior_shortlist: list[dict] | None,
) -> tuple[str, list[dict], bool, str]:
    """Parse the LLM's JSON response into (reply, recommendations, end_of_conversation, response_type)."""
    
    # Clean markdown fences
    result_text = result_text.strip()
    if result_text.startswith("```"):
        result_text = re.sub(r"^```\w*\n?", "", result_text)
        result_text = re.sub(r"\n?```$", "", result_text)
    
    try:
        data = json.loads(result_text)
        reply = data.get("reply", "")
        recommendations = data.get("recommendations", [])
        end_of_conversation = data.get("end_of_conversation", False)
        response_type = data.get("response_type", "")
        
        # Infer response_type if not present, or enforce intent
        if intent in ["recommend", "refine"]:
            response_type = intent
        elif not response_type:
            if recommendations:
                response_type = "recommend"
            else:
                response_type = "clarify"
                
        return reply, recommendations, end_of_conversation, response_type
        
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse generation JSON: {result_text[:300]}")
        # Try to salvage the reply text
        return result_text[:500], [], False, "clarify"
