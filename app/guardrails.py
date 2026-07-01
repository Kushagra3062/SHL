"""
Guardrails / validation layer — Milestone 6.

Every generated response passes through these checks before being returned:
1. URL validation against catalog.db
2. Recommendation count clamping (0 or 1-10)
3. Full Pydantic validation
4. Logging of all interventions
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import ChatResponse, Recommendation
from app.retrieval import get_index

# ---------- Logging ----------
PROJECT_ROOT = Path(__file__).parent.parent
LOG_FILE = PROJECT_ROOT / "logs" / "guardrail_events.jsonl"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("guardrails")


def _log_event(event_type: str, details: dict):
    """Append a guardrail intervention event to the JSONL log."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        **details,
    }
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write guardrail log: {e}")


def validate_response(
    reply: str,
    recommendations: list[dict],
    end_of_conversation: bool,
) -> ChatResponse:
    """
    Validate and sanitize a generated response before returning it.
    
    Args:
        reply: The text reply from the agent
        recommendations: List of recommendation dicts with name, url, test_type
        end_of_conversation: Whether this is the end of conversation
    
    Returns:
        A validated ChatResponse, or a safe fallback if validation fails.
    """
    idx = get_index()
    valid_urls = idx.get_all_urls()

    # 1. Validate URLs — drop any recommendation whose URL isn't in catalog.db
    validated_recs = []
    for rec in recommendations:
        url = rec.get("url", "")
        if url in valid_urls:
            validated_recs.append(rec)
        else:
            _log_event("dropped_invalid_url", {
                "url": url,
                "name": rec.get("name", "unknown"),
                "reason": "URL not found in catalog.db",
            })
            logger.warning(f"Dropped recommendation with invalid URL: {url}")

    # 2. Clamp recommendation count to 0 or [1, 10]
    if len(validated_recs) > 10:
        dropped = validated_recs[10:]
        validated_recs = validated_recs[:10]
        _log_event("clamped_recommendation_count", {
            "original_count": len(validated_recs) + len(dropped),
            "clamped_to": 10,
            "dropped_names": [r.get("name", "") for r in dropped],
        })

    # 3. Build Pydantic model
    try:
        rec_models = [
            Recommendation(
                name=r.get("name", ""),
                url=r.get("url", ""),
                test_type=r.get("test_type", ""),
            )
            for r in validated_recs
        ]

        response = ChatResponse(
            reply=reply,
            recommendations=rec_models,
            end_of_conversation=end_of_conversation,
        )
        return response

    except Exception as e:
        _log_event("validation_failure", {
            "error": str(e),
            "reply_preview": reply[:200],
        })
        logger.error(f"Pydantic validation failed: {e}")
        # Fall back to safe minimal response
        return _safe_fallback()


def _safe_fallback() -> ChatResponse:
    """Return a safe minimal response that won't crash the harness."""
    return ChatResponse(
        reply="I apologize, but I encountered a temporary issue processing your request. Could you please try again?",
        recommendations=[],
        end_of_conversation=False,
    )
