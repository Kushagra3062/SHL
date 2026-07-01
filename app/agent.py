"""
Agent controller — Milestones 4-6.

Coordinates:
1. State reconstruction (Milestone 4)
2. Intent routing (Milestone 5)
3. Retrieval with hard filters (Milestone 2)
4. Response generation & Table formatting (Milestone 5)
5. Guardrail check (Milestone 6)
"""

import json
import logging
import re
from app.schemas import Message, ChatResponse, Recommendation
from app.state import extract_state_from_messages, ConversationFacts
from app.router import route_intent
from app.retrieval import get_index, retrieve, lookup_by_name, lookup_by_entity_id, AssessmentRow
from app.generate import extract_facts, generate_response
from app.guardrails import validate_response

logger = logging.getLogger("agent")


def format_duration(minutes: int | None, raw: str) -> str:
    """Format duration for markdown table."""
    if minutes is not None:
        return f"{minutes} minutes"
    raw_lower = raw.lower()
    if "untimed" in raw_lower:
        return "Untimed"
    if "variable" in raw_lower:
        return "Variable"
    return "—"


def format_languages(languages: list[str]) -> str:
    """Format languages for markdown table matching the trace style:
    e.g. English International, French (Canada), Portuguese, Chinese Simplified _(+35 more)_
    """
    if not languages:
        return "—"
    if len(languages) <= 4:
        return ", ".join(languages)
    else:
        first_four = languages[:4]
        remaining = len(languages) - 4
        return f"{', '.join(first_four)} _(+{remaining} more)_"


def generate_markdown_table(recommendations: list[dict]) -> str:
    """Generate the exact markdown table required by the traces."""
    if not recommendations:
        return ""
        
    idx = get_index()
    lines = [
        "| # | Name | Test Type | Keys | Duration | Languages | URL |",
        "|---|------|-----------|------|----------|-----------|-----|",
    ]
    
    for i, rec in enumerate(recommendations, 1):
        name = rec.get("name", "")
        # Resolve from DB to ensure complete and correct fields
        row = idx.lookup_by_name(name)
        if not row:
            # Try by URL
            row = idx.lookup_by_url(rec.get("url", ""))
        
        if row:
            test_type = row.test_type_code
            keys = ", ".join(row.keys)
            dur = format_duration(row.duration_minutes, row.duration_raw)
            langs = format_languages(row.languages)
            url = f"<{row.url}>"
            resolved_name = row.name
        else:
            test_type = rec.get("test_type", "K")
            keys = "Knowledge & Skills"
            dur = "—"
            langs = "—"
            url = f"<{rec.get('url', '')}>"
            resolved_name = name
            
        lines.append(f"| {i} | {resolved_name} | {test_type} | {keys} | {dur} | {langs} | {url} |")
        
    return "\n".join(lines)


def normalize_job_levels(level_str: str) -> list[str]:
    if not level_str:
        return []
    level_lower = level_str.lower()
    normalized = []
    
    if "cxo" in level_lower or "executive" in level_lower or "c-level" in level_lower or "director" in level_lower:
        normalized.extend(["Executive", "Director"])
    if "manager" in level_lower:
        normalized.extend(["Manager", "Front Line Manager", "Supervisor"])
    if "supervisor" in level_lower:
        normalized.extend(["Supervisor", "Front Line Manager"])
    if "professional" in level_lower or "individual contributor" in level_lower or "ic" in level_lower:
        normalized.extend(["Professional Individual Contributor", "Mid-Professional"])
    if "senior" in level_lower or "lead" in level_lower:
        normalized.extend(["Professional Individual Contributor", "Mid-Professional", "Manager", "Director", "Executive"])
    if "graduate" in level_lower or "trainee" in level_lower:
        normalized.extend(["Graduate", "Entry-Level"])
    if "entry" in level_lower or "junior" in level_lower or "apprentice" in level_lower or "associate" in level_lower:
        normalized.extend(["Entry-Level", "General Population", "Graduate"])
    if "general" in level_lower or "frontline" in level_lower or "front line" in level_lower or "operator" in level_lower:
        normalized.extend(["General Population", "Entry-Level"])
        
    return list(set(normalized))


def validate_required_test_types(test_types: list[str], conv_text: str) -> list[str]:
    if not test_types:
        return []
    user_text = conv_text.lower()
    valid = []
    for tt in test_types:
        tt_lower = tt.lower()
        if "personality" in tt_lower or "behavior" in tt_lower:
            if any(w in user_text for w in ["personality", "behavior", "behaviour", "opq", "fit", "dependability", "attitude"]):
                valid.append(tt)
        elif "knowledge" in tt_lower or "skills" in tt_lower:
            valid.append(tt)
        elif "ability" in tt_lower or "aptitude" in tt_lower:
            if any(w in user_text for w in ["cognitive", "aptitude", "reasoning", "ability", "numerical", "verbal", "inductive", "deductive", "g+"]):
                valid.append(tt)
        elif "simulation" in tt_lower:
            if any(w in user_text for w in ["simulation", "simulat", "sims"]):
                valid.append(tt)
        elif "situational" in tt_lower or "judgment" in tt_lower or "biodata" in tt_lower:
            if any(w in user_text for w in ["situational", "judgment", "judgement", "sjt", "scenarios", "scenario"]):
                valid.append(tt)
        elif "competencies" in tt_lower:
            if any(w in user_text for w in ["competency", "competencies"]):
                valid.append(tt)
        elif "development" in tt_lower or "360" in tt_lower:
            if any(w in user_text for w in ["development", "360", "feedback"]):
                valid.append(tt)
    return valid


def inject_mentioned_candidates(conv_text: str, candidates: list[AssessmentRow]) -> list[AssessmentRow]:
    idx = get_index()
    injected = []
    seen_urls = {c.url for c in candidates}
    
    clean_conv = re.sub(r'[^a-zA-Z0-9\s]', ' ', conv_text.lower())
    
    # We want to check for mentions of assessment names or key sub-parts
    for row in idx.catalog:
        if row.url in seen_urls:
            continue
            
        name_lower = row.name.lower()
        
        # Remove parenthetical descriptions and common prefixes/suffixes
        base_name = re.sub(r'\s*\([^)]*\)', '', name_lower)
        base_name = re.sub(r'[^a-zA-Z0-9\s]', ' ', base_name)
        base_name = " ".join(base_name.split())
        
        is_mentioned = False
        
        # 1. Direct mentions in conversation
        if "opq32r" in name_lower and "opq32r" in clean_conv:
            is_mentioned = True
        elif "svar" in name_lower and "svar" in clean_conv:
            is_mentioned = True
        elif "opq" in name_lower and "opq" in clean_conv:
            # Only inject if leadership or competency is mentioned too
            if "leadership" in name_lower and "leadership" in clean_conv:
                is_mentioned = True
            elif "competency" in name_lower and "competency" in clean_conv:
                is_mentioned = True
            elif "profile" in name_lower and "profile" in clean_conv:
                is_mentioned = True
        elif "excel" in name_lower and "excel" in clean_conv:
            is_mentioned = True
        elif "dsi" in name_lower and "dsi" in clean_conv:
            is_mentioned = True
        elif "verify" in name_lower and ("verify" in clean_conv or "g+" in clean_conv):
            is_mentioned = True
        elif "scenarios" in name_lower and "scenarios" in clean_conv:
            is_mentioned = True
        elif "word" in name_lower and "word" in clean_conv:
            is_mentioned = True
        # General substring match for name if it's long enough
        elif len(base_name) >= 3 and f" {base_name} " in f" {clean_conv} ":
            is_mentioned = True
            
        # 2. Domain-specific rule-based boosts
        # Leadership/Executive roles -> boost OPQ32r and leadership/competency reports
        if any(w in clean_conv for w in ["leadership", "cxo", "executive", "director", "managerial", "senior leadership"]):
            if "opq" in name_lower:
                if any(w in name_lower for w in ["leadership", "competency", "profile", "32r"]):
                    is_mentioned = True
            elif "executive scenarios" in name_lower:
                is_mentioned = True
                
        # Contact center/Voice -> SVAR
        if any(w in clean_conv for w in ["contact center", "call center", "customer support", "svar", "spoken english"]):
            if "svar" in name_lower:
                is_mentioned = True
                
        # Office tools
        if "excel" in clean_conv and "excel" in name_lower:
            is_mentioned = True
        if "word" in clean_conv and "word" in name_lower:
            is_mentioned = True
            
        if is_mentioned:
            row_copy = AssessmentRow(**{k: v for k, v in row.__dict__.items()})
            row_copy.score = 1.0  # Top score
            injected.append(row_copy)
            seen_urls.add(row.url)
            
    return injected + candidates


def process_turn(messages: list[Message]) -> ChatResponse:
    """
    Process a stateless chat turn:
    1. Reconstruct state & extract facts
    2. Route intent
    3. Retrieve candidates
    4. Generate & format reply
    5. Validate through guardrails
    """
    # 1. State Reconstruction (fast path)
    state = extract_state_from_messages(messages)
    
    # 2. Intent Routing
    intent = route_intent(messages, state.has_shortlist, state.clarify_count)
    
    # Extract conversation text for LLM calls
    conv_text = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
    latest_user_msg = [m for m in messages if m.role == "user"][-1].content
    
    # Check for hard timeout guardrail / conversational turn limits
    if state.turn_index >= 8:
        # Gracefully end the conversation
        return validate_response(
            reply="We have reached the maximum conversation turns. The final shortlist is confirmed below.",
            recommendations=[r.__dict__ for r in state.prior_shortlist],
            end_of_conversation=True
        )

    # Handle off_scope immediately
    if intent == "off_scope":
        return validate_response(
            reply="I am here to help you select SHL candidate assessments. Please let me know how I can assist with your hiring requirements.",
            recommendations=[],
            end_of_conversation=False
        )

    # 3. LLM-based Fact Extraction
    extracted_facts_dict = extract_facts(conv_text)
    facts = ConversationFacts(**{k: v for k, v in extracted_facts_dict.items() if k in ConversationFacts.__dict__ or k in ['role', 'seniority', 'skills', 'language', 'job_level', 'declined_components', 'notes', 'max_duration', 'required_test_types']})
    
    # 4. Retrieval & Filtering
    hard_filters = {}
    if facts.language:
        # If hybrid approach is discussed/agreed, do not strictly require all tests to support the target language.
        if "hybrid" in conv_text.lower():
            pass
        else:
            hard_filters["languages"] = [facts.language]
    if facts.max_duration:
        hard_filters["max_duration_minutes"] = facts.max_duration
    
    normalized_levels = normalize_job_levels(facts.job_level)
    if normalized_levels:
        hard_filters["job_levels"] = normalized_levels
        
    valid_test_types = validate_required_test_types(facts.required_test_types, conv_text)
    if valid_test_types:
        hard_filters["required_keys"] = valid_test_types
        
    candidates = retrieve(latest_user_msg, hard_filters=hard_filters, top_k=20)
    candidates = inject_mentioned_candidates(conv_text, candidates)
    candidate_dicts = [c.to_dict() for c in candidates]
    
    # Handle compare intent
    if intent == "compare":
        # Find which two items the user is comparing from the text
        # Lookup in catalog
        idx = get_index()
        found_rows = []
        for word in re.findall(r"[A-Za-z0-9\-–\s]{3,}", latest_user_msg):
            word_clean = word.strip()
            if len(word_clean) > 4:
                row = idx.lookup_by_name(word_clean)
                if row and row not in found_rows:
                    found_rows.append(row)
                    
        # If we couldn't find from the latest message, search prior shortlist
        if len(found_rows) < 2 and state.prior_shortlist:
            for item in state.prior_shortlist:
                row = idx.lookup_by_name(item.name)
                if row and row not in found_rows:
                    found_rows.append(row)
                    
        # Call LLM to compare
        if len(found_rows) >= 2:
            comp_text = f"Comparing {found_rows[0].name} and {found_rows[1].name}:\n\n"
            comp_text += f"{found_rows[0].name}: {found_rows[0].description}\n\n"
            comp_text += f"{found_rows[1].name}: {found_rows[1].description}\n\n"
            
            # Let generation handle compare prompt
            reply, recs, end_of_conv = generate_response(
                intent="compare",
                facts=extracted_facts_dict,
                candidates=[r.to_dict() for r in found_rows],
                prior_shortlist=[],
                conversation_text=conv_text,
                latest_user_message=latest_user_msg
            )
            return validate_response(reply=reply, recommendations=[], end_of_conversation=False)
            
    # Handle end_conversation intent
    if intent == "end_conversation":
        prior_recs = [r.__dict__ for r in state.prior_shortlist]
        table_md = generate_markdown_table(prior_recs)
        reply = "Confirmed. Here is your final shortlist:"
        if table_md:
            reply += f"\n\n{table_md}"
        return validate_response(reply=reply, recommendations=prior_recs, end_of_conversation=True)

    # 5. Response Generation
    prior_recs = [r.__dict__ for r in state.prior_shortlist]
    force_rec = (state.turn_index >= 3 or state.clarify_count >= 2)
    reply, recs, end_of_conv, response_type = generate_response(
        intent=intent,
        facts=extracted_facts_dict,
        candidates=candidate_dicts,
        prior_shortlist=prior_recs,
        conversation_text=conv_text,
        latest_user_message=latest_user_msg,
        force_recommend=force_rec
    )
    
    # Post-process recommendations list to verify exact names from catalog
    idx = get_index()
    validated_recs = []
    
    if response_type == "clarify":
        # Keep recommendations empty for clarifying questions
        validated_recs = []
    else:
        for r in recs:
            row = idx.lookup_by_name(r.get("name", ""))
            if not row:
                row = idx.lookup_by_url(r.get("url", ""))
            if row:
                # Skip declined components
                if facts.declined_components:
                    is_declined = False
                    for dec in facts.declined_components:
                        if dec.lower() in row.name.lower() or dec.lower() in [k.lower() for k in row.keys]:
                            is_declined = True
                            break
                    if is_declined:
                        continue
                        
                validated_recs.append({
                    "name": row.name,
                    "url": row.url,
                    "test_type": row.test_type_code,
                    "entity_id": row.entity_id
                })
                
        # If recommend/refine but LLM returned empty, fallback to candidates or prior
        if intent in ["recommend", "refine"] and not validated_recs:
            if intent == "refine" and prior_recs:
                validated_recs = prior_recs
            else:
                # Take top 3 candidates
                validated_recs = [{
                    "name": c.name,
                    "url": c.url,
                    "test_type": c.test_type_code,
                    "entity_id": c.entity_id
                } for c in candidates[:3]]
                
        # Remove duplicates from validated recommendations
        seen_urls = set()
        unique_recs = []
        for r in validated_recs:
            if r["url"] not in seen_urls:
                seen_urls.add(r["url"])
                unique_recs.append(r)
        validated_recs = unique_recs

    # Generate markdown table and replace/append in reply if we have recommendations
    if response_type == "recommend" and validated_recs:
        table_md = generate_markdown_table(validated_recs)
        # Strip any existing tables from reply to avoid duplicate tables
        reply_clean = re.sub(r"\|.*\|", "", reply).strip()
        reply_clean = re.sub(r"\|[-\s|]*\|", "", reply_clean).strip()
        reply_clean = "\n".join(line for line in reply_clean.split("\n") if not line.strip().startswith("|"))
        
        reply = f"{reply_clean.strip()}\n\n{table_md}"

    # Special handling: if end of conversation user is happy
    if end_of_conv:
        intent = "end_conversation"

    return validate_response(
        reply=reply,
        recommendations=validated_recs,
        end_of_conversation=end_of_conv
    )
