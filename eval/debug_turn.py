import sys
import json
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

from app.schemas import Message
from app.agent import process_turn
from app.retrieval import get_index
from app.generate import _get_providers, extract_facts

def debug():
    get_index().load()
    
    # Simulate C1 Turn 3 history
    messages = [
        Message(role="user", content="We need a solution for senior leadership."),
        Message(role="assistant", content="To build a shortlist of assessments for senior leadership, I need to know what specific skills or competencies you would like to evaluate. For example, are you looking for assessments that focus on leadership potential, personality traits, or business acumen?"),
        Message(role="user", content="The pool consists of CXOs, director-level postions; people with more than 15 years of experience."),
        Message(role="assistant", content="To build a shortlist of assessments for senior leadership, I need to know whether you are looking to use these assessments for Selection or Development purposes. Please let me know so I can provide a more tailored recommendation."),
        Message(role="user", content="Selection — comparing candidates against a leadership benchmark.")
    ]
    
    print("Processing Turn...")
    from app.state import extract_state_from_messages
    from app.router import route_intent
    state = extract_state_from_messages(messages)
    intent = route_intent(messages, state.has_shortlist, state.clarify_count)
    print(f"Routed Intent: {intent}")
    conv_text = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
    extracted_facts_dict = extract_facts(conv_text)
    print(f"Extracted Facts: {json.dumps(extracted_facts_dict, indent=2)}")
    
    response = process_turn(messages)
    print("\n=== AGENT RESPONSE ===")
    print(f"Reply:\n{response.reply}")
    print(f"Recs: {response.recommendations}")
    print(f"EndOfConv: {response.end_of_conversation}")

if __name__ == "__main__":
    debug()
