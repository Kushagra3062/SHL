"""
Local Evaluation Harness — Milestone 7.

Parses markdown conversation traces from `eval/traces/`, replays them
against the FastAPI service (using TestClient by default or a base URL),
and computes metrics:
- Schema compliance
- Recall@10 for recommendations at each turn
- End of conversation flag correctness
- URL existence check in catalog.db
"""

import os
import sys
import re
import glob
import json
import argparse
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app
from app.retrieval import get_index

# ---------- Trace Parser ----------

def parse_trace_file(filepath: str) -> list[dict]:
    """
    Parse a markdown conversation trace file.
    Returns a list of turns, where each turn is:
    {
        "user_message": "...",
        "expected_recs": [{"name": "...", "url": "..."}],
        "expected_end_of_conversation": bool
    }
    """
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    turns = []
    # Split by Turn
    turn_blocks = re.split(r"### Turn \d+", content)
    for block in turn_blocks[1:]:
        # Extract user message (lines inside > blockquotes)
        user_msg_match = re.findall(r"^>\s*(.*)$", block, re.MULTILINE)
        user_message = " ".join(user_msg_match).strip()
        
        # Extract expected recommendations
        expected_recs = []
        lines = block.split("\n")
        for line in lines:
            if "|" in line and "http" in line:
                parts = [p.strip() for p in line.split("|") if p.strip()]
                # Typically format is: | # | Name | Test Type | Keys | Duration | Languages | URL |
                # The name is usually the second part (parts[1]), URL is parts[-1]
                if len(parts) >= 3:
                    name = ""
                    url = ""
                    for p in parts:
                        if p.startswith("http") or (p.startswith("<http") and p.endswith(">")):
                            url = p.strip("<>")
                        elif not p.isdigit() and not p.startswith("-") and not p.startswith("—") and len(p) > 2:
                            # Avoid test type codes like 'P' or 'K'
                            if p not in ["A", "B", "C", "D", "K", "P", "S", "A,S", "K,S", "P,C", "B,S", "B,P,S", "C,P"]:
                                if not name:
                                    name = p
                    if name and url:
                        expected_recs.append({"name": name, "url": url})
                        
        # Extract expected end of conversation
        expected_end = False
        end_match = re.search(r"end_of_conversation`:\s*\*\*(\w+)\*\*", block, re.IGNORECASE)
        if end_match:
            expected_end = end_match.group(1).lower() == "true"
            
        turns.append({
            "user_message": user_message,
            "expected_recs": expected_recs,
            "expected_end_of_conversation": expected_end
        })
        
    return turns


def evaluate_traces(client, trace_files: list[str]) -> dict:
    """Replay all trace files and calculate evaluation metrics."""
    idx = get_index()
    # Make sure index is loaded
    idx.load()
    
    total_recs_expected = 0
    total_recs_matched = 0
    total_turns = 0
    total_turns_correct_end = 0
    schema_compliant_count = 0
    invalid_url_count = 0
    
    trace_results = []
    
    for trace_file in trace_files:
        trace_name = Path(trace_file).name
        print(f"\nReplaying {trace_name}...")
        turns = parse_trace_file(trace_file)
        
        chat_history = []
        turn_results = []
        
        for turn_idx, turn in enumerate(turns, 1):
            total_turns += 1
            user_msg = turn["user_message"]
            chat_history.append({"role": "user", "content": user_msg})
            
            # Call API
            try:
                response = client.post("/chat", json={"messages": chat_history})
                if response.status_code != 200:
                    print(f"  Turn {turn_idx} failed with status {response.status_code}: {response.text}")
                    turn_results.append({"status": "failed", "error": response.text})
                    continue
                
                schema_compliant_count += 1
                data = response.json()
                reply = data.get("reply", "")
                actual_recs = data.get("recommendations", [])
                actual_end = data.get("end_of_conversation", False)
                
                # Append assistant reply to history for next turns
                chat_history.append({"role": "assistant", "content": reply})
                
                print(f"    Agent Reply: {reply[:100]}...")
                print(f"    Actual Recs: {len(actual_recs)}")
                
                # Verify URLs
                for rec in actual_recs:
                    url = rec.get("url", "")
                    if not idx.lookup_by_url(url):
                        print(f"  [WARNING] Invalid URL returned: {url}")
                        invalid_url_count += 1
                
                # Compare recommendations (Recall@10 calculation)
                expected_recs = turn["expected_recs"]
                matched_in_turn = 0
                
                if expected_recs:
                    # Clean/normalize expected names
                    expected_names = {r["name"].lower().strip() for r in expected_recs}
                    actual_names = {r["name"].lower().strip() for r in actual_recs}
                    
                    for name in expected_names:
                        # Allow substring matches or exact matches
                        if any(name in act or act in name for act in actual_names):
                            matched_in_turn += 1
                            
                    total_recs_expected += len(expected_names)
                    total_recs_matched += matched_in_turn
                    recall = matched_in_turn / len(expected_names) if expected_names else 1.0
                else:
                    recall = 1.0 if not actual_recs else 0.0
                    
                # Compare end of conversation
                expected_end = turn["expected_end_of_conversation"]
                end_correct = (expected_end == actual_end)
                if end_correct:
                    total_turns_correct_end += 1
                    
                print(f"  Turn {turn_idx}: Recall={recall:.2f} | EndCorrect={end_correct} | Recs={len(actual_recs)}/{len(expected_recs)}")
                turn_results.append({
                    "turn": turn_idx,
                    "expected_recs": expected_recs,
                    "actual_recs": actual_recs,
                    "recall": recall,
                    "end_correct": end_correct
                })
                
            except Exception as e:
                print(f"  Turn {turn_idx} crashed: {e}")
                turn_results.append({"status": "crashed", "error": str(e)})
                
        trace_results.append({
            "trace": trace_name,
            "turns": turn_results
        })
        
    overall_recall = total_recs_matched / total_recs_expected if total_recs_expected > 0 else 1.0
    end_flag_accuracy = total_turns_correct_end / total_turns if total_turns > 0 else 1.0
    schema_compliance = schema_compliant_count / total_turns if total_turns > 0 else 0.0
    
    return {
        "overall_recall": overall_recall,
        "end_flag_accuracy": end_flag_accuracy,
        "schema_compliance": schema_compliance,
        "invalid_urls": invalid_url_count,
        "total_turns": total_turns,
        "trace_results": trace_results
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="Base URL of deployed service. If not specified, runs in-memory via TestClient.")
    args = parser.parse_args()
    
    trace_files = sorted(glob.glob(str(PROJECT_ROOT / "eval" / "traces" / "C*.md")))
    if not trace_files:
        print("No trace files found in eval/traces/")
        sys.exit(1)
        
    print(f"Found {len(trace_files)} trace files.")
    
    if args.url:
        import httpx
        print(f"Running evaluation against remote URL: {args.url}")
        class RemoteClient:
            def __init__(self, base_url):
                self.base_url = base_url.rstrip("/")
            def post(self, path, json):
                r = httpx.post(f"{self.base_url}{path}", json=json, timeout=30.0)
                return r
        client = RemoteClient(args.url)
    else:
        print("Running evaluation locally in-memory via TestClient...")
        client = TestClient(app)
        
    results = evaluate_traces(client, trace_files)
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION HARNESS SUMMARY RESULTS")
    print("=" * 60)
    print(f"Total turns replayed:           {results['total_turns']}")
    print(f"Schema Compliance:              {results['schema_compliance']*100:.1f}%")
    print(f"Recall@10 on recommendations:   {results['overall_recall']*100:.1f}%")
    print(f"End-of-conversation Accuracy:   {results['end_flag_accuracy']*100:.1f}%")
    print(f"Invalid URLs (Hallucinations):  {results['invalid_urls']}")
    print("=" * 60)
    
    # Save results to runs directory
    runs_dir = PROJECT_ROOT / "eval" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    
    import datetime
    run_file = runs_dir / f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(run_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Detailed run results saved to {run_file}")


if __name__ == "__main__":
    main()
