"""
Retrieval test script — Milestone 2 acceptance check.
Runs 6 manual queries to sanity-check retrieval quality.
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.retrieval import get_index


def print_results(query: str, results, filters=None):
    print(f"\n{'='*80}")
    print(f"QUERY: {query}")
    if filters:
        print(f"FILTERS: {filters}")
    print(f"{'='*80}")
    if not results:
        print("  (no results)")
    for i, r in enumerate(results[:5], 1):
        print(f"  {i}. [{r.test_type_code:6s}] {r.name}")
        print(f"     Score={r.score:.4f}  Duration={r.duration_minutes}min  "
              f"Langs={r.languages[:2]}{'...' if len(r.languages)>2 else ''}")
        print(f"     Keys={r.keys}")
        print(f"     Levels={r.job_levels[:3]}{'...' if len(r.job_levels)>3 else ''}")


def main():
    idx = get_index()
    idx.load()

    # Test 1: Java developer mid-level
    results = idx.retrieve("Java developer mid-level")
    print_results("Java developer mid-level", results)

    # Test 2: Entry level contact centre agent Spanish
    results = idx.retrieve(
        "entry level contact centre agent Spanish",
        hard_filters={"languages": ["Spanish"]}
    )
    print_results("entry level contact centre agent Spanish", results,
                  {"languages": ["Spanish"]})

    # Test 3: Senior manager personality assessment
    results = idx.retrieve(
        "senior manager personality and leadership assessment",
        hard_filters={"required_keys": ["Personality & Behavior"]}
    )
    print_results("senior manager personality and leadership assessment", results,
                  {"required_keys": ["Personality & Behavior"]})

    # Test 4: Python developer coding simulation
    results = idx.retrieve(
        "Python developer coding simulation test",
        hard_filters={"required_keys": ["Simulations"]}
    )
    print_results("Python developer coding simulation test", results,
                  {"required_keys": ["Simulations"]})

    # Test 5: Graduate numerical and verbal reasoning
    results = idx.retrieve(
        "graduate numerical and verbal reasoning aptitude test",
        hard_filters={"job_levels": ["Graduate"], "required_keys": ["Ability & Aptitude"]}
    )
    print_results("graduate numerical and verbal reasoning", results,
                  {"job_levels": ["Graduate"], "required_keys": ["Ability & Aptitude"]})

    # Test 6: Short test under 15 minutes for data entry skills
    results = idx.retrieve(
        "data entry skills assessment typing",
        hard_filters={"max_duration_minutes": 15}
    )
    print_results("data entry skills (max 15 min)", results,
                  {"max_duration_minutes": 15})

    # Test 7: Direct lookup by name
    print(f"\n{'='*80}")
    print("DIRECT LOOKUP: OPQ32r")
    r = idx.lookup_by_name("OPQ32r")
    if r:
        print(f"  Found: {r.name} ({r.entity_id}) — {r.test_type_code}")
        print(f"  URL: {r.url}")
    else:
        print("  Not found")

    # Try a fuzzy variant
    print("\nDIRECT LOOKUP: Verify Interactive - Numerical Ability")
    r = idx.lookup_by_name("Verify Interactive - Numerical Ability")
    if r:
        print(f"  Found: {r.name} ({r.entity_id}) — {r.test_type_code}")
    else:
        print("  Not found (trying partial match...)")
        # Search instead
        results = idx.retrieve("Verify Interactive Numerical Ability", top_k=3)
        for res in results:
            print(f"    → {res.name} (score={res.score:.4f})")


if __name__ == "__main__":
    main()
