"""
Catalog ingestion & normalization pipeline.

Filter rule for Individual Test Solutions vs Job Solutions:
  - Job Solutions are identified by the following criteria:
    1. Names containing "Job-Focused Assessment" or "Focus 8.0" patterns in description
       (these are pre-packaged bundles spanning broad job levels)
    2. Items whose ONLY key is "Assessment Exercises" (centre exercise bundles, not individual tests)
    3. Items with "Report" in the name that have NO duration (report add-ons, not standalone tests)
    4. Items with description containing "Job-Focused Assessment" (explicit job solution markers)
  
  All remaining items with status "ok" are treated as Individual Test Solutions.

Code mapping (deterministic lookup table):
  - "Ability & Aptitude"            -> A
  - "Biodata & Situational Judgment"-> B
  - "Competencies"                  -> C
  - "Development & 360"             -> D
  - "Knowledge & Skills"            -> K
  - "Personality & Behavior"        -> P
  - "Simulations"                   -> S
  - "Assessment Exercises"          -> (excluded from code; items with ONLY this key are filtered out)
"""

import json
import sqlite3
import re
import os
import sys
from collections import Counter
from pathlib import Path

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "shl_product_catalog.json"
PROCESSED_JSON = PROJECT_ROOT / "data" / "processed" / "catalog.json"
PROCESSED_DB = PROJECT_ROOT / "data" / "processed" / "catalog.db"
FILTER_LOG = PROJECT_ROOT / "data" / "raw" / "filter_log.json"

# ---------- Deterministic code lookup table ----------
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# "Assessment Exercises" is NOT mapped — items whose only key is this are filtered out.
# If an item has Assessment Exercises PLUS other keys, the item is kept and
# Assessment Exercises is simply ignored in the code derivation.


def parse_duration_minutes(duration_str: str) -> int | None:
    """Extract integer minutes from a duration string like '30 minutes' or 'max 45'.
    Returns None for 'Variable', 'Untimed', 'N/A', empty, etc."""
    if not duration_str:
        return None
    # Try to find a number
    m = re.search(r"(\d+)", duration_str)
    if m:
        return int(m.group(1))
    return None


def derive_test_type_code(keys: list[str]) -> str:
    """Map each key to its single-letter code, join with commas in catalog order."""
    codes = []
    for k in keys:
        code = KEY_TO_CODE.get(k)
        if code:
            codes.append(code)
    return ",".join(codes)


def is_job_solution(record: dict) -> tuple[bool, str]:
    """
    Returns (True, reason) if the record is a Job Solution / bundle / report-addon,
    or (False, '') if it's an Individual Test Solution.
    
    Filter rules (explicit, documented):
    1. Name ends with "Solution" -> pre-packaged Job Solution bundle (e.g. "Customer Service Phone Solution")
    2. Only key is "Assessment Exercises" with no other keys -> exercise bundle, not individual test
    3. Name ends with "Report" AND has no parseable duration AND description just repeats the name
       -> report add-on for another product, not a standalone test
    """
    name = record.get("name", "")
    desc = record.get("description", "")
    keys = record.get("keys", [])
    duration = record.get("duration", "")
    
    # Rule 1: Job Solution bundles ending in "Solution"
    if name.strip().endswith("Solution"):
        return True, "Name ends with 'Solution' (pre-packaged Job Solution bundle)"
    
    # Rule 2: Only key is "Assessment Exercises"
    if keys == ["Assessment Exercises"]:
        return True, "Only key is 'Assessment Exercises' (assessment centre exercise bundle)"
    
    # Rule 3: Report add-ons — name contains "Report" AND no duration AND short/echo description
    if "Report" in name and not duration:
        # Check if description is just the name or very short (< 60 chars) echoing the name
        if desc.strip() == name.strip() or len(desc.strip()) < 60:
            return True, f"Report add-on with no duration and minimal description"
    
    return False, ""


def build():
    # 1. Load raw catalog
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        raw_text = f.read()
    raw_catalog = json.loads(raw_text, strict=False)
    
    total_raw = len(raw_catalog)
    print(f"Loaded {total_raw} records from raw catalog")
    
    # Print sample record for schema inspection
    print("\n=== SAMPLE RECORD (first) ===")
    print(json.dumps(raw_catalog[0], indent=2)[:800])
    
    # 2. Filter to Individual Test Solutions
    kept = []
    excluded = []
    filter_reasons = Counter()
    
    for rec in raw_catalog:
        # Skip non-ok status
        if rec.get("status") != "ok":
            reason = f"Non-ok status: {rec.get('status')}"
            excluded.append({"entity_id": rec["entity_id"], "name": rec["name"], "reason": reason})
            filter_reasons[reason] += 1
            continue
        
        is_job, reason = is_job_solution(rec)
        if is_job:
            excluded.append({"entity_id": rec["entity_id"], "name": rec["name"], "reason": reason})
            filter_reasons[reason] += 1
        else:
            kept.append(rec)
    
    print(f"\n=== FILTER RESULTS ===")
    print(f"Total raw:     {total_raw}")
    print(f"Kept:          {len(kept)}")
    print(f"Excluded:      {len(excluded)}")
    print(f"\nExclusion reasons:")
    for reason, count in filter_reasons.most_common():
        print(f"  {count:3d} - {reason}")
    
    # Write filter log
    filter_log = {
        "total_raw": total_raw,
        "kept": len(kept),
        "excluded_count": len(excluded),
        "exclusion_reasons": dict(filter_reasons),
        "excluded_items": excluded
    }
    FILTER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FILTER_LOG, "w", encoding="utf-8") as f:
        json.dump(filter_log, f, indent=2)
    print(f"\nFilter log written to {FILTER_LOG}")
    
    # 3-4. Normalize each record
    normalized = []
    for rec in kept:
        duration_minutes = parse_duration_minutes(rec.get("duration", ""))
        test_type_code = derive_test_type_code(rec.get("keys", []))
        
        entry = {
            "entity_id": rec["entity_id"],
            "name": rec["name"],
            "url": rec["link"],
            "description": rec.get("description", ""),
            "keys": rec.get("keys", []),
            "test_type_code": test_type_code,
            "duration_minutes": duration_minutes,
            "duration_raw": rec.get("duration_raw", "") or rec.get("duration", ""),
            "job_levels": rec.get("job_levels", []),
            "languages": rec.get("languages", []),
            "remote": rec.get("remote", ""),
            "adaptive": rec.get("adaptive", ""),
        }
        normalized.append(entry)
    
    # 5. Write processed catalog JSON
    PROCESSED_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_JSON, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2)
    print(f"\nNormalized catalog written to {PROCESSED_JSON} ({len(normalized)} records)")
    
    # 5b. Write to SQLite
    if PROCESSED_DB.exists():
        PROCESSED_DB.unlink()
    
    conn = sqlite3.connect(str(PROCESSED_DB))
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE assessments (
            entity_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            url TEXT NOT NULL,
            description TEXT,
            keys_json TEXT,
            test_type_code TEXT,
            duration_minutes INTEGER,
            duration_raw TEXT,
            job_levels_json TEXT,
            languages_json TEXT,
            remote TEXT,
            adaptive TEXT
        )
    """)
    cur.execute("CREATE INDEX idx_name ON assessments(name)")
    cur.execute("CREATE INDEX idx_entity_id ON assessments(entity_id)")
    
    for entry in normalized:
        cur.execute("""
            INSERT INTO assessments 
            (entity_id, name, url, description, keys_json, test_type_code,
             duration_minutes, duration_raw, job_levels_json, languages_json,
             remote, adaptive)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            entry["entity_id"],
            entry["name"],
            entry["url"],
            entry["description"],
            json.dumps(entry["keys"]),
            entry["test_type_code"],
            entry["duration_minutes"],
            entry["duration_raw"],
            json.dumps(entry["job_levels"]),
            json.dumps(entry["languages"]),
            entry["remote"],
            entry["adaptive"],
        ))
    
    conn.commit()
    conn.close()
    print(f"SQLite database written to {PROCESSED_DB}")
    
    # === ACCEPTANCE CHECK ===
    print("\n" + "=" * 60)
    print("ACCEPTANCE CHECK")
    print("=" * 60)
    
    # Total count
    print(f"\nTotal Individual Test Solutions: {len(normalized)}")
    
    # Distribution of test_type_code
    code_dist = Counter(entry["test_type_code"] for entry in normalized)
    print(f"\ntest_type_code distribution:")
    for code, count in code_dist.most_common():
        print(f"  {code or '(empty)':10s} : {count}")
    
    # 5 example rows
    print(f"\n5 Example Rows:")
    print("-" * 100)
    for entry in normalized[:5]:
        print(f"  ID={entry['entity_id']:6s}  Code={entry['test_type_code']:6s}  "
              f"Dur={str(entry['duration_minutes']):>4s}min  "
              f"Name={entry['name'][:50]}")
        print(f"    URL={entry['url'][:70]}")
        print(f"    Keys={entry['keys']}")
        print(f"    Langs={entry['languages'][:3]}{'...' if len(entry['languages']) > 3 else ''}")
        print()


if __name__ == "__main__":
    build()
