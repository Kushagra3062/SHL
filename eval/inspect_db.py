import sqlite3
import json

conn = sqlite3.connect('data/processed/catalog.db')
cur = conn.cursor()
cur.execute("select name, job_levels_json from assessments where name like '%Executive Scenarios%'")
for row in cur.fetchall():
    print("NAME:", row[0])
    print("  LEVELS:", json.loads(row[1]))
conn.close()
