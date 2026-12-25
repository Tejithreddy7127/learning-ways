import json
from collections import Counter
from pathlib import Path

articles = json.loads(Path("data/articles.json").read_text(encoding="utf-8"))
print(f"{len(articles)} papers total\n")

counts = Counter(a["seed_name"] for a in articles)

current = None
for a in articles:
    if a["seed_name"] != current:
        current = a["seed_name"]
        print(f"\n== {current}  ({counts[current]} papers) ==")
    year = a.get("published", "")[:4] or "????"
    print(f"  [{a['source']}, {year}] {a['title'][:90]}")