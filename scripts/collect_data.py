"""
collect_data.py  -  Phase 2 of Learning Ways (research only)

Reads data/research_list.csv and builds data/articles.json by searching
arXiv and NASA NTRS (both free, no API key) for each research topic.
Topics with no results are written to data/not_found.txt.

Install once:
    pip install requests feedparser
Run from the project root:
    python scripts/collect_data.py
"""

import csv
import json
import time
from pathlib import Path
from urllib.parse import quote

import feedparser
import requests

DATA = Path("data")
CSV_FILE = DATA / "research_list.csv"
OUT_FILE = DATA / "articles.json"
MISSING_FILE = DATA / "not_found.txt"

HEADERS = {"User-Agent": "LearningWays-student-project/1.0"}
RESULTS_PER_SOURCE = 3  # papers kept per source, per topic


def search_arxiv(query):
    url = (
        "https://export.arxiv.org/api/query?search_query=all:"
        + quote(query)
        + f"&max_results={RESULTS_PER_SOURCE}&sortBy=relevance"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
    except Exception as err:
        print(f"   arXiv failed: {err}")
        return []
    feed = feedparser.parse(r.text)
    items = []
    for e in feed.entries:
        items.append({
            "title": " ".join(e.title.split()),
            "summary": " ".join(e.summary.split()),
            "source_url": e.link,
            "published": e.get("published", "")[:10],
            "source": "arXiv",
        })
    return items


def search_ntrs(query):
    url = (
        "https://ntrs.nasa.gov/api/citations/search?q="
        + quote(query)
        + f"&page.size={RESULTS_PER_SOURCE}"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception as err:
        print(f"   NTRS failed: {err}")
        return []
    items = []
    for c in results:
        if not c.get("abstract"):
            continue
        items.append({
            "title": c.get("title", "").strip(),
            "summary": " ".join(c["abstract"].split()),
            "source_url": f"https://ntrs.nasa.gov/citations/{c.get('id')}",
            "published": (c.get("distributionDate") or c.get("created") or "")[:10],
            "source": "NASA NTRS",
        })
    return items


def main():
    articles, missing = [], []
    next_id = 1

    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        print(f"[{row['id']}] {row['name']}")
        found = search_arxiv(row["search_query"])
        time.sleep(3)  # arXiv asks for a pause between requests
        found += search_ntrs(row["search_query"])

        if not found:
            missing.append(row["name"])
            print("   nothing found")
            continue

        for item in found:
            item.update({"id": next_id, "topic": row["topic"], "seed_name": row["name"]})
            articles.append(item)
            next_id += 1
        print(f"   saved {len(found)} item(s)")

    # remove duplicates by source link
    seen, unique = set(), []
    for a in articles:
        if a["source_url"] not in seen:
            seen.add(a["source_url"])
            unique.append(a)

    OUT_FILE.write_text(json.dumps(unique, indent=2, ensure_ascii=False), encoding="utf-8")
    MISSING_FILE.write_text("\n".join(missing), encoding="utf-8")
    print(f"\nDone: {len(unique)} items saved to {OUT_FILE}")
    if missing:
        print(f"{len(missing)} topic(s) need manual help, see {MISSING_FILE}")


if __name__ == "__main__":
    main()
