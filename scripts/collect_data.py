"""
collect_data.py  -  Phase 2 of Learning Ways (research only), version 2

Reads data/research_list.csv and builds data/articles.json by searching
arXiv and NASA NTRS (both free, no API key) for each research topic.

New in version 2 (Day 4):
  * keeps only papers from the last 5 years
  * drops papers with very short or missing abstracts
  * optional keyword check: the CSV column "must_include" lists words
    (separated by ;) and a paper is kept only if its title or abstract
    contains at least one of them
  * removes duplicates by link and by title
  * prints how many papers were found and kept for every source

Install once:   pip install requests feedparser
Run from the project root:   python scripts/collect_data.py
"""

import csv
import json
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import quote

import feedparser
import requests

DATA = Path("data")
CSV_FILE = DATA / "research_list.csv"
OUT_FILE = DATA / "articles.json"
MISSING_FILE = DATA / "not_found.txt"
EXCLUDE_FILE = DATA / "exclude.txt"   # links of papers you never want (one per line)

HEADERS = {"User-Agent": "LearningWays-student-project/1.0"}

MIN_YEAR = date.today().year - 5   # "last 5 years"
FETCH_PER_SOURCE = 10              # ask for more, then filter down
KEEP_PER_SOURCE = 3                # keep the best few per source, per topic
MIN_ABSTRACT_CHARS = 200           # shorter abstracts make poor questions


# ---------- searching ----------

def build_arxiv_query(query, joiner):
    """Turn 'physics-informed neural network orbit' into all:physics AND all:informed ..."""
    words = re.sub(r"[^\w\s]", " ", query).split()
    return f" {joiner} ".join(f"all:{w}" for w in words)


def fetch_arxiv(search_query):
    url = (
        "https://export.arxiv.org/api/query?search_query="
        + quote(search_query)
        + f"&max_results={FETCH_PER_SOURCE}&sortBy=relevance"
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


def search_arxiv(query):
    """First require ALL words (precise). If that finds few papers, also try ANY word."""
    items = fetch_arxiv(build_arxiv_query(query, "AND"))
    if len(items) < 3:
        time.sleep(3)
        seen = {i["source_url"] for i in items}
        for extra in fetch_arxiv(build_arxiv_query(query, "OR")):
            if extra["source_url"] not in seen:
                items.append(extra)
    return items


def search_ntrs(query):
    url = (
        "https://ntrs.nasa.gov/api/citations/search?q="
        + quote(query)
        + f"&page.size={FETCH_PER_SOURCE}"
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


# ---------- filtering ----------

def year_of(item):
    match = re.match(r"(\d{4})", item.get("published") or "")
    return int(match.group(1)) if match else None


def is_recent(item):
    year = year_of(item)
    return year is None or year >= MIN_YEAR   # unknown date: keep, you can check by hand


def mentions_keyword(item, keywords):
    if not keywords:
        return True
    text = (item["title"] + " " + item["summary"]).lower()
    return any(k in text for k in keywords)


def clean(items, keywords):
    """Apply all filters and keep the first few that pass."""
    kept = []
    for item in items:
        if len(item["summary"]) < MIN_ABSTRACT_CHARS:
            continue
        if not is_recent(item):
            continue
        if not mentions_keyword(item, keywords):
            continue
        kept.append(item)
    return kept[:KEEP_PER_SOURCE]


def title_key(title):
    return re.sub(r"\W+", " ", title.lower()).strip()


def parse_keywords(cell):
    return [k.strip().lower() for k in (cell or "").split(";") if k.strip()]


def url_key(url):
    """Normalise a link so arXiv version suffixes (v1, v2) do not matter."""
    return re.sub(r"v\d+$", "", url.strip().rstrip("/"))


def load_excludes():
    """Read data/exclude.txt: one link per line, '#' lines are comments."""
    if not EXCLUDE_FILE.exists():
        return set()
    keys = set()
    for line in EXCLUDE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(url_key(line.split()[0]))
    return keys


# ---------- main ----------

def main():
    articles, missing = [], []
    next_id = 1

    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        print(f"[{row['id']}] {row['name']}")
        keywords = parse_keywords(row.get("must_include"))
        found = []

        raw = search_arxiv(row["search_query"])
        kept = clean(raw, keywords)
        print(f"   arXiv: {len(raw)} found, {len(kept)} kept")
        found += kept

        time.sleep(3)  # arXiv asks for a pause between requests

        raw = search_ntrs(row["search_query"])
        kept = clean(raw, keywords)
        print(f"   NASA:  {len(raw)} found, {len(kept)} kept")
        found += kept

        if not found:
            missing.append(row["name"])
            print("   -> nothing usable: improve this topic's search_query or must_include")
            continue

        for item in found:
            item.update({"id": next_id, "topic": row["topic"], "seed_name": row["name"]})
            articles.append(item)
            next_id += 1

    # remove duplicates by link and by title
    excluded = load_excludes()
    skipped = 0
    seen_links, seen_titles, unique = set(), set(), []
    for a in articles:
        if url_key(a["source_url"]) in excluded:
            skipped += 1
            continue
        tk = title_key(a["title"])
        if a["source_url"] in seen_links or tk in seen_titles:
            continue
        seen_links.add(a["source_url"])
        seen_titles.add(tk)
        unique.append(a)

    OUT_FILE.write_text(json.dumps(unique, indent=2, ensure_ascii=False), encoding="utf-8")
    MISSING_FILE.write_text("\n".join(missing), encoding="utf-8")
    print(f"\nDone: {len(unique)} papers saved to {OUT_FILE}")
    if skipped:
        print(f"{skipped} paper(s) skipped because they are in {EXCLUDE_FILE}")
    if missing:
        print(f"{len(missing)} topic(s) need better search words, see {MISSING_FILE}")


if __name__ == "__main__":
    main()