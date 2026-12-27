"""
collect_data.py  -  Phase 2 of Learning Ways (research only), version 3

Reads data/research_list.csv and builds data/articles.json by searching
arXiv and NASA NTRS (both free, no API key) for each research topic.

CSV columns:  id, name, topic, search_query, must_include, must_exclude
  must_include  (optional) words separated by ;  a paper needs at least one.
                Papers that mention MORE of them are ranked first.
  must_exclude  (optional) words separated by ;  a paper with any of them is dropped.

Other filters: last 5 years only, abstract long enough, no duplicates,
and nothing listed in data/exclude.txt.   Settings live in scripts/config.py.

Install once:   pip install requests feedparser
Run from the project root:   python scripts/collect_data.py
"""

import csv
import re
import time
from urllib.parse import quote

import feedparser
import requests

import config
from common import get_logger, save_json

log = get_logger("collect")
HEADERS = {"User-Agent": config.USER_AGENT}


# ---------- searching ----------

def build_arxiv_query(query, joiner):
    """Turn 'physics-informed neural network orbit' into all:physics AND all:informed ..."""
    words = re.sub(r"[^\w\s]", " ", query).split()
    return f" {joiner} ".join(f"all:{w}" for w in words)


def fetch_arxiv(search_query):
    url = (
        "https://export.arxiv.org/api/query?search_query="
        + quote(search_query)
        + f"&max_results={config.FETCH_PER_SOURCE}&sortBy=relevance"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=config.REQUEST_TIMEOUT_SECONDS)
        r.raise_for_status()
    except Exception as err:
        log.warning("   arXiv failed: %s", err)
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
        time.sleep(config.ARXIV_PAUSE_SECONDS)
        seen = {i["source_url"] for i in items}
        for extra in fetch_arxiv(build_arxiv_query(query, "OR")):
            if extra["source_url"] not in seen:
                items.append(extra)
    return items


def search_ntrs(query):
    url = (
        "https://ntrs.nasa.gov/api/citations/search?q="
        + quote(query)
        + f"&page.size={config.FETCH_PER_SOURCE}"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=config.REQUEST_TIMEOUT_SECONDS)
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception as err:
        log.warning("   NTRS failed: %s", err)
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
    return year is None or year >= config.MIN_YEAR   # unknown date: keep, check by hand


def keyword_score(item, keywords):
    """How many of the keywords appear in the title or abstract."""
    text = (item["title"] + " " + item["summary"]).lower()
    return sum(1 for k in keywords if k in text)


def clean(items, keywords, banned=()):
    """Apply every filter, rank by keyword hits, and keep the best few."""
    kept = []
    for item in items:
        text = (item["title"] + " " + item["summary"]).lower()
        if len(item["summary"]) < config.MIN_ABSTRACT_CHARS:
            continue
        if not is_recent(item):
            continue
        if keywords and keyword_score(item, keywords) == 0:
            continue
        if any(b in text for b in banned):
            continue
        kept.append(item)
    if keywords:
        kept.sort(key=lambda i: -keyword_score(i, keywords))   # stable: ties keep search order
    return kept[: config.KEEP_PER_SOURCE]


def title_key(title):
    return re.sub(r"\W+", " ", title.lower()).strip()


def parse_keywords(cell):
    return [k.strip().lower() for k in (cell or "").split(";") if k.strip()]


def url_key(url):
    """Normalise a link so arXiv version suffixes (v1, v2) do not matter."""
    return re.sub(r"v\d+$", "", url.strip().rstrip("/"))


def load_excludes(path=None):
    """Read data/exclude.txt: one link per line, '#' lines are comments."""
    path = path or config.EXCLUDE_FILE
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(url_key(line.split()[0]))
    return keys


# ---------- main ----------

def main(csv_file=None, out_file=None, missing_file=None, exclude_file=None,
         arxiv=None, ntrs=None):
    csv_file = csv_file or config.RESEARCH_LIST
    out_file = out_file or config.ARTICLES_FILE
    missing_file = missing_file or config.NOT_FOUND_FILE
    arxiv = arxiv or search_arxiv
    ntrs = ntrs or search_ntrs

    articles, missing = [], []
    next_id = 1

    with open(csv_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        log.info("[%s] %s", row["id"], row["name"])
        keywords = parse_keywords(row.get("must_include"))
        banned = parse_keywords(row.get("must_exclude"))
        found = []

        raw = arxiv(row["search_query"])
        kept = clean(raw, keywords, banned)
        log.info("   arXiv: %d found, %d kept", len(raw), len(kept))
        found += kept

        time.sleep(config.ARXIV_PAUSE_SECONDS)

        raw = ntrs(row["search_query"])
        kept = clean(raw, keywords, banned)
        log.info("   NASA:  %d found, %d kept", len(raw), len(kept))
        found += kept

        if not found:
            missing.append(row["name"])
            log.info("   -> nothing usable: improve this topic's search_query or must_include")
            continue

        for item in found:
            item.update({"id": next_id, "topic": row["topic"], "seed_name": row["name"]})
            articles.append(item)
            next_id += 1

    excluded = load_excludes(exclude_file)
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

    save_json(unique, out_file)
    missing_file.write_text("\n".join(missing), encoding="utf-8")
    log.info("\nDone: %d papers saved to %s", len(unique), out_file)
    if skipped:
        log.info("%d paper(s) skipped because they are in the exclude list", skipped)
    if missing:
        log.info("%d topic(s) need better search words, see %s", len(missing), missing_file)
    return unique


if __name__ == "__main__":
    main()