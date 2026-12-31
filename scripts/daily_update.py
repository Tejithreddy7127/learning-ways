"""
daily_update.py - Day 16: find new papers, then make breakdowns and questions for them.
Old papers are always kept. Run from the project root:   python scripts/daily_update.py
"""
import feedparser
import requests
from urllib.parse import quote

import config

config.MAX_ROUNDS = 1          # no long waiting; tomorrow's run continues
config.MAX_NEW_PER_RUN = 3     # protects the free Gemini quota
config.RETRIES_PER_MODEL = 1      # one try per model, then move on
config.STOP_AFTER_FAILURES = 1

import collect_data as cd
import make_assertions
import make_breakdowns
import make_questions
from common import load_json, save_json


def newest_arxiv(query):
    """Like the normal arXiv search, but newest papers first."""
    url = ("https://export.arxiv.org/api/query?search_query=" + quote(cd.build_arxiv_query(query, "AND"))
           + f"&max_results={config.FETCH_PER_SOURCE}&sortBy=submittedDate&sortOrder=descending")
    try:
        r = requests.get(url, headers=cd.HEADERS, timeout=config.REQUEST_TIMEOUT_SECONDS)
        r.raise_for_status()
    except Exception as err:
        cd.log.warning("   arXiv failed: %s", err)
        return []
    return [{"title": " ".join(e.title.split()), "summary": " ".join(e.summary.split()),
             "source_url": e.link, "published": e.get("published", "")[:10], "source": "arXiv"}
            for e in feedparser.parse(r.text).entries]


def merge(old, new, excluded):
    """Old papers first, then unseen new ones."""
    links, titles, result = set(), set(), []
    for a in old + new:
        link, title = cd.url_key(a["source_url"]), cd.title_key(a["title"])
        if link in excluded or link in links or title in titles:
            continue
        links.add(link)
        titles.add(title)
        result.append(dict(a, id=len(result) + 1))
    return result


def main():
    old = load_json(config.ARTICLES_FILE, [])
    try:
        new = cd.main(arxiv=newest_arxiv)
    finally:
        save_json(old, config.ARTICLES_FILE)     # never lose the old list
    save_json(merge(old, new, cd.load_excludes()), config.ARTICLES_FILE)
    make_breakdowns.main()
    make_questions.main()
    make_assertions.main()


if __name__ == "__main__":
    main()