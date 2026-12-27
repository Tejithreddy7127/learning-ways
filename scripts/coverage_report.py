"""
coverage_report.py  -  how much of each abstract do the questions actually cover?

Every question stores an "evidence" phrase copied from the abstract. This script finds which
sentence of the abstract each phrase comes from, then reports, for every paper, which
sentences have at least one question and which have none. It also shows coverage per
research topic. It makes no Gemini calls.

Run from the project root:   python scripts/coverage_report.py
"""

import re

import config
from common import load_json


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"\u201c])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def covered_sentences(abstract, evidences):
    """Returns (sentences, set of sentence numbers that at least one evidence phrase touches)."""
    sentences = split_sentences(abstract)
    spans, pieces, pos = [], [], 0
    for sentence in sentences:
        n = norm(sentence)
        if not n:
            spans.append(None)
            continue
        spans.append((pos, pos + len(n)))
        pieces.append(n)
        pos += len(n) + 1            # +1 for the space that joins the pieces
    haystack = " ".join(pieces)

    covered = set()
    for evidence in evidences:
        for part in re.split(r"\.\.\.|\u2026", evidence):
            p = norm(part)
            if len(p.split()) < 3:
                continue
            start = haystack.find(p)
            if start == -1:
                continue
            end = start + len(p)
            for i, span in enumerate(spans):
                if span and span[0] < end and start < span[1]:
                    covered.add(i)
    return sentences, covered


def main():
    articles = load_json(config.ARTICLES_FILE, [])
    questions = load_json(getattr(config, "QUESTIONS_FILE", config.DATA / "questions.json"), [])
    by_paper = {}
    for q in questions:
        by_paper.setdefault(q["source_url"], []).append(q)

    topics = {}   # research topic -> [papers, papers with questions, questions]
    percentages = []
    for a in articles:
        qs = by_paper.get(a["source_url"], [])
        stats = topics.setdefault(a.get("seed_name", "?"), [0, 0, 0])
        stats[0] += 1
        print(f"\n{a['title'][:75]}")
        if not qs:
            print("   no questions yet")
            continue
        stats[1] += 1
        stats[2] += len(qs)
        sentences, covered = covered_sentences(a["summary"], [q["evidence"] for q in qs])
        pct = round(100 * len(covered) / len(sentences)) if sentences else 0
        percentages.append(pct)
        print(f"   {len(qs)} questions cover {len(covered)} of {len(sentences)} abstract sentences ({pct}%)")
        for i, sentence in enumerate(sentences):
            if i not in covered:
                print(f"   not covered: {sentence[:110]}{'...' if len(sentence) > 110 else ''}")

    print("\n=== By research topic ===")
    for name, (papers, with_q, count) in topics.items():
        print(f"{name[:60]:60}  {with_q}/{papers} papers, {count} questions")
    if percentages:
        print(f"\nAverage abstract coverage: {round(sum(percentages) / len(percentages))}% "
              f"(over {len(percentages)} papers with questions)")


if __name__ == "__main__":
    main()