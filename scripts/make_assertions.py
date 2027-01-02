"""
make_assertions.py - Day 9: assertion-and-reasoning questions (1 Gemini call per paper, 2 questions).
Saves data/assertions.json, then writes website/questions.json = multiple choice + assertions.
Resumable. Run from the project root:   python scripts/make_assertions.py
"""
import json
import sys
import time
from pathlib import Path

import config
import make_breakdowns as mb
import make_questions as mq
from common import get_logger, load_json, save_json

log = get_logger("assertions")
OPTIONS = {
    "A": "Both are true, and the reason explains the assertion",
    "B": "Both are true, but the reason does not explain the assertion",
    "C": "The assertion is true, but the reason is false",
    "D": "The assertion is false, but the reason is true",
}
PROMPT = """Write assertion-and-reasoning quiz questions using ONLY this abstract.
Each has an assertion and a reason, both single clear sentences that make sense without the paper.
Answer codes: A = both true and the reason explains the assertion; B = both true but the reason
does not explain it; C = assertion true, reason false; D = assertion false, reason true.
Write exactly 2 questions: the first with answer <<FIRST>>, the second with answer <<SECOND>>.
A false statement must be clearly contradicted by the abstract. For A, the abstract itself must
state or plainly imply the cause.
"assertion_evidence" and "reason_evidence" are phrases (at most 25 words) copied word for word
from the abstract that support the statement, or that contradict it if it is false.
Return JSON: {"questions":[{"assertion":"","reason":"","answer":"","explanation":"",
"assertion_evidence":"","reason_evidence":""}]}
Title: <<TITLE>>
Abstract: <<ABSTRACT>>"""


def make_for_paper(article, targets):
    prompt = (PROMPT.replace("<<FIRST>>", targets[0]).replace("<<SECOND>>", targets[1])
              .replace("<<TITLE>>", article["title"]).replace("<<ABSTRACT>>", article["summary"]))
    reply = mb.ask_json(prompt)
    raw = reply.get("questions") if isinstance(reply, dict) else None
    if not isinstance(raw, list):
        raise ValueError("reply has no 'questions' list")
    source = article["title"] + " " + article["summary"]
    good = []
    for q in raw:
        keys = ("assertion", "reason", "answer", "explanation", "assertion_evidence", "reason_evidence")
        if not isinstance(q, dict) or not all(isinstance(q.get(k), str) and q[k].strip() for k in keys):
            continue
        if q["answer"].strip() not in targets:
            continue
        if not all(mq.evidence_found(q[k], source) for k in ("assertion_evidence", "reason_evidence")):
            continue
        text = f"Assertion: {q['assertion'].strip()}\nReason: {q['reason'].strip()}"
        good.append({
            "id": mq.question_id(article["source_url"], text), "type": "assertion_reason",
            "difficulty": "hard", "question": text, "options": list(OPTIONS.values()),
            "answer": OPTIONS[q["answer"].strip()], "explanation": q["explanation"].strip(),
            "evidence": f"{q['assertion_evidence']} | {q['reason_evidence']}", "warnings": [],
            "topic": article.get("topic", ""), "seed_name": article.get("seed_name", ""),
            "paper_title": article["title"], "source_url": article["source_url"],
        })
    return good


def main(data=None, website=Path("website")):
    data = data or config.DATA
    articles = load_json(data / "articles.json", [])
    done = load_json(data / "assertions_by_paper.json", {})
    limit = getattr(config, "MAX_NEW_PER_RUN", None)
    completed = failures = 0
    for n, a in enumerate([] if "--no-ai" in sys.argv else articles):
        if a["source_url"] in done:
            continue
        if limit is not None and completed >= limit:
            break
        log.info("%s", a["title"][:80])
        try:
            found = make_for_paper(a, ("A", "C") if n % 2 == 0 else ("B", "D"))
        except mb.QuotaExhausted as err:
            log.warning("%s. Run again later.", err)
            break
        except Exception as err:
            failures += 1
            log.warning("   failed: %s", err)
            if failures >= 2:
                break
            continue
        failures = 0
        completed += 1
        done[a["source_url"]] = found
        save_json(done, data / "assertions_by_paper.json")
        log.info("   kept %d of 2", len(found))
        time.sleep(config.PAUSE_BETWEEN_PAPERS)

    banned = mq.load_banned_ids(data / "bad_questions.txt")
    current = {a["source_url"] for a in articles}
    assertions = [q for url, qs in done.items() if url in current for q in qs if q["id"] not in banned]
    save_json(assertions, data / "assertions.json")
    mcq = [q for q in load_json(data / "questions.json", []) if q["id"] not in banned]
    breakdowns = load_json(data / "breakdowns.json", {})
    for q in mcq + assertions:     # the short lesson shown before a round
        b = breakdowns.get(q["source_url"], {}).get("breakdown", {})
        q["summary"] = b.get("one_line_summary", "")
    save_json(mcq + assertions, website / "questions.json")
    log.info("\n%d assertion questions; website now has %d questions (%d papers still to do)",
             len(assertions), len(mcq) + len(assertions), len(current - set(done)))


if __name__ == "__main__":
    main()