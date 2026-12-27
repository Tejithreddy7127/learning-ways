"""
make_questions.py  -  Day 7 of Learning Ways

Turns each paper's abstract (plus its breakdown from Day 6) into multiple-choice
questions and saves the accepted ones in data/questions.json.

  * ONE Gemini call per paper writes 4 questions (1 easy, 2 medium, 1 hard).
  * Every question must pass a validator (4 distinct options, the answer is one of
    them, valid difficulty, explanation, no "all of the above" ...).
  * EVIDENCE CHECK (free, no extra API call): each question must quote a short phrase
    that really appears in the abstract. Questions whose evidence is not found are rejected.
  * Optional AI FACT-CHECK (one extra call per paper): set AI_FACT_CHECK = True in config.py.
  * RESUMABLE and quota-friendly, exactly like make_breakdowns.py.

Needs data/articles.json and data/breakdowns.json.
Run from the project root:   python scripts/make_questions.py
"""

import hashlib
import json
import random
import re
import time
from collections import Counter

import config
import make_breakdowns as mb
from common import get_logger, load_json, save_json

log = get_logger("questions")


def setting(name, default):
    """Read a setting from config.py, with a default so an older config.py still works."""
    return getattr(config, name, default)


DIFFICULTIES = ("easy", "medium", "hard")
DIFFICULTY_ORDER = {d: i for i, d in enumerate(DIFFICULTIES)}
BANNED_OPTION_PHRASES = ("all of the above", "none of the above", "both of the above")
BANNED_OPTION_EXACT = {"a and b", "both a and b", "a b"}
BANNED_QUESTION_PHRASES = ("the abstract", "this abstract", "the passage", "the text above")

PROMPT = """You are writing quiz questions for a learning app that teaches students about new research.
Use ONLY the abstract below. Do not use outside knowledge. The helper summary may contain
simplifications: if it differs from the abstract, trust the abstract.

Write exactly 4 multiple-choice questions:
- 1 easy: tests a key term or the main idea
- 2 medium: test the method or the result
- 1 hard: tests why something works, or a comparison, but only if the abstract states enough for it

Rules for every question:
- It must make sense on its own, without the paper in front of the player.
  Do not write "according to the abstract" or "the passage".
- Exactly 4 options. Exactly one is correct and clearly supported by the abstract.
  The other three are believable but clearly wrong according to the abstract.
- No "all of the above", "none of the above" or "both A and B".
- Keep every option short (under 15 words) and write the correct option in your own words:
  do not copy long phrases from the abstract into it.
- The correct option must NOT be the longest. All four options should be about the same length.
- Each wrong option must be a believable misreading of the same topic, and each must contradict
  the abstract in a different way. Never write an absurd option, or one that mixes unrelated ideas.
- Put only one claim in each option.
- Keep the abstract's strength of wording and its qualifiers (often, most, may, preliminary).
- "answer" is the exact text of the correct option.
- "evidence" is a short phrase (at most 25 words) copied EXACTLY, word for word, from the abstract,
  which supports the answer.
- "explanation" is one or two sentences saying why the answer is right, using only the abstract.

Return JSON in exactly this shape:
{"questions": [{"difficulty": "easy", "question": "...", "options": ["...", "...", "...", "..."],
 "answer": "...", "explanation": "...", "evidence": "..."}]}

Title: <<TITLE>>

Abstract: <<ABSTRACT>>

Helper summary: <<SUMMARY>>
"""

FACT_CHECK_PROMPT = """You are a strict fact-checker. Read the abstract, then check each quiz question.
For every question decide whether the marked correct answer is clearly supported by the abstract,
and whether the other options are clearly NOT correct according to the abstract.
Use only the abstract.

Return JSON: {"checks": [{"number": 1, "supported": true, "reason": "short reason"}]}
Use "supported": false if the answer is not clearly supported or another option could also be correct.

Abstract: <<ABSTRACT>>

Questions:
<<QUESTIONS>>
"""


# ---------- checking a question ----------

def norm(text):
    """Lower-case letters and digits only, single spaces. Used to compare texts loosely."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def evidence_found(evidence, source_text):
    """True if every chunk of the evidence (split at '...') appears word-for-word in the abstract."""
    haystack = f" {norm(source_text)} "
    parts = [norm(p) for p in re.split(r"\.\.\.|\u2026", evidence)]
    parts = [p for p in parts if len(p.split()) >= 3]
    return bool(parts) and all(f" {p} " in haystack for p in parts)


def check_question(q, article):
    """Returns (clean_question_or_None, problems, warnings)."""
    problems, warnings = [], []
    if not isinstance(q, dict):
        return None, ["question is not a JSON object"], []

    text = q.get("question")
    if not isinstance(text, str) or not (15 <= len(text.strip()) <= 300):
        problems.append("question text is missing or has a bad length")
        text = ""
    elif any(p in norm(text) for p in BANNED_QUESTION_PHRASES):
        problems.append("question refers to 'the abstract' or 'the passage'")

    options = q.get("options")
    clean_options = []
    if not isinstance(options, list) or len(options) != 4 or not all(isinstance(o, str) for o in options):
        problems.append("there must be exactly 4 text options")
    else:
        clean_options = [o.strip() for o in options]
        keys = [norm(o) for o in clean_options]
        if any(not k for k in keys):
            problems.append("an option is empty")
        if len(set(keys)) != 4:
            problems.append("options are not all different")
        for k in keys:
            if any(p in k for p in BANNED_OPTION_PHRASES) or k in BANNED_OPTION_EXACT:
                problems.append("uses an 'all/none/both of the above' style option")
                break

    answer = q.get("answer")
    clean_answer = None
    if not isinstance(answer, str) or not answer.strip():
        problems.append("answer is missing")
    elif clean_options:
        matches = [o for o in clean_options if norm(o) == norm(answer)]
        if len(matches) == 1:
            clean_answer = matches[0]
        else:
            problems.append("answer is not exactly one of the options")

    difficulty = str(q.get("difficulty", "")).strip().lower()
    if difficulty not in DIFFICULTIES:
        problems.append("difficulty must be easy, medium or hard")

    explanation = q.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        problems.append("explanation is missing")
        explanation = ""

    evidence = q.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        problems.append("evidence is missing")
        evidence = ""
    elif len(norm(evidence).split()) > 40:
        problems.append("evidence is too long")
    elif not evidence_found(evidence, article["title"] + " " + article["summary"]):
        problems.append("evidence was not found word-for-word in the abstract")

    length_ratio = None   # how much longer the correct option is than the average wrong one
    if clean_options and clean_answer:
        lengths = [len(o) for o in clean_options]
        others = [n for o, n in zip(clean_options, lengths) if o != clean_answer]
        if others and len(clean_answer) == max(lengths):
            length_ratio = len(clean_answer) / (sum(others) / len(others))
    if length_ratio is not None and length_ratio > 1.8:
        problems.append("the correct answer is far longer than the other options (a giveaway)")

    if problems:
        return None, problems, []

    # warnings: things a person should look at, not reasons to reject
    if length_ratio is not None and length_ratio > 1.5:
        warnings.append("the correct answer is much longer than the other options")
    checked_text = f"{text} {clean_answer} {explanation}"
    source = article["title"] + " " + article["summary"]
    extra = sorted(mb.numbers_in(checked_text) - mb.numbers_in(source))
    if extra:
        warnings.append(f"numbers not found in the abstract: {extra}")
    words = set(re.findall(r"[a-z]+", checked_text.lower()))
    strong = sorted((words & mb.STRONG_WORDS) - set(re.findall(r"[a-z]+", source.lower())))
    if strong:
        warnings.append(f"strong words not in the abstract: {strong}")

    clean = {
        "difficulty": difficulty,
        "question": text.strip(),
        "options": clean_options,
        "answer": clean_answer,
        "explanation": explanation.strip(),
        "evidence": evidence.strip(),
        "warnings": warnings,
    }
    return clean, [], warnings


# ---------- talking to Gemini ----------

def ai_fact_check(article, questions):
    """One extra call: returns {question number: (supported, reason)}."""
    numbered = "\n\n".join(
        f"{i}. {q['question']}\n   Options: {' | '.join(q['options'])}\n"
        f"   Marked correct answer: {q['answer']}"
        for i, q in enumerate(questions, 1)
    )
    prompt = (FACT_CHECK_PROMPT.replace("<<ABSTRACT>>", article["summary"])
              .replace("<<QUESTIONS>>", numbered))
    reply = mb.ask_json(prompt)
    verdicts = {}
    checks = reply.get("checks") if isinstance(reply, dict) else None
    if isinstance(checks, list):
        for c in checks:
            if isinstance(c, dict) and isinstance(c.get("number"), int):
                verdicts[c["number"]] = (bool(c.get("supported")), str(c.get("reason", "")))
    return verdicts


def generate_for_paper(article, breakdown):
    """One paper in, (accepted questions, rejected questions) out. May raise on API trouble."""
    keep = ("one_line_summary", "problem", "method", "key_result", "key_terms")
    summary = json.dumps({k: breakdown[k] for k in keep if k in breakdown}, ensure_ascii=False)
    prompt = (PROMPT.replace("<<TITLE>>", article["title"])
              .replace("<<ABSTRACT>>", article["summary"])
              .replace("<<SUMMARY>>", summary))
    reply = mb.ask_json(prompt)
    raw = reply.get("questions") if isinstance(reply, dict) else None
    if not isinstance(raw, list):
        raise ValueError("the reply has no 'questions' list")

    accepted, rejected, seen = [], [], set()
    for q in raw:
        clean, problems, _ = check_question(q, article)
        if clean is None:
            rejected.append({"question": q.get("question") if isinstance(q, dict) else None,
                             "reasons": problems})
        elif norm(clean["question"]) in seen:
            rejected.append({"question": clean["question"], "reasons": ["duplicate question"]})
        else:
            seen.add(norm(clean["question"]))
            accepted.append(clean)

    if setting("AI_FACT_CHECK", False) and accepted:
        verdicts = ai_fact_check(article, accepted)
        still_ok = []
        for i, q in enumerate(accepted, 1):
            verdict = verdicts.get(i)
            if verdict is not None and not verdict[0]:
                rejected.append({"question": q["question"], "reasons": [f"AI fact-check: {verdict[1]}"]})
            else:
                if verdict is None:
                    q["warnings"].append("the AI fact-check gave no verdict for this question")
                still_ok.append(q)
        accepted = still_ok
    return accepted, rejected


# ---------- building the final list ----------

def question_id(source_url, question_text):
    digest = hashlib.sha1(f"{source_url}|{norm(question_text)}".encode("utf-8")).hexdigest()
    return "q_" + digest[:10]


def load_banned_ids(path=None):
    """data/bad_questions.txt: one question id per line, '#' starts a comment."""
    path = path or setting("BAD_QUESTIONS_FILE", config.DATA / "bad_questions.txt")
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(line.split()[0])
    return ids


def build_question_list(articles, by_paper, banned_ids=()):
    """Flat list for the website. Option order is shuffled the same way every run."""
    final, seen = [], set()
    for a in articles:
        record = by_paper.get(a["source_url"])
        if not record:
            continue   # accepted questions are usable even while a paper may still get more
        ordered = sorted(record["questions"], key=lambda q: DIFFICULTY_ORDER[q["difficulty"]])
        for q in ordered:
            key = norm(q["question"])
            if key in seen:
                continue
            seen.add(key)
            qid = question_id(a["source_url"], q["question"])
            if qid in banned_ids:
                continue
            options = list(q["options"])
            random.Random(qid).shuffle(options)
            final.append({
                "id": qid,
                "type": "mcq",
                "difficulty": q["difficulty"],
                "question": q["question"],
                "options": options,
                "answer": q["answer"],
                "explanation": q["explanation"],
                "evidence": q["evidence"],
                "warnings": q.get("warnings", []),
                "topic": a.get("topic", ""),
                "seed_name": a.get("seed_name", ""),
                "paper_title": a["title"],
                "source_url": a["source_url"],
            })
    return final


# ---------- running ----------

def process_once(articles, breakdowns, by_paper, paper_file, pause, limit=None):
    """One pass over the papers that need questions.
    Returns (status, completed). status is 'done', 'limit', 'quota' or 'failed'."""
    per_paper = setting("QUESTIONS_PER_PAPER", 4)
    min_questions = setting("MIN_QUESTIONS_PER_PAPER", 2)
    max_attempts = setting("MAX_ATTEMPTS_PER_PAPER", 2)

    has_breakdown = lambda a: breakdowns.get(a["source_url"], {}).get("valid")
    todo = [a for a in articles if has_breakdown(a) and not by_paper.get(a["source_url"], {}).get("done")]
    finished = sum(1 for a in articles if by_paper.get(a["source_url"], {}).get("done"))
    waiting = sum(1 for a in articles if not has_breakdown(a))
    log.info("%d papers: %d finished, %d to do, %d waiting for a breakdown\n",
             len(articles), finished, len(todo), waiting)

    failures = 0
    completed = 0
    for n, a in enumerate(todo, 1):
        if limit is not None and completed >= limit:
            log.info("\nReached the limit of %d papers for this run.", limit)
            return "limit", completed
        log.info("[%d/%d] %s", n, len(todo), a["title"][:80])
        try:
            accepted, rejected = generate_for_paper(a, breakdowns[a["source_url"]]["breakdown"])
        except mb.QuotaExhausted as err:
            log.warning("\n%s", err)
            return "quota", completed
        except Exception as err:
            failures += 1
            log.warning("   failed (%s): %s", type(err).__name__, err)
            if failures >= setting("STOP_AFTER_FAILURES", 2):
                log.warning("\nGemini keeps failing in this round.")
                return "failed", completed
            continue
        failures = 0
        completed += 1

        record = by_paper.get(a["source_url"],
                              {"attempts": 0, "questions": [], "rejected": [], "done": False})
        record.update(title=a["title"], topic=a.get("topic", ""), seed_name=a.get("seed_name", ""))
        record["attempts"] += 1
        known = {norm(q["question"]) for q in record["questions"]}
        for q in accepted:
            if norm(q["question"]) not in known and len(record["questions"]) < per_paper:
                record["questions"].append(q)
                known.add(norm(q["question"]))
        record["rejected"] = rejected
        record["done"] = len(record["questions"]) >= min_questions or record["attempts"] >= max_attempts
        by_paper[a["source_url"]] = record
        save_json(by_paper, paper_file)

        flagged = sum(1 for q in accepted if q["warnings"])
        log.info("   kept %d, rejected %d%s%s", len(accepted), len(rejected),
                 f", {flagged} with warnings" if flagged else "",
                 "" if record["done"] else "  (will try again for more)")
        for r in rejected:
            log.info("     rejected: %s", "; ".join(r["reasons"]))
        time.sleep(pause)
    return "done", completed


def main(articles_file=None, breakdowns_file=None, out_file=None, paper_file=None,
         pause=None, wait=None, max_rounds=None, limit=None):
    articles_file = articles_file or config.ARTICLES_FILE
    breakdowns_file = breakdowns_file or config.BREAKDOWNS_FILE
    out_file = out_file or setting("QUESTIONS_FILE", config.DATA / "questions.json")
    paper_file = paper_file or setting("QUESTIONS_BY_PAPER_FILE", config.DATA / "questions_by_paper.json")
    pause = config.PAUSE_BETWEEN_PAPERS if pause is None else pause
    wait = config.ROUND_WAIT_SECONDS if wait is None else wait
    max_rounds = config.MAX_ROUNDS if max_rounds is None else max_rounds
    limit = setting("MAX_NEW_PER_RUN", None) if limit is None else limit

    articles = load_json(articles_file)
    breakdowns = load_json(breakdowns_file, {})
    by_paper = load_json(paper_file, {})

    try:
        quota_strikes = 0
        for round_no in range(1, max_rounds + 1):
            status, completed = process_once(articles, breakdowns, by_paper, paper_file, pause, limit)
            if status in ("done", "limit"):
                break
            if status == "quota":
                quota_strikes = quota_strikes + 1 if completed == 0 else 1
                if quota_strikes >= 2:
                    log.warning("Your free Gemini quota looks used up. Stopping so no more of it "
                                "is wasted. Progress is saved; run the script again later today "
                                "or tomorrow.")
                    break
                pause_before_retry = setting("QUOTA_COOLDOWN_SECONDS", 90)
            else:
                quota_strikes = 0
                pause_before_retry = wait
            if round_no < max_rounds:
                log.info("Waiting %d seconds, then trying again (round %d of %d). "
                         "Press Ctrl+C to stop; progress is saved.\n",
                         pause_before_retry, round_no + 1, max_rounds)
                time.sleep(pause_before_retry)
            else:
                log.warning("Gave up after %d rounds. Run the script again later.", max_rounds)
    except KeyboardInterrupt:
        log.info("\nStopped by you. Progress is saved; run the script again to continue.")

    current = {a["source_url"] for a in articles}
    by_paper = {k: v for k, v in by_paper.items() if k in current}
    save_json(by_paper, paper_file)

    banned_ids = load_banned_ids()
    questions = build_question_list(articles, by_paper, banned_ids)
    if banned_ids:
        log.info("%d question id(s) are listed in the bad-questions file and left out", len(banned_ids))
    save_json(questions, out_file)

    done = sum(1 for r in by_paper.values() if r.get("done"))
    by_level = Counter(q["difficulty"] for q in questions)
    flagged = sum(1 for q in questions if q["warnings"])
    rejected = sum(len(r.get("rejected", [])) for r in by_paper.values())
    log.info("\nSummary: %d questions from %d of %d papers "
             "(easy %d, medium %d, hard %d)", len(questions), done, len(articles),
             by_level["easy"], by_level["medium"], by_level["hard"])
    log.info("%d question(s) have warnings, %d were rejected by the checks", flagged, rejected)
    log.info("Saved to %s", out_file)
    return questions


if __name__ == "__main__":
    main()