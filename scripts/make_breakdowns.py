"""
make_breakdowns.py  -  Day 6 of Learning Ways, version 2

Sends every paper in data/articles.json to Gemini and saves a structured
breakdown (summary, problem, method, result, key terms, key numbers) in
data/breakdowns.json.

  * RESUMABLE: results are saved after every paper. Run it again and it
    continues with the papers that are not done yet.
  * KEEPS TRYING: if Gemini keeps failing it waits 10 minutes and tries the
    remaining papers again (up to 6 rounds). Press Ctrl+C to stop; progress is kept.
  * CHECKS each reply (validator) and adds WARNINGS when the breakdown contains
    numbers or strong words (stopped, proves, always...) not found in the abstract.

Settings live in scripts/config.py.
Run from the project root:   python scripts/make_breakdowns.py
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import config
from common import get_logger, load_json, save_json

load_dotenv()
log = get_logger("breakdowns")

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_MS),
)

PROMPT = """You are helping build a learning app that teaches students about new research.
Read ONLY the abstract below. Use only facts that the abstract states.
Do not add outside facts or numbers. If the abstract does not say something,
use an empty string or an empty list.
Keep the abstract's strength of wording. If it says "limits", do not write "stops".
Keep qualifiers such as "often", "most", "may" and "preliminary".

Return JSON with exactly these keys:
- "one_line_summary": one sentence in simple English
- "problem": what problem the work addresses
- "method": how the researchers approached it
- "key_result": what they found or concluded
- "why_it_matters": why it matters, using only reasons the abstract gives itself.
  If the abstract gives none, use an empty string.
- "key_terms": a list of 2 to 4 objects, each {"term": "...", "meaning": "..."},
  with meanings in simple words
- "key_numbers": a list of measured quantities stated in the abstract (with units),
  each written as a short sentence. Do not include names, codes, or identifiers.
  Use an empty list if there are none.

Title: <<TITLE>>

Abstract: <<ABSTRACT>>
"""

REQUIRED_TEXT = ["one_line_summary", "problem", "method", "key_result", "why_it_matters"]

# Words that often creep in when an AI exaggerates. Flagged if the abstract lacks them.
STRONG_WORDS = {
    "stop", "stops", "stopped", "prove", "proves", "proved", "guarantee", "guarantees",
    "guaranteed", "eliminate", "eliminates", "eliminated", "always", "never", "completely",
}


# ---------- talking to Gemini ----------

def parse_json(text):
    """Parse the model's reply, tolerating ```json fences around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def is_retryable(code):
    """Rate limit (429) and every server-side error (500, 502, 503, 504 ...) are worth retrying."""
    return code == 429 or (isinstance(code, int) and code >= 500)


class QuotaExhausted(RuntimeError):
    """Every model answered 429: the free quota (per minute or per day) is used up."""


def short_reason(err):
    text = str(getattr(err, "message", "") or err)
    return " ".join(text.split())[:200]


def ask_json(prompt, retries=None):
    """Ask Gemini for JSON; retry when busy and fall back to the next model.
    A 429 (quota) is NOT retried on the same model, because that only wastes quota."""
    retries = retries or config.RETRIES_PER_MODEL
    gen_config = types.GenerateContentConfig(response_mime_type="application/json")
    rate_limited = 0
    for model in config.GEMINI_MODELS:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(
                    model=model, contents=prompt, config=gen_config
                )
                return parse_json(response.text)
            except json.JSONDecodeError:
                log.warning("   %s: reply was not valid JSON (attempt %d/%d)",
                            model, attempt + 1, retries)
            except (errors.ServerError, errors.ClientError) as err:
                if err.code == 429:
                    rate_limited += 1
                    log.warning("   %s: limit reached (429). %s", model, short_reason(err))
                    time.sleep(config.RATE_LIMIT_WAIT_SECONDS)
                    break   # try the next model instead of hammering this one
                if err.code == 404:
                    log.warning("   %s: model not available for this project (404). Skipping it.",
                                model)
                    break   # a retired or misspelled model name must not stop the other models
                if not is_retryable(err.code):
                    raise
                log.warning("   %s busy, code %s (attempt %d/%d)",
                            model, err.code, attempt + 1, retries)
                time.sleep(config.RETRY_WAIT_SECONDS * (attempt + 1))
            except Exception as err:  # timeouts and network problems
                log.warning("   %s: %s (attempt %d/%d)",
                            model, type(err).__name__, attempt + 1, retries)
                time.sleep(config.RETRY_WAIT_SECONDS)
    if rate_limited == len(config.GEMINI_MODELS):
        raise QuotaExhausted("every Gemini model refused with 429, so the free quota "
                             "(per minute or per day) looks used up")
    raise RuntimeError("no usable answer from any model right now")


# ---------- checking the result ----------

def validate_breakdown(b):
    """Return a list of problems. An empty list means the structure is acceptable."""
    problems = []
    if not isinstance(b, dict):
        return ["reply is not a JSON object"]
    for key in REQUIRED_TEXT:
        if not isinstance(b.get(key), str):
            problems.append(f"'{key}' is missing or not text")
    if isinstance(b.get("one_line_summary"), str) and not b["one_line_summary"].strip():
        problems.append("'one_line_summary' is empty")
    terms = b.get("key_terms")
    if not isinstance(terms, list) or not (1 <= len(terms) <= 6):
        problems.append("'key_terms' should be a list of 1 to 6 items")
    else:
        for t in terms:
            if not (isinstance(t, dict) and t.get("term") and t.get("meaning")):
                problems.append("a key term is missing 'term' or 'meaning'")
                break
    if not isinstance(b.get("key_numbers"), list):
        problems.append("'key_numbers' should be a list")
    return problems


def collect_text(value):
    """All the text inside a nested breakdown, joined into one string."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(collect_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(collect_text(v) for v in value.values())
    return ""


def numbers_in(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text)          # 1,000 -> 1000
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def check_warnings(breakdown, title, abstract):
    """Things a person should look at. They do not make a breakdown invalid."""
    text = collect_text(breakdown)
    warnings = []
    extra = sorted(numbers_in(text) - numbers_in(title + " " + abstract))
    if extra:
        warnings.append(f"numbers not found in the abstract: {extra}")
    words = set(re.findall(r"[a-z]+", text.lower()))
    abstract_words = set(re.findall(r"[a-z]+", abstract.lower()))
    strong = sorted((words & STRONG_WORDS) - abstract_words)
    if strong:
        warnings.append(f"strong words not in the abstract: {strong}")
    return warnings


# ---------- running ----------

def process_once(articles, results, out_file, pause, limit=None):
    """One pass over the papers that are not done yet.
    Returns (status, completed). status is 'done', 'limit', 'quota' or 'failed'."""
    todo = [a for a in articles if not results.get(a["source_url"], {}).get("valid")]
    log.info("%d papers: %d already done, %d to do\n",
             len(articles), len(articles) - len(todo), len(todo))

    failures = 0
    completed = 0
    for n, a in enumerate(todo, 1):
        if limit is not None and completed >= limit:
            log.info("\nReached the limit of %d new papers for this run.", limit)
            return "limit", completed
        log.info("[%d/%d] %s", n, len(todo), a["title"][:80])
        prompt = PROMPT.replace("<<TITLE>>", a["title"]).replace("<<ABSTRACT>>", a["summary"])
        try:
            breakdown = ask_json(prompt)
        except QuotaExhausted as err:
            log.warning("\n%s", err)
            return "quota", completed
        except Exception as err:
            failures += 1
            log.warning("   failed (%s): %s", type(err).__name__, err)
            if failures >= config.STOP_AFTER_FAILURES:
                log.warning("\nGemini keeps failing in this round.")
                return "failed", completed
            continue
        failures = 0
        completed += 1

        problems = validate_breakdown(breakdown)
        warnings = [] if problems else check_warnings(breakdown, a["title"], a["summary"])
        results[a["source_url"]] = {
            "article_id": a["id"],
            "title": a["title"],
            "source_url": a["source_url"],
            "topic": a.get("topic", ""),
            "seed_name": a.get("seed_name", ""),
            "valid": not problems,
            "problems": problems,
            "warnings": warnings,
            "breakdown": breakdown,
        }
        save_json(results, out_file)
        status = "ok" if not problems else f"INVALID {problems}"
        log.info("   %s%s", status, f"  | CHECK BY HAND: {warnings}" if warnings else "")
        time.sleep(pause)
    return "done", completed


def main(articles_file=None, out_file=None, pause=None, wait=None, max_rounds=None, limit=None):
    articles_file = articles_file or config.ARTICLES_FILE
    out_file = out_file or config.BREAKDOWNS_FILE
    pause = config.PAUSE_BETWEEN_PAPERS if pause is None else pause
    wait = config.ROUND_WAIT_SECONDS if wait is None else wait
    max_rounds = config.MAX_ROUNDS if max_rounds is None else max_rounds
    limit = config.MAX_NEW_PER_RUN if limit is None else limit

    articles = load_json(articles_file)
    results = load_json(out_file, {})

    try:
        quota_strikes = 0
        for round_no in range(1, max_rounds + 1):
            status, completed = process_once(articles, results, out_file, pause, limit)
            if status in ("done", "limit"):
                break
            if status == "quota":
                quota_strikes = quota_strikes + 1 if completed == 0 else 1
                if quota_strikes >= 2:
                    log.warning("Your free Gemini quota looks used up. Stopping so no more "
                                "of it is wasted. Progress is saved; run the script again "
                                "later today or tomorrow.")
                    break
                pause_before_retry = config.QUOTA_COOLDOWN_SECONDS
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

    # keep only papers that are still in articles.json
    current = {a["source_url"] for a in articles}
    results = {k: v for k, v in results.items() if k in current}
    save_json(results, out_file)

    valid = [r for r in results.values() if r["valid"]]
    flagged = [r for r in valid if r["warnings"]]
    log.info("\nSummary: %d of %d papers have a valid breakdown (%d still to do)",
             len(valid), len(articles), len(articles) - len(valid))
    if flagged:
        log.info("%d breakdown(s) have warnings, check these against the abstract:", len(flagged))
        for r in flagged:
            log.info("  - %s", r["title"][:70])
    log.info("Saved to %s", out_file)
    return results


if __name__ == "__main__":
    main()