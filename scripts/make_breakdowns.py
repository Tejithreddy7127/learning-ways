"""
make_breakdowns.py  -  Day 6 of Learning Ways

Sends every paper in data/articles.json to Gemini and saves a structured
breakdown (summary, problem, method, result, key terms, key numbers) in
data/breakdowns.json.

  * RESUMABLE: results are saved after every paper. If Gemini is busy or you
    stop the script, run it again and it continues with the papers that are
    not done yet.
  * It checks the structure of each reply (validator) and also adds WARNINGS
    when the breakdown contains numbers or strong words (stopped, proves,
    always...) that do not appear in the abstract.

Run from the project root:   python scripts/make_breakdowns.py
"""

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

ARTICLES_FILE = Path("data/articles.json")
OUT_FILE = Path("data/breakdowns.json")

# Tried in order. Put the model that answers most reliably first.
MODELS = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
PAUSE_SECONDS = 10         # wait between papers to respect free-tier limits
STOP_AFTER_FAILURES = 2    # end a round early if Gemini keeps failing
ROUND_WAIT_SECONDS = 600   # then wait 10 minutes and try the remaining papers again
MAX_ROUNDS = 6             # about an hour of trying; press Ctrl+C to stop sooner

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=60000),  # give up on a call after 60 s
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


def ask_json(prompt, retries=3):
    """Ask Gemini for JSON; retry when busy and fall back to the next model."""
    config = types.GenerateContentConfig(response_mime_type="application/json")
    for model in MODELS:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                return parse_json(response.text)
            except json.JSONDecodeError:
                print(f"   {model}: reply was not valid JSON (attempt {attempt + 1}/{retries})")
            except (errors.ServerError, errors.ClientError) as err:
                if not is_retryable(err.code):
                    raise
                print(f"   {model} busy, code {err.code} (attempt {attempt + 1}/{retries})")
                time.sleep((30 if err.code == 429 else 5) * (attempt + 1))
            except Exception as err:  # timeouts and network problems
                print(f"   {model}: {type(err).__name__} (attempt {attempt + 1}/{retries})")
                time.sleep(5)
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


# ---------- saving and resuming ----------

def load_results(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_results(results, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)   # swap in only when fully written, so a crash cannot corrupt the file


def process_once(articles, results, out_file, pause):
    """One pass over the papers that are not done yet. Returns True if it stopped early."""
    todo = [a for a in articles if not results.get(a["source_url"], {}).get("valid")]
    print(f"{len(articles)} papers: {len(articles) - len(todo)} already done, {len(todo)} to do\n")

    failures = 0
    for n, a in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {a['title'][:80]}")
        prompt = PROMPT.replace("<<TITLE>>", a["title"]).replace("<<ABSTRACT>>", a["summary"])
        try:
            breakdown = ask_json(prompt)
        except Exception as err:
            failures += 1
            print(f"   failed ({type(err).__name__}): {err}")
            if failures >= STOP_AFTER_FAILURES:
                print("\nGemini keeps failing in this round.")
                return True
            continue
        failures = 0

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
        save_results(results, out_file)
        status = "ok" if not problems else f"INVALID {problems}"
        print(f"   {status}" + (f"  | CHECK BY HAND: {warnings}" if warnings else ""))
        time.sleep(pause)
    return False


def main(articles_file=ARTICLES_FILE, out_file=OUT_FILE, pause=PAUSE_SECONDS,
         wait=ROUND_WAIT_SECONDS, max_rounds=MAX_ROUNDS):
    articles = json.loads(Path(articles_file).read_text(encoding="utf-8"))
    results = load_results(out_file)

    try:
        for round_no in range(1, max_rounds + 1):
            stopped = process_once(articles, results, out_file, pause)
            if not stopped:
                break
            if round_no < max_rounds:
                print(f"Waiting {wait // 60} minutes, then trying again "
                      f"(round {round_no + 1} of {max_rounds}). "
                      "Press Ctrl+C to stop; progress is saved.\n")
                time.sleep(wait)
            else:
                print(f"Gave up after {max_rounds} rounds. Run the script again later.")
    except KeyboardInterrupt:
        print("\nStopped by you. Progress is saved; run the script again to continue.")

    # keep only papers that are still in articles.json
    current = {a["source_url"] for a in articles}
    results = {k: v for k, v in results.items() if k in current}
    save_results(results, out_file)

    valid = [r for r in results.values() if r["valid"]]
    flagged = [r for r in valid if r["warnings"]]
    print(f"\nSummary: {len(valid)} of {len(articles)} papers have a valid breakdown "
          f"({len(articles) - len(valid)} still to do)")
    if flagged:
        print(f"{len(flagged)} breakdown(s) have warnings, check these against the abstract:")
        for r in flagged:
            print(f"  - {r['title'][:70]}")
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()