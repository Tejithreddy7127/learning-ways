"""
breakdown_test.py  -  Day 5 of Learning Ways

Takes 3 papers from data/articles.json (one each from three different topics),
asks Gemini to break each abstract into structured parts, checks the result,
and saves it to data/breakdowns_test.json.

Run from the project root:   python scripts/breakdown_test.py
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

# Tried in order. Put the model that answers most reliably first.
MODELS = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash"]

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=60000),  # give up on a call after 60 s
)

PROMPT = """You are helping build a learning app that teaches students about new research.
Read ONLY the abstract below. Use only facts that the abstract states.
Do not add outside facts or numbers. If the abstract does not say something,
use an empty string or an empty list.

Return JSON with exactly these keys:
- "one_line_summary": one sentence in simple English
- "problem": what problem the work addresses
- "method": how the researchers approached it
- "key_result": what they found or concluded
- "why_it_matters": why it matters, based only on the abstract
- "key_terms": a list of 2 to 4 objects, each {"term": "...", "meaning": "..."},
  with meanings in simple words
- "key_numbers": a list of numbers or measurements stated in the abstract,
  each written as a short sentence saying what the number means (can be empty)

Title: <<TITLE>>

Abstract: <<ABSTRACT>>
"""

REQUIRED_TEXT = ["one_line_summary", "problem", "method", "key_result", "why_it_matters"]


def parse_json(text):
    """Parse the model's reply, tolerating ```json fences around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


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
                if err.code not in (429, 500, 503):
                    raise
                print(f"   {model} busy, code {err.code} (attempt {attempt + 1}/{retries})")
                time.sleep(5 * (attempt + 1))
            except Exception as err:  # timeouts and network problems
                print(f"   {model}: {type(err).__name__} (attempt {attempt + 1}/{retries})")
                time.sleep(5)
    raise RuntimeError("Could not get a usable answer. Try again in a few minutes.")


def validate_breakdown(b):
    """Return a list of problems. An empty list means the breakdown is acceptable."""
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


def pick_three(articles):
    """First usable paper from each of three different topics."""
    chosen, seen = [], set()
    for a in articles:
        if a["seed_name"] in seen or len(a["summary"]) < 200:
            continue
        seen.add(a["seed_name"])
        chosen.append(a)
        if len(chosen) == 3:
            break
    return chosen


def main():
    articles = json.loads(Path("data/articles.json").read_text(encoding="utf-8"))
    results = []

    for a in pick_three(articles):
        print(f"\n=== {a['title'][:90]} ===")
        prompt = PROMPT.replace("<<TITLE>>", a["title"]).replace("<<ABSTRACT>>", a["summary"])
        breakdown = ask_json(prompt)
        problems = validate_breakdown(breakdown)

        print("ABSTRACT:", a["summary"][:600], "...")
        print("BREAKDOWN:", json.dumps(breakdown, indent=2, ensure_ascii=False))
        print("CHECK:", "passed" if not problems else problems)

        results.append({
            "article_id": a["id"],
            "title": a["title"],
            "source_url": a["source_url"],
            "valid": not problems,
            "problems": problems,
            "breakdown": breakdown,
        })

    Path("data/breakdowns_test.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved to data/breakdowns_test.json")


if __name__ == "__main__":
    main()