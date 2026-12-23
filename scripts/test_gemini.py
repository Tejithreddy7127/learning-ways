import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

# Tried in order. Check the models page in AI Studio if a name stops working.
MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash"]

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def ask(prompt, retries=3):
    """Send a prompt, retrying and falling back to another model if busy."""
    for model in MODELS:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(model=model, contents=prompt)
                return response.text
            except errors.ServerError as err:
                print(f"{model} busy (attempt {attempt + 1}/{retries}): {err.code}")
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("All models are busy right now. Try again in a few minutes.")


print("TEST 1:", ask("Explain how a nuclear thermal rocket works in two sentences."))

path = Path("data/articles.json")
if path.exists():
    articles = json.loads(path.read_text(encoding="utf-8"))
    if articles:
        a = articles[0]
        print("\nTEST 2:", a["title"])
        print(ask(
            "Summarise this research abstract in one simple sentence "
            f"for a student:\n\n{a['summary']}"
        ))