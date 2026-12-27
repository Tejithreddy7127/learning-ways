"""
config.py  -  every setting for Learning Ways in one place.
Change values here instead of hunting through the scripts.
"""

from datetime import date
from pathlib import Path

# ---------- files and folders (relative to the project root) ----------
DATA = Path("data")
LOGS = Path("logs")
RESEARCH_LIST = DATA / "research_list.csv"
ARTICLES_FILE = DATA / "articles.json"
NOT_FOUND_FILE = DATA / "not_found.txt"
EXCLUDE_FILE = DATA / "exclude.txt"
BREAKDOWNS_FILE = DATA / "breakdowns.json"
LOG_FILE = LOGS / "learning_ways.log"

# ---------- collecting papers ----------
USER_AGENT = "LearningWays-student-project/1.0"
YEARS_BACK = 5
MIN_YEAR = date.today().year - YEARS_BACK   # papers older than this are dropped
FETCH_PER_SOURCE = 10        # ask each source for this many, then filter down
KEEP_PER_SOURCE = 3          # keep the best few per source, per topic
MIN_ABSTRACT_CHARS = 200     # shorter abstracts make poor questions
ARXIV_PAUSE_SECONDS = 3      # arXiv asks for a pause between requests
REQUEST_TIMEOUT_SECONDS = 30

# ---------- Gemini ----------
# Tried in order. Model names change often: check AI Studio if one stops working,
# and put the model that answers most reliably first.
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
GEMINI_TIMEOUT_MS = 60000        # give up on one call after 60 seconds
RETRIES_PER_MODEL = 3
RETRY_WAIT_SECONDS = 5           # grows with each attempt: 5, 10, 15
RATE_LIMIT_WAIT_SECONDS = 30     # used instead after a 429 "too many requests"
PAUSE_BETWEEN_PAPERS = 10
STOP_AFTER_FAILURES = 2          # end a round early after this many failures in a row
ROUND_WAIT_SECONDS = 600         # then wait 10 minutes and try the remaining papers
MAX_ROUNDS = 6                   # about an hour of trying; Ctrl+C stops sooner
QUOTA_COOLDOWN_SECONDS = 90      # after a 429 from every model, wait this long and try once more
MAX_NEW_PER_RUN = None           # e.g. 4 = process at most 4 new papers per run (protects a small daily quota)