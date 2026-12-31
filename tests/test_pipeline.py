"""
Automatic tests for Learning Ways. They use fake search results and a fake Gemini,
so they need no internet, no API key and no waiting.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import csv
import json
import os
import sys
import tempfile
import types as pytypes
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("GEMINI_API_KEY", "dummy-key-for-tests")

import config  # noqa: E402

# keep test logs out of the real logs/ folder
_LOG_DIR = Path(tempfile.mkdtemp())
config.LOGS = _LOG_DIR
config.LOG_FILE = _LOG_DIR / "test.log"

import collect_data as cd  # noqa: E402
import make_breakdowns as mb  # noqa: E402
from google.genai import errors  # noqa: E402

LONG = "x" * 250  # pads an abstract past the minimum length

GOOD_BREAKDOWN = {
    "one_line_summary": "A short summary.",
    "problem": "p", "method": "m", "key_result": "Vacuum limits further reaction.",
    "why_it_matters": "",
    "key_terms": [{"term": "cryogenic", "meaning": "very cold"}],
    "key_numbers": ["Samples were kept up to 56 days."],
}


def paper(title, summary, url, published="2024-01-01"):
    return {"title": title, "summary": summary, "source_url": url,
            "published": published, "source": "test"}


class CollectFilterTests(unittest.TestCase):
    def test_arxiv_query_requires_all_words(self):
        self.assertEqual(
            cd.build_arxiv_query("physics-informed neural network orbit", "AND"),
            "all:physics AND all:informed AND all:neural AND all:network AND all:orbit")
        self.assertEqual(cd.build_arxiv_query("regolith foam", "OR"), "all:regolith OR all:foam")

    def test_old_short_and_off_topic_papers_are_dropped(self):
        items = [
            paper("Good", "nuclear thermal propulsion " + LONG, "u1", "2024-03-01"),
            paper("Old", "nuclear thermal propulsion " + LONG, "u2", "2009-01-01"),
            paper("Off topic", "general physics " + LONG, "u3"),
            paper("Short", "nuclear thermal propulsion", "u4"),
            paper("Undated", "Nuclear Thermal Propulsion " + LONG, "u5", ""),
        ]
        kept = cd.clean(items, cd.parse_keywords("nuclear thermal;thermal propulsion"))
        self.assertEqual([i["title"] for i in kept], ["Good", "Undated"])

    def test_no_keywords_means_only_date_and_length_filters(self):
        items = [paper("A", "alpha " + LONG, "u1"), paper("B old", "beta " + LONG, "u2", "2001-01-01")]
        self.assertEqual([i["title"] for i in cd.clean(items, [])], ["A"])

    def test_banned_words_remove_papers(self):
        items = [paper("Foam robots", "foam robot geometry " + LONG, "u1"),
                 paper("Regolith foam", "regolith foam " + LONG, "u2")]
        kept = cd.clean(items, ["foam"], banned=["robot"])
        self.assertEqual([i["title"] for i in kept], ["Regolith foam"])

    def test_papers_with_more_keyword_hits_rank_first(self):
        items = [paper("One hit", "regolith " + LONG, "u1"),
                 paper("Three hits", "regolith foam porous " + LONG, "u2"),
                 paper("Two hits", "regolith foam " + LONG, "u3")]
        kept = cd.clean(items, ["regolith", "foam", "porous"])
        self.assertEqual([i["title"] for i in kept], ["Three hits", "Two hits", "One hit"])

    def test_only_the_best_few_are_kept(self):
        items = [paper(f"P{i}", "alpha " + LONG, f"u{i}") for i in range(10)]
        self.assertEqual(len(cd.clean(items, ["alpha"])), config.KEEP_PER_SOURCE)

    def test_helpers(self):
        self.assertEqual(cd.title_key("Hello,  World!"), "hello world")
        self.assertEqual(cd.parse_keywords(" A ; b ;;"), ["a", "b"])
        self.assertEqual(cd.parse_keywords(None), [])
        self.assertEqual(cd.url_key("https://arxiv.org/abs/2401.15485v3"),
                         "https://arxiv.org/abs/2401.15485")
        self.assertEqual(cd.url_key("https://ntrs.nasa.gov/citations/20220012395/"),
                         "https://ntrs.nasa.gov/citations/20220012395")

    def test_exclude_file_ignores_comments_and_versions(self):
        tmp = Path(tempfile.mkdtemp()) / "exclude.txt"
        tmp.write_text("# comment\n\nhttps://arxiv.org/abs/1111.2222v2   # note\n"
                       "https://ntrs.nasa.gov/citations/5\n", encoding="utf-8")
        self.assertEqual(cd.load_excludes(tmp),
                         {"https://arxiv.org/abs/1111.2222", "https://ntrs.nasa.gov/citations/5"})
        self.assertEqual(cd.load_excludes(tmp.parent / "missing.txt"), set())


class CollectEndToEndTests(unittest.TestCase):
    def test_full_run_with_fake_sources(self):
        tmp = Path(tempfile.mkdtemp())
        csv_file = tmp / "list.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "name", "topic", "search_query", "must_include", "must_exclude"])
            w.writerow([1, "Topic A", "space", "alpha beta", "alpha", "robot"])
            w.writerow([2, "Topic B", "space", "gamma", "gamma", ""])
            w.writerow([3, "Topic C", "space", "nothing", "zzz", ""])
        exclude = tmp / "exclude.txt"
        exclude.write_text("https://arxiv.org/abs/9999.0001\n", encoding="utf-8")

        def fake_arxiv(query):
            if query == "alpha beta":
                return [paper("A good", "alpha " + LONG, "https://a/1"),
                        paper("A robot", "alpha robot " + LONG, "https://a/2"),
                        paper("A old", "alpha " + LONG, "https://a/3", "2010-01-01")]
            if query == "gamma":
                return [paper("G excluded", "gamma " + LONG, "https://arxiv.org/abs/9999.0001v2"),
                        paper("G good", "gamma " + LONG, "https://a/5")]
            return [paper("Unrelated", "something else " + LONG, "https://a/6")]

        with mock.patch.object(cd.time, "sleep", lambda *_: None):
            result = cd.main(csv_file, tmp / "out.json", tmp / "missing.txt", exclude,
                             arxiv=fake_arxiv, ntrs=lambda q: [])

        self.assertEqual(sorted(a["title"] for a in result), ["A good", "G good"])
        saved = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 2)
        self.assertEqual((tmp / "missing.txt").read_text(encoding="utf-8"), "Topic C")


class FakeServerError(errors.ServerError):
    def __init__(self, code):
        self.code = code


class FakeClientError(errors.ClientError):
    def __init__(self, code):
        self.code = code


class BreakdownCheckTests(unittest.TestCase):
    def test_valid_and_invalid_structures(self):
        self.assertEqual(mb.validate_breakdown(GOOD_BREAKDOWN), [])
        bad = dict(GOOD_BREAKDOWN)
        del bad["method"]
        bad["key_terms"] = [{"term": "x"}]
        self.assertEqual(len(mb.validate_breakdown(bad)), 2)
        self.assertEqual(mb.validate_breakdown("oops"), ["reply is not a JSON object"])

    def test_json_fences_are_tolerated(self):
        self.assertEqual(mb.parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(mb.parse_json('{"a": 2}'), {"a": 2})

    def test_warnings_catch_invented_numbers_and_strong_words(self):
        abstract = "Samples were kept up to 56 days. Vacuum limits further reaction at 100 mTorr."
        self.assertEqual(mb.check_warnings(GOOD_BREAKDOWN, "T", abstract), [])
        bad = json.loads(json.dumps(GOOD_BREAKDOWN))
        bad["key_result"] = "Vacuum stopped further reaction."
        bad["key_numbers"].append("Runs took 999 hours.")
        warnings = mb.check_warnings(bad, "T", abstract)
        self.assertEqual(len(warnings), 2)
        self.assertIn("999", warnings[0])
        self.assertIn("stopped", warnings[1])

    def test_numbers_with_commas(self):
        self.assertEqual(mb.numbers_in("1,000 samples and 2.5 mm"), {"1000", "2.5"})

    def test_which_errors_are_retried(self):
        for code in (429, 500, 502, 503, 504):
            self.assertTrue(mb.is_retryable(code))
        for code in (400, 401, 403, 404):
            self.assertFalse(mb.is_retryable(code))


class BreakdownRunTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(mb.time, "sleep", lambda *_: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.original_client = mb.client
        self.addCleanup(setattr, mb, "client", self.original_client)
        self.original_ask = mb.ask_json
        self.addCleanup(setattr, mb, "ask_json", self.original_ask)

    def make_files(self, n):
        tmp = Path(tempfile.mkdtemp())
        arts = [{"id": i, "title": f"Paper {i}", "summary": "Samples ran for 56 days.",
                 "source_url": f"https://x/{i}", "topic": "t", "seed_name": "s"}
                for i in range(1, n + 1)]
        (tmp / "a.json").write_text(json.dumps(arts), encoding="utf-8")
        return tmp

    def fake_client(self, function):
        mb.client = pytypes.SimpleNamespace(
            models=pytypes.SimpleNamespace(generate_content=function))

    def test_retries_504_and_503_then_succeeds(self):
        steps = [FakeServerError(504), FakeServerError(503), "ok"]

        def generate(model, contents, config):
            step = steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return pytypes.SimpleNamespace(text=json.dumps(GOOD_BREAKDOWN))

        self.fake_client(generate)
        self.assertEqual(mb.ask_json("prompt"), GOOD_BREAKDOWN)

    def test_real_setup_errors_are_not_hidden(self):
        def generate(model, contents, config):
            raise FakeClientError(403)

        self.fake_client(generate)
        with self.assertRaises(errors.ClientError):
            mb.ask_json("prompt")

    def test_recovers_by_itself_after_gemini_comes_back(self):
        tmp = self.make_files(3)
        calls = {"n": 0}

        def flaky(prompt):
            calls["n"] += 1
            if calls["n"] <= 4:
                raise RuntimeError("busy")
            return GOOD_BREAKDOWN

        mb.ask_json = flaky
        mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=6)
        results = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["valid"] for r in results.values()))

    def test_resume_skips_finished_papers(self):
        tmp = self.make_files(3)
        asked = []

        def first_run(prompt):
            asked.append(prompt)
            if "Paper 1" in prompt:
                return GOOD_BREAKDOWN
            raise RuntimeError("busy")

        mb.ask_json = first_run
        mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=1)
        asked.clear()

        def second_run(prompt):
            asked.append(prompt)
            return GOOD_BREAKDOWN

        mb.ask_json = second_run
        mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=1)
        self.assertEqual(len(asked), 2)
        self.assertFalse(any("Paper 1" in p for p in asked))

    def test_gives_up_cleanly_after_max_rounds(self):
        tmp = self.make_files(3)

        def dead(prompt):
            raise RuntimeError("busy")

        mb.ask_json = dead
        results = mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=3)
        self.assertEqual(results, {})

    def test_ctrl_c_keeps_saved_progress(self):
        tmp = self.make_files(3)
        state = {"n": 0}

        def one_then_busy(prompt):
            state["n"] += 1
            if state["n"] == 1:
                return GOOD_BREAKDOWN
            raise RuntimeError("busy")

        def interrupt(seconds):
            if seconds == 7:
                raise KeyboardInterrupt

        mb.ask_json = one_then_busy
        with mock.patch.object(mb.time, "sleep", interrupt):
            mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=7, max_rounds=3)
        results = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(r["valid"] for r in results.values()), 1)


class QuotaTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(mb.time, "sleep", lambda *_: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.original_client = mb.client
        self.addCleanup(setattr, mb, "client", self.original_client)
        self.original_ask = mb.ask_json
        self.addCleanup(setattr, mb, "ask_json", self.original_ask)

    def make_files(self, n):
        tmp = Path(tempfile.mkdtemp())
        arts = [{"id": i, "title": f"Paper {i}", "summary": "Samples ran for 56 days.",
                 "source_url": f"https://x/{i}", "topic": "t", "seed_name": "s"}
                for i in range(1, n + 1)]
        (tmp / "a.json").write_text(json.dumps(arts), encoding="utf-8")
        return tmp

    def fake_client(self, function):
        mb.client = pytypes.SimpleNamespace(
            models=pytypes.SimpleNamespace(generate_content=function))

    def test_429_on_every_model_raises_quota_exhausted_without_hammering(self):
        calls = []

        def generate(model, contents, config):
            calls.append(model)
            raise FakeClientError(429)

        self.fake_client(generate)
        with self.assertRaises(mb.QuotaExhausted):
            mb.ask_json("prompt")
        self.assertEqual(len(calls), len(config.GEMINI_MODELS))   # one call per model, no retries

    def test_429_on_first_model_falls_back_to_the_second(self):
        calls = []

        def generate(model, contents, config):
            calls.append(model)
            if len(calls) == 1:
                raise FakeClientError(429)
            return pytypes.SimpleNamespace(text=json.dumps(GOOD_BREAKDOWN))

        self.fake_client(generate)
        self.assertEqual(mb.ask_json("prompt"), GOOD_BREAKDOWN)
        self.assertEqual(len(calls), 2)

    def test_unknown_model_404_is_skipped_not_fatal(self):
        calls = []

        def generate(model, contents, config):
            calls.append(model)
            if len(calls) == 1:
                raise FakeClientError(404)
            return pytypes.SimpleNamespace(text=json.dumps(GOOD_BREAKDOWN))

        self.fake_client(generate)
        self.assertEqual(mb.ask_json("prompt"), GOOD_BREAKDOWN)
        self.assertEqual(len(calls), 2)

    def test_all_models_404_is_a_plain_failure_not_a_quota_problem(self):
        def generate(model, contents, config):
            raise FakeClientError(404)

        self.fake_client(generate)
        with self.assertRaises(RuntimeError) as ctx:
            mb.ask_json("prompt")
        self.assertNotIsInstance(ctx.exception, mb.QuotaExhausted)

    def test_run_stops_early_when_quota_is_used_up(self):
        tmp = self.make_files(3)
        calls = []

        def quota(prompt):
            calls.append(prompt)
            raise mb.QuotaExhausted("used up")

        mb.ask_json = quota
        results = mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=6)
        self.assertEqual(results, {})
        self.assertEqual(len(calls), 2)   # one try, one cooldown retry, then it stops

    def test_quota_after_some_progress_gets_one_more_try(self):
        tmp = self.make_files(3)
        state = {"n": 0}

        def sometimes(prompt):
            state["n"] += 1
            if state["n"] == 2:
                raise mb.QuotaExhausted("per-minute limit")
            return GOOD_BREAKDOWN

        mb.ask_json = sometimes
        results = mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=6)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["valid"] for r in results.values()))

    def test_limit_caps_the_number_of_new_papers_per_run(self):
        tmp = self.make_files(5)
        asked = []

        def ok(prompt):
            asked.append(prompt)
            return GOOD_BREAKDOWN

        mb.ask_json = ok
        results = mb.main(tmp / "a.json", tmp / "o.json", pause=0, wait=0, max_rounds=1, limit=2)
        self.assertEqual(len(asked), 2)
        self.assertEqual(sum(r["valid"] for r in results.values()), 2)


if __name__ == "__main__":
    unittest.main()