"""
Automatic tests for the Day 7 question generator (make_questions.py).
They use a fake Gemini, so they need no internet, no API key and no waiting.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("GEMINI_API_KEY", "dummy-key-for-tests")

import config  # noqa: E402

_LOG_DIR = Path(tempfile.mkdtemp())
config.LOGS = _LOG_DIR
config.LOG_FILE = _LOG_DIR / "test.log"

import make_breakdowns as mb  # noqa: E402
import make_questions as mq  # noqa: E402

ABSTRACT = ("Geopolymer concrete is a promising material for lunar construction. Samples were "
            "cured at reduced pressure and then kept in a vacuum chamber for up to 56 days. "
            "Results show a noticeable decline in strength at lower pressure. Exposure to the "
            "vacuum limits further reaction and strength gain.")
ARTICLE = {"id": 1, "title": "Geopolymer Lunar Concrete", "summary": ABSTRACT,
           "source_url": "https://x/1", "topic": "space", "seed_name": "Lunar concrete"}


def good_question(**changes):
    q = {
        "difficulty": "medium",
        "question": "What happened to concrete strength when the curing pressure was reduced?",
        "options": ["It declined noticeably", "It increased steadily",
                    "It stayed exactly the same", "It doubled within days"],
        "answer": "It declined noticeably",
        "explanation": "The study reports a noticeable decline in strength at lower pressure.",
        "evidence": "a noticeable decline in strength at lower pressure",
    }
    q.update(changes)
    return q


class CheckQuestionTests(unittest.TestCase):
    def check(self, **changes):
        return mq.check_question(good_question(**changes), ARTICLE)

    def test_a_good_question_passes(self):
        clean, problems, warnings = self.check()
        self.assertEqual(problems, [])
        self.assertEqual(clean["answer"], "It declined noticeably")
        self.assertEqual(clean["difficulty"], "medium")

    def test_answer_is_matched_loosely_and_cleaned(self):
        clean, problems, _ = self.check(answer="  it declined noticeably. ")
        self.assertEqual(problems, [])
        self.assertEqual(clean["answer"], "It declined noticeably")

    def test_rejections(self):
        cases = {
            "three options": dict(options=["a b c", "d e f", "g h i"]),
            "duplicate options": dict(options=["Same one", "same one", "Other two", "Other three"]),
            "answer not in options": dict(answer="Something else entirely"),
            "bad difficulty": dict(difficulty="impossible"),
            "no explanation": dict(explanation=" "),
            "no evidence": dict(evidence=""),
            "made-up evidence": dict(evidence="strength tripled after a week of curing"),
            "all of the above": dict(options=["It declined noticeably", "It increased steadily",
                                              "It stayed the same", "All of the above"]),
            "mentions the abstract": dict(question="According to the abstract, what happened to strength?"),
            "question too short": dict(question="Why?"),
        }
        for name, changes in cases.items():
            with self.subTest(name):
                clean, problems, _ = self.check(**changes)
                self.assertIsNone(clean)
                self.assertTrue(problems)

    def test_a_big_length_giveaway_is_rejected(self):
        giveaway = "Strength declined noticeably in every single sample tested"
        clean, problems, _ = self.check(
            options=[giveaway, "Strength rose steadily", "Strength held constant",
                     "Strength doubled quickly"], answer=giveaway)
        self.assertIsNone(clean)
        self.assertTrue(any("giveaway" in p for p in problems))

    def test_not_a_dict(self):
        clean, problems, _ = mq.check_question("nonsense", ARTICLE)
        self.assertIsNone(clean)
        self.assertTrue(problems)

    def test_evidence_check(self):
        self.assertTrue(mq.evidence_found("Noticeable DECLINE in strength, at lower pressure!", ABSTRACT))
        self.assertTrue(mq.evidence_found("kept in a vacuum chamber ... up to 56 days", ABSTRACT))
        self.assertFalse(mq.evidence_found("kept in a vacuum chamber ... for one year", ABSTRACT))
        self.assertFalse(mq.evidence_found("in vacuum", ABSTRACT))          # too short to prove anything
        self.assertFalse(mq.evidence_found("lower pressure noticeable decline", ABSTRACT))  # wrong order

    def test_warnings_for_length_numbers_and_strong_words(self):
        moderate = "Strength declined noticeably overall"
        clean, problems, warnings = self.check(
            options=[moderate, "Strength rose steadily", "Strength held constant",
                     "Strength doubled quickly"], answer=moderate)
        self.assertEqual(problems, [])
        self.assertTrue(any("longer" in w for w in warnings))

        _, _, warnings = self.check(explanation="Strength fell by 999 percent.")
        self.assertTrue(any("999" in w for w in warnings))

        _, _, warnings = self.check(explanation="The vacuum stopped all reaction.")
        self.assertTrue(any("stopped" in w for w in warnings))

        _, _, warnings = self.check()
        self.assertEqual(warnings, [])

    def test_numbers_only_in_wrong_options_do_not_warn(self):
        _, _, warnings = self.check(options=["It declined noticeably", "It rose by 400 percent",
                                             "It held up unchanged", "It fell by exactly half"])
        self.assertEqual(warnings, [])


class FlatListTests(unittest.TestCase):
    def make_record(self):
        q_hard = mq.check_question(good_question(difficulty="hard"), ARTICLE)[0]
        q_easy = mq.check_question(good_question(
            difficulty="easy",
            question="What kind of material is described as promising for lunar construction?",
            options=["Geopolymer concrete", "Steel foam", "Clay bricks", "Glass fibre"],
            answer="Geopolymer concrete",
            explanation="The abstract introduces geopolymer concrete as promising.",
            evidence="Geopolymer concrete is a promising material for lunar construction"), ARTICLE)[0]
        return {"done": True, "questions": [q_hard, q_easy]}

    def test_ids_are_stable_ordered_and_answers_survive_shuffling(self):
        by_paper = {ARTICLE["source_url"]: self.make_record()}
        first = mq.build_question_list([ARTICLE], by_paper)
        second = mq.build_question_list([ARTICLE], by_paper)
        self.assertEqual(first, second)                                   # same every run
        self.assertEqual([q["difficulty"] for q in first], ["easy", "hard"])
        for q in first:
            self.assertIn(q["answer"], q["options"])
            self.assertEqual(len(q["options"]), 4)
            self.assertTrue(q["id"].startswith("q_"))
        self.assertEqual(len({q["id"] for q in first}), 2)

    def test_duplicates_are_left_out_and_unfinished_papers_still_count(self):
        record = self.make_record()
        record["questions"].append(dict(record["questions"][0]))           # duplicate question
        by_paper = {ARTICLE["source_url"]: record}
        self.assertEqual(len(mq.build_question_list([ARTICLE], by_paper)), 2)
        record["done"] = False                                             # may still get more later
        self.assertEqual(len(mq.build_question_list([ARTICLE], by_paper)), 2)
        self.assertEqual(mq.build_question_list([ARTICLE], {}), [])        # no record, no questions


class BannedIdTests(unittest.TestCase):
    def test_banned_ids_are_left_out_and_the_file_ignores_comments(self):
        q = mq.check_question(good_question(), ARTICLE)[0]
        by_paper = {ARTICLE["source_url"]: {"done": True, "questions": [q]}}
        qid = mq.build_question_list([ARTICLE], by_paper)[0]["id"]
        self.assertEqual(mq.build_question_list([ARTICLE], by_paper, {qid}), [])

        path = Path(tempfile.mkdtemp()) / "bad.txt"
        path.write_text(f"# comment\n\n{qid}   # too easy to guess\n", encoding="utf-8")
        self.assertEqual(mq.load_banned_ids(path), {qid})
        self.assertEqual(mq.load_banned_ids(path.parent / "missing.txt"), set())


class RunTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(mb.time, "sleep", lambda *_: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.original_ask = mb.ask_json
        self.addCleanup(setattr, mb, "ask_json", self.original_ask)

    def make_files(self, n=3, with_breakdown=True):
        tmp = Path(tempfile.mkdtemp())
        articles = [dict(ARTICLE, id=i, title=f"Paper {i}", source_url=f"https://x/{i}")
                    for i in range(1, n + 1)]
        breakdowns = {a["source_url"]: {"valid": with_breakdown, "breakdown": {"key_terms": []}}
                      for a in articles}
        (tmp / "articles.json").write_text(json.dumps(articles), encoding="utf-8")
        (tmp / "breakdowns.json").write_text(json.dumps(breakdowns), encoding="utf-8")
        return tmp

    def run_main(self, tmp, **kw):
        kw.setdefault("pause", 0)
        kw.setdefault("wait", 0)
        kw.setdefault("max_rounds", 1)
        return mq.main(tmp / "articles.json", tmp / "breakdowns.json", tmp / "questions.json",
                       tmp / "by_paper.json", **kw)

    def reply(self, *questions):
        return {"questions": list(questions)}

    def test_happy_path_makes_a_question_file(self):
        tmp = self.make_files(2)
        mb.ask_json = lambda prompt: self.reply(good_question())
        questions = self.run_main(tmp)
        self.assertEqual(len(questions), 1)   # both papers ask the same question text, so it is not repeated
        saved = json.loads((tmp / "questions.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, questions)

    def test_bad_questions_are_rejected_and_good_ones_kept(self):
        tmp = self.make_files(1)
        mb.ask_json = lambda prompt: self.reply(good_question(), good_question(evidence="invented text here now"))
        questions = self.run_main(tmp)
        self.assertEqual(len(questions), 1)
        by_paper = json.loads((tmp / "by_paper.json").read_text(encoding="utf-8"))
        self.assertEqual(len(by_paper["https://x/1"]["rejected"]), 1)

    def test_papers_without_a_breakdown_are_skipped(self):
        tmp = self.make_files(2, with_breakdown=False)
        calls = []
        mb.ask_json = lambda prompt: calls.append(prompt) or self.reply(good_question())
        self.assertEqual(self.run_main(tmp), [])
        self.assertEqual(calls, [])

    def test_too_few_good_questions_means_a_second_attempt_then_stop(self):
        tmp = self.make_files(1)
        calls = []
        mb.ask_json = lambda prompt: calls.append(1) or self.reply(good_question(evidence="made up words only"))
        self.run_main(tmp, max_rounds=1)
        self.run_main(tmp, max_rounds=1)
        self.run_main(tmp, max_rounds=1)          # third run: the paper is finished, nothing more is asked
        self.assertEqual(len(calls), 2)

    def test_resume_does_not_ask_again_about_finished_papers(self):
        tmp = self.make_files(3)
        q1 = good_question()
        q2 = good_question(question="What was the vacuum chamber used for in this study?",
                           evidence="kept in a vacuum chamber for up to 56 days")
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return self.reply(q1, q2)

        mb.ask_json = ask
        self.run_main(tmp, limit=1)
        self.assertEqual(len(asked), 1)
        self.run_main(tmp)
        self.assertEqual(len(asked), 3)           # 1 + the 2 papers that were left

    def test_reply_without_a_question_list_counts_as_a_failure(self):
        tmp = self.make_files(2)
        mb.ask_json = lambda prompt: {"oops": True}
        self.assertEqual(self.run_main(tmp), [])

    def test_quota_stops_the_run(self):
        tmp = self.make_files(3)
        calls = []

        def quota(prompt):
            calls.append(1)
            raise mb.QuotaExhausted("used up")

        mb.ask_json = quota
        self.run_main(tmp, max_rounds=6)
        self.assertEqual(len(calls), 2)           # one try, one cooldown retry, then it stops

    def test_ai_fact_check_drops_unsupported_questions(self):
        tmp = self.make_files(1)
        bad = good_question(question="What did the samples do while sitting in the vacuum chamber?",
                            options=["Gained little strength", "Doubled in size", "Melted away", "Turned to powder"],
                            answer="Gained little strength",
                            evidence="vacuum limits further reaction and strength gain")

        def ask(prompt):
            if "strict fact-checker" in prompt:
                return {"checks": [{"number": 1, "supported": True, "reason": "ok"},
                                   {"number": 2, "supported": False, "reason": "not clearly supported"}]}
            return self.reply(good_question(), bad)

        mb.ask_json = ask
        with mock.patch.object(config, "AI_FACT_CHECK", True, create=True):
            questions = self.run_main(tmp)
        self.assertEqual([q["answer"] for q in questions], ["It declined noticeably"])

    def test_ai_fact_check_off_by_default_makes_no_extra_call(self):
        tmp = self.make_files(1)
        calls = []
        mb.ask_json = lambda prompt: calls.append(prompt) or self.reply(good_question())
        self.run_main(tmp)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()