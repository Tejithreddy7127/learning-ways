"""Tests for coverage_report.py. Run: python -m unittest discover -s tests -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import coverage_report as cr  # noqa: E402

ABSTRACT = ("Alpha is studied. We tested beta under heat. Results show gamma rose sharply. "
            "Delta matters for design.")


class CoverageTests(unittest.TestCase):
    def test_sentences_are_split(self):
        self.assertEqual(len(cr.split_sentences(ABSTRACT)), 4)

    def test_one_sentence_is_covered(self):
        sentences, covered = cr.covered_sentences(ABSTRACT, ["tested beta under heat"])
        self.assertEqual(covered, {1})

    def test_evidence_that_spans_two_sentences_covers_both(self):
        _, covered = cr.covered_sentences(ABSTRACT, ["Results show gamma rose sharply. Delta matters"])
        self.assertEqual(covered, {2, 3})

    def test_ellipsis_evidence_covers_each_piece(self):
        _, covered = cr.covered_sentences(ABSTRACT, ["Alpha is studied ... gamma rose sharply"])
        self.assertEqual(covered, {0, 2})

    def test_unmatched_or_tiny_evidence_covers_nothing(self):
        _, covered = cr.covered_sentences(ABSTRACT, ["made up words only here", "beta heat"])
        self.assertEqual(covered, set())

    def test_punctuation_and_case_do_not_matter(self):
        _, covered = cr.covered_sentences(ABSTRACT, ["WE TESTED beta, under HEAT!"])
        self.assertEqual(covered, {1})


if __name__ == "__main__":
    unittest.main()