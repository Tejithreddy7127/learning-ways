"""
show_questions.py  -  print data/questions.json in a readable form so you can check it by hand.

Run from the project root:
    python scripts/show_questions.py            (all questions)
    python scripts/show_questions.py warnings   (only the ones with warnings)
    python scripts/show_questions.py hard       (only one difficulty: easy, medium or hard)
"""

import sys

import config
from common import load_json


def main():
    questions = load_json(getattr(config, "QUESTIONS_FILE", config.DATA / "questions.json"), [])
    filter_word = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    shown = 0
    for q in questions:
        if filter_word == "warnings" and not q["warnings"]:
            continue
        if filter_word in ("easy", "medium", "hard") and q["difficulty"] != filter_word:
            continue
        shown += 1
        print(f"\n[{q['difficulty'].upper()}] {q['question']}")
        for i, option in enumerate(q["options"]):
            mark = "  <-- answer" if option == q["answer"] else ""
            print(f"   {'ABCD'[i]}. {option}{mark}")
        print(f"   Why: {q['explanation']}")
        print(f"   Evidence in abstract: \"{q['evidence']}\"")
        print(f"   Paper: {q['paper_title'][:80]}")
        print(f"   id: {q['id']}")
        for w in q["warnings"]:
            print(f"   !! CHECK: {w}")
    print(f"\n{shown} of {len(questions)} questions shown")


if __name__ == "__main__":
    main()