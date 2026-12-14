"""Send every question in a file to the running service and print a score.

Usage: python evaluate.py [questions.json]   (start the service first)
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000/ask"


def ask(question: str) -> dict:
    request = urllib.request.Request(
        URL,
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def key_numbers(expected: str) -> set[str]:
    """Numbers the answer must contain. Ignores side notes in the expected answer."""
    core = re.sub(r"\(.*?\)", "", expected.split("Note:")[0])
    return set(re.findall(r"\d+(?::\d+)?", core))


def check(item: dict, reply: dict) -> list[str]:
    """Return what is wrong with a reply. An empty list means it passed."""
    problems = []
    if reply["answerable"] != item["answerable"]:
        problems.append(f"answerable should be {item['answerable']}")
    if item["answerable"]:
        sources = reply["sources"]
        if not sources or sources[0]["document"] != item["source_document"]:
            problems.append(f"first source should be {item['source_document']}")
        found = set(re.findall(r"\d+(?::\d+)?", reply["answer"]))
        missing = key_numbers(item["expected_answer"]) - found
        if missing:
            problems.append(f"answer is missing {', '.join(sorted(missing))}")
    hebrew_question = bool(re.search(r"[֐-׿]", item["question"]))
    hebrew_answer = bool(re.search(r"[֐-׿]", reply["answer"]))
    if hebrew_question != hebrew_answer:
        problems.append("answer is in the wrong language")
    return problems


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "questions.json")
    questions = json.loads(path.read_text(encoding="utf-8"))
    passed = 0
    for item in questions:
        reply = ask(item["question"])
        problems = check(item, reply)
        passed += not problems
        first = reply["sources"][0]["document"] if reply["sources"] else "-"
        print(f"{item['id']}: {'PASS' if not problems else 'FAIL'}")
        print(f"  answer: {reply['answer']}")
        print(f"  first source: {first}")
        for problem in problems:
            print(f"  problem: {problem}")
    print(f"\nScore: {passed}/{len(questions)}")


if __name__ == "__main__":
    main()