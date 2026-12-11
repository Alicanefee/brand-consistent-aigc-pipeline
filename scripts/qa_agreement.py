"""Does the automatic gate agree with a person? This is how the thresholds earn trust.

1. Put the images and their *_qa.json reports in one folder.
2. WITHOUT looking at the reports, fill labels.csv there: image,human   (accept or reject)
3. python scripts/qa_agreement.py <folder>
"""
import csv
import json
import sys
from pathlib import Path


def compare(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (human, machine). The costly error is a bad image let through."""
    count = lambda h, m: sum(p == (h, m) for p in pairs)
    let_through, caught = count("reject", "accept"), count("reject", "reject")
    blocked, passed = count("accept", "reject"), count("accept", "accept")
    return {"images": len(pairs), "agree": caught + passed,
            "bad_images_let_through": f"{let_through} of {let_through + caught}",
            "good_images_blocked": f"{blocked} of {blocked + passed}"}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    reports = {r["image"]: r["decision"] for r in
               (json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*_qa.json"))}
    with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as fh:
        labels = {r["image"]: r["human"].strip() for r in csv.DictReader(fh)}
    print(json.dumps(compare([(h, reports[i]) for i, h in labels.items() if i in reports]), indent=2))
