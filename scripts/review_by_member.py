"""Split the human-review sheet into one file per group member, and merge their verdicts back.

    python scripts/review_by_member.py split   # writes data/review/by_member/<member>.csv (15 rows each)
    python scripts/review_by_member.py merge   # copies human_correct / reviewer / review_note back into
                                               # data/review/human_review.csv, then re-run the notebook

Each member reads the question, the gold answer and the system's answer, and writes yes or no in
human_correct (plus a short review_note when they disagree with auto_correct or ai_suggested).
ai_suggested is an AI draft; it is never copied into human_correct by this script.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "data" / "review" / "human_review.csv"
OUT = ROOT / "data" / "review" / "by_member"
# Split agreed by the group: each member reviews all three systems' answers to five questions.
MEMBERS = {
    "HIMANSHU_KUMAR_MEHRA": ["Q01", "Q02", "Q03", "Q04", "Q05"],
    "RAJESH_SUSHIL_KUMAR_DUBEY": ["Q06", "Q07", "Q08", "Q09", "Q10"],
    "GIRISH_CHANDRA_TIWARI": ["Q11", "Q12", "Q13", "Q14", "Q15"],
    "ADITYA_ANAND": ["Q16", "Q17", "Q18", "Q19", "Q20"],
}
FIELDS = ["question_id", "category", "system", "expected_behavior", "gold_answer", "answer",
          "auto_correct", "ai_suggested", "ai_reason", "human_correct", "reviewer", "review_note"]
VERDICTS = ["human_correct", "reviewer", "review_note"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split():
    rows = read(SHEET)
    OUT.mkdir(parents=True, exist_ok=True)
    for member, qids in MEMBERS.items():
        path = OUT / f"{member}.csv"
        if path.exists():
            print(f"kept {path.relative_to(ROOT)} (already exists; delete it to regenerate)")
            continue
        mine = [r for r in rows if r["question_id"] in qids]
        for r in mine:
            r["reviewer"] = r["reviewer"] or member.replace("_", " ").title()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(mine)
        print(f"wrote {path.relative_to(ROOT)} ({len(mine)} rows)")


def merge():
    rows = read(SHEET)
    index = {(r["question_id"], r["system"]): r for r in rows}
    done = 0
    for path in sorted(OUT.glob("*.csv")):
        for r in read(path):
            if r["human_correct"].strip().lower() not in {"yes", "no", "y", "n", "1", "0", "true", "false"}:
                continue
            target = index[(r["question_id"], r["system"])]
            for c in VERDICTS:
                target[c] = r[c]
            done += 1
    with open(SHEET, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"merged {done} of {len(rows)} verdicts into {SHEET.relative_to(ROOT)}; now re-run the notebook")


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1] if len(sys.argv) > 1 else "split"]()
