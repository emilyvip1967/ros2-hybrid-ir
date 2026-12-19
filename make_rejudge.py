"""Draw a blind 20% re-judge sample from judge_final.csv.

Usage:  python make_rejudge.py     -> rejudge.csv (fill in rejudge_grade, don't look at old grades)
Stratified by your first-pass grade so 0s don't swamp the sample. Run it AFTER you finish
grading, and do the re-judge as late as possible (ideally after a break of several hours).
"""
import csv
import random

rows = [r for r in csv.DictReader(open("judge_final.csv", encoding="utf-8")) if r["my_grade"].strip()]
rng = random.Random(2026)
sample = []
for g in ("0", "1", "2"):
    grp = [r for r in rows if r["my_grade"].strip() == g]
    sample += rng.sample(grp, round(0.2 * len(grp)))
rng.shuffle(sample)
keep = ["topic", "query", "narrative", "passage_id", "page", "section", "url", "text"]
with open("rejudge.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keep + ["rejudge_grade"])
    w.writeheader()
    for r in sample:
        w.writerow({**{k: r[k] for k in keep}, "rejudge_grade": ""})
print(f"rejudge.csv: {len(sample)} of {len(rows)} graded pairs (20%). Fill in rejudge_grade blind.")
