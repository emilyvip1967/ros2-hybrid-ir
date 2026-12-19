"""Evaluate every run in runs_final/ against your grades in judge_final.csv.

Usage:
    python evaluate_final.py                    # reads judge_final.csv + overlap_judgments.csv

Relevant = grade >= 1 for P@10, MRR@10 and Recall@10; nDCG@10 uses the 0/1/2 grade as gain.
Recall@10 is relative to the judged pool. Unjudged passages count as non-relevant, and
coverage reports how much of each run's top 10 was judged.

Writes results/: qrels.txt, per_topic.csv, summary.csv, by_type.csv, significance.csv,
agreement.txt, failure_analysis.md
"""
import csv
import math
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DEPTH, N_PERM = 10, 10000
MAIN = ["bm25", "minilm", "rrf60"]
OUT = Path("results")
OUT.mkdir(exist_ok=True)

JUDGE = next((a for a in sys.argv[1:] if a.endswith(".csv")), "judge_final.csv")
rows = list(csv.DictReader(open(JUDGE, encoding="utf-8")))
qrels, types, core, text, pairs = defaultdict(dict), {}, set(), {}, []
for r in rows:
    types[r["topic"]] = r["type"]
    if r["core"] == "1":
        core.add(r["topic"])
    text[r["passage_id"]] = (r["page"], r["section"])
    g = r["my_grade"].strip()
    if g:
        qrels[r["topic"]][r["passage_id"]] = int(g)

missing = sum(1 for r in rows if not r["my_grade"].strip())
if missing:
    print(f"NOTE: {missing} pooled pairs have no my_grade"
          " (counted as 0)\n")

with open(OUT / "qrels.txt", "w") as f:
    for t in sorted(qrels, key=lambda x: int(x[1:])):
        for pid, g in qrels[t].items():
            f.write(f"{t} 0 {pid} {g}\n")

runs = {}
for p in sorted(Path("runs_final").glob("*.txt")):
    run = defaultdict(list)
    for line in open(p):
        tid, _, pid, *_ = line.split()
        run[tid].append(pid)
    runs[p.stem] = run
# Windows (chunking ablation) inherit grades from the section passages they span.
spans = {}
if Path("data/windows.jsonl").exists():
    import json
    for line in open("data/windows.jsonl", encoding="utf-8"):
        w_ = json.loads(line)
        spans[w_["id"]] = w_["spans"]


systems = [s for s in MAIN if s in runs] + sorted(s for s in runs if s not in MAIN)
# A topic counts only when every pooled pair from bm25/minilm/rrf60 has a grade
# (priority 1 or 3 rows), so half-graded topics never distort the means.
need = defaultdict(lambda: [0, 0])
for r in rows:
    if r.get("priority", "1") in ("1", "3"):
        need[r["topic"]][0] += 1
        need[r["topic"]][1] += bool(r["my_grade"].strip())
complete = {t for t, (n, done) in need.items() if n == done}
partial = sorted((t for t in need if t not in complete and need[t][1]), key=lambda x: int(x[1:]))
if partial:
    print(f"NOTE: skipping partly graded topics {' '.join(partial)}\n")
topics_all = sorted((t for t in qrels if t in complete), key=lambda x: int(x[1:]))
topics_core = [t for t in topics_all if t in core]


def metrics(ranked, rel, ideal_rel=None):
    ranked = ranked[:DEPTH]
    ideal_rel = rel if ideal_rel is None else ideal_rel
    p10 = sum(rel.get(d, 0) > 0 for d in ranked) / DEPTH
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked))
    ideal = sorted(ideal_rel.values(), reverse=True)[:DEPTH]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    rr = next((1 / (i + 1) for i, d in enumerate(ranked) if rel.get(d, 0) > 0), 0.0)
    n_rel = sum(g > 0 for g in ideal_rel.values())
    rec = sum(rel.get(d, 0) > 0 for d in ranked) / n_rel if n_rel else 0.0
    cov = sum(d in rel for d in ranked) / DEPTH
    return {"P@10": p10, "nDCG@10": dcg / idcg if idcg else 0.0, "MRR@10": rr,
            "R@10": rec, "judged@10": cov}


M = ["P@10", "nDCG@10", "MRR@10", "R@10", "judged@10"]
def metrics_for(s, t):
    if not s.startswith("chunk_"):
        return metrics(runs[s][t], qrels[t])
    # Windows: each relevant section passage is credited once, at the first window that
    # covers it (overlapping windows get no double credit). A window's gain is the best
    # not-yet-credited grade among its spanned passages. The ideal ranking stays the
    # passage-level one, so nDCG and recall are comparable across chunkings.
    q, ranked, credited = qrels[t], runs[s][t][:DEPTH], set()
    gains, judged = [], 0
    for d in ranked:
        sp = spans.get(d, [])
        new = [p for p in sp if p in q and q[p] > 0 and p not in credited]
        g = max((q[p] for p in new), default=0)
        credited.update(new)
        gains.append(g)
        judged += bool(new) or (sp and all(p in q for p in sp))
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(q.values(), reverse=True)[:DEPTH]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    n_rel = sum(g > 0 for g in q.values())
    return {"P@10": sum(g > 0 for g in gains) / DEPTH, "nDCG@10": dcg / idcg if idcg else 0.0,
            "MRR@10": next((1 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0),
            "R@10": len(credited) / n_rel if n_rel else 0.0, "judged@10": judged / DEPTH}


score = {s: {t: metrics_for(s, t) for t in topics_all} for s in systems}
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

with open(OUT / "per_topic.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["topic", "type", "core"] + [f"{s}_{m}" for s in systems for m in M[:4]])
    for t in topics_all:
        w.writerow([t, types[t], int(t in core)] +
                   [f"{score[s][t][m]:.3f}" for s in systems for m in M[:4]])

summary = []
for label, ts in (("core30", topics_core), ("all_judged", topics_all)):
    for s in systems:
        summary.append([label, s, len(ts)] + [f"{mean([score[s][t][m] for t in ts]):.3f}" for m in M])
with open(OUT / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["topic_set", "system", "n_topics"] + M)
    w.writerows(summary)

with open(OUT / "by_type.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["topic_set", "type", "n", "system", "P@10", "nDCG@10", "MRR@10"])
    for label, ts in (("core30", topics_core), ("all_judged", topics_all)):
        for qt in ("symptom", "error", "howto"):
            sub = [t for t in ts if types[t] == qt]
            for s in systems:
                w.writerow([label, qt, len(sub), s] +
                           [f"{mean([score[s][t][m] for t in sub]):.3f}" for m in ("P@10", "nDCG@10", "MRR@10")])


def randomization_test(a, b, rng):
    """Two-sided paired randomization (sign-flip) test on the mean difference."""
    d = [x - y for x, y in zip(a, b)]
    obs = abs(mean(d))
    hits = sum(abs(mean([x if rng.random() < 0.5 else -x for x in d])) >= obs - 1e-12
               for _ in range(N_PERM))
    return (hits + 1) / (N_PERM + 1)


rng = random.Random(0)
sig_systems = [s for s in systems if s in MAIN + ["bge", "ce_rrf60"]]
with open(OUT / "significance.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["topic_set", "A", "B", "mean_A", "mean_B", "diff", "p_randomization"])
    for label, ts in (("core30", topics_core), ("all_judged", topics_all)):
        for a, b in combinations(sig_systems, 2):
            xa = [score[a][t]["nDCG@10"] for t in ts]
            xb = [score[b][t]["nDCG@10"] for t in ts]
            w.writerow([label, a, b, f"{mean(xa):.3f}", f"{mean(xb):.3f}",
                        f"{mean(xa) - mean(xb):+.3f}", f"{randomization_test(xa, xb, rng):.4f}"])


def kappa(pairs, weighted=False):
    cats = [0, 1, 2]
    n = len(pairs)
    if not n:
        return float("nan")
    obs = defaultdict(int)
    for a, b in pairs:
        obs[(a, b)] += 1
    pa = {c: sum(a == c for a, _ in pairs) / n for c in cats}
    pb = {c: sum(b == c for _, b in pairs) / n for c in cats}
    wgt = (lambda i, j: (i - j) ** 2 / 4) if weighted else (lambda i, j: float(i != j))
    do = sum(wgt(i, j) * obs[(i, j)] / n for i in cats for j in cats)
    de = sum(wgt(i, j) * pa[i] * pb[j] for i in cats for j in cats)
    return 1 - do / de if de else float("nan")


with open(OUT / "agreement.txt", "w") as f:
    # Inter-annotator agreement on the double-judged topics
    if Path("overlap_judgments.csv").exists():
        ov = list(csv.DictReader(open("overlap_judgments.csv", encoding="utf-8")))
        iaa = [(int(r["grade_1"]), int(r["grade_2"])) for r in ov]
        f.write(f"Inter-annotator agreement on double-judged topics, n={len(iaa)} pairs\n")
        f.write(f"raw agreement {sum(a == b for a, b in iaa) / len(iaa):.3f}, Cohen kappa {kappa(iaa):.3f}, "
                f"quadratic-weighted kappa {kappa(iaa, True):.3f}\n")
        for t in sorted({r["topic"] for r in ov}, key=lambda x: int(x[1:])):
            sub = [(int(r["grade_1"]), int(r["grade_2"])) for r in ov if r["topic"] == t]
            r0 = next(r for r in ov if r["topic"] == t)
            f.write(f"  {t} ({r0['annotator_1']} vs {r0['annotator_2']}): n={len(sub)}, agreement "
                    f"{sum(a == b for a, b in sub) / len(sub):.2f}, kappa {kappa(sub):.2f}\n")
        f.write("confusion (rows = first annotator 0/1/2, cols = second 0/1/2):\n")
        for i in range(3):
            f.write("  " + " ".join(f"{sum(1 for a, b in iaa if a == i and b == j):4d}" for j in range(3)) + "\n")
    if "annotator" in rows[0]:
        cnt = defaultdict(int)
        for r in rows:
            cnt[r["annotator"]] += 1
        f.write("\nPairs judged per annotator: " + ", ".join(f"{a} {n}" for a, n in sorted(cnt.items())) + "\n")
    if Path("rejudge.csv").exists():
        first = {(r["topic"], r["passage_id"]): int(r["my_grade"]) for r in rows if r["my_grade"].strip()}
        rj = [(first[(r["topic"], r["passage_id"])], int(r["rejudge_grade"]))
              for r in csv.DictReader(open("rejudge.csv", encoding="utf-8"))
              if r["rejudge_grade"].strip() and (r["topic"], r["passage_id"]) in first]
        if rj:
            f.write(f"\nSelf-agreement (first pass vs blind re-judge), n={len(rj)}: agreement "
                    f"{sum(a == b for a, b in rj) / len(rj):.3f}, kappa {kappa(rj):.3f}\n")

# Failure analysis: topics where bm25 / minilm / rrf60 disagree most
main_avail = [s for s in MAIN if s in runs]
gap = sorted(topics_all, key=lambda t: -(max(score[s][t]["nDCG@10"] for s in main_avail) -
                                         min(score[s][t]["nDCG@10"] for s in main_avail)))
with open(OUT / "failure_analysis.md", "w") as f:
    for t in gap[:8]:
        q = next(r["query"] for r in rows if r["topic"] == t)
        f.write(f"## {t} ({types[t]}): {q}\n\n")
        f.write(" | ".join(f"{s} nDCG {score[s][t]['nDCG@10']:.2f}" for s in main_avail) + "\n\n")
        for s in main_avail:
            f.write(f"**{s} top 5**\n\n")
            for i, d in enumerate(runs[s][t][:5], 1):
                g = qrels[t].get(d, "unjudged")
                f.write(f"{i}. [{g}] {text.get(d, ('?', '?'))[0]} › {text.get(d, ('?', '?'))[1]}\n")
            f.write("\n")

print(open(OUT / "agreement.txt").read())
for label in ("core30", "all_judged"):
    print(f"== {label} ==")
    print(f"{'system':<11}" + "".join(f"{m:>10}" for m in M))
    for row in summary:
        if row[0] == label:
            print(f"{row[1]:<11}" + "".join(f"{v:>10}" for v in row[3:]))
    print()
print("Wrote results/ (qrels, per_topic, summary, by_type, significance, agreement, failure_analysis)")
