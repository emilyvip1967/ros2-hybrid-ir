"""Score the runs against your grades in judge.csv.

Usage:
    python evaluate.py

Relevant for P@10 = grade 1 or 2. nDCG@10 uses the grade as the gain (0/1/2).
Writes results_per_topic.csv and prints the summary tables.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

DEPTH = 10

qrels, types, unjudged = defaultdict(dict), {}, 0
for r in csv.DictReader(open("judge.csv", encoding="utf-8")):
    types[r["topic"]] = r["type"]
    if r["grade"].strip() == "":
        unjudged += 1
        continue
    qrels[r["topic"]][r["passage_id"]] = int(r["grade"])
if unjudged:
    print(f"WARNING: {unjudged} passages in judge.csv have no grade; they count as 0.\n")

runs = {}
for path in sorted(Path("runs").glob("*.txt")):
    run = defaultdict(list)
    for line in open(path):
        tid, _, pid, rank, _, _ = line.split()
        run[tid].append(pid)
    runs[path.stem] = run
order = [s for s in ("bm25", "dense", "rrf") if s in runs]


def p_at_k(ranked, rel):
    return sum(1 for pid in ranked[:DEPTH] if rel.get(pid, 0) > 0) / DEPTH


def ndcg_at_k(ranked, rel):
    dcg = sum(rel.get(pid, 0) / math.log2(i + 2) for i, pid in enumerate(ranked[:DEPTH]))
    ideal = sorted(rel.values(), reverse=True)[:DEPTH]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


topics = sorted(types, key=lambda t: int(t[1:]))
scores = {s: {t: (p_at_k(runs[s][t], qrels[t]), ndcg_at_k(runs[s][t], qrels[t])) for t in topics}
          for s in order}

with open("results_per_topic.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["topic", "type"] + [f"{s}_{m}" for s in order for m in ("P@10", "nDCG@10")])
    for t in topics:
        w.writerow([t, types[t]] + [f"{v:.3f}" for s in order for v in scores[s][t]])


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


print("Per topic nDCG@10")
print("topic  type     " + "".join(f"{s:>8}" for s in order))
for t in topics:
    print(f"{t:<6} {types[t]:<8} " + "".join(f"{scores[s][t][1]:8.3f}" for s in order))

print("\nMean over all topics")
print(f"{'system':<8}{'P@10':>8}{'nDCG@10':>10}")
for s in order:
    print(f"{s:<8}{mean([scores[s][t][0] for t in topics]):8.3f}"
          f"{mean([scores[s][t][1] for t in topics]):10.3f}")

print("\nMean nDCG@10 by query type")
for qt in sorted(set(types.values())):
    ts = [t for t in topics if types[t] == qt]
    print(f"{qt:<8}(n={len(ts)}) " + "  ".join(f"{s} {mean([scores[s][t][1] for t in ts]):.3f}"
                                              for s in order))

if len(order) > 1:
    print("\nPaired t-test on nDCG@10 (only 10 topics, so treat p-values as indicative)")
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a = [scores[order[i]][t][1] for t in topics]
            b = [scores[order[j]][t][1] for t in topics]
            print(f"{order[i]} vs {order[j]}: p = {stats.ttest_rel(a, b).pvalue:.3f}")
