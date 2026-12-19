"""Final experiment: every system on all 50 topics, plus the judging pool.

Usage:
    python run_all.py data/corpus.jsonl            # full run (downloads 3 small models once)
    python run_all.py data/corpus.jsonl --bm25-only

Systems (top-10 TREC runs in runs_final/):
    bm25            BM25Okapi over title + section + text
    minilm          all-MiniLM-L6-v2, exact cosine
    bge             bge-small-en-v1.5, exact cosine (second embedding model)
    rrf60           RRF(bm25, minilm), k=60          <- main hybrid
    rrf10, rrf100   RRF k variants
    rrf60_bge       RRF(bm25, bge), k=60
    linear          0.5 * minmax(bm25) + 0.5 * minmax(cosine minilm)
    ce_rrf60        cross-encoder ms-marco-MiniLM-L-6-v2 reranking the top 50 of rrf60

    chunk_bm25, chunk_minilm, chunk_bge   same retrievers over fixed 200-word windows
                                          (50-word overlap), for the chunking ablation

Judging pool (judge_final.csv): union of the top 10 of EVERY passage-level system for all
50 topics, core topics first. Grades already in judge.csv are carried over:
    my_grade  = your own grade (report judgments or a my_grade column you filled in)
    ai_grade  = the AI pre-label, kept only for the agreement analysis
--core-only pools just bm25/minilm/rrf60 (the B/B+ requirement) if time runs out.
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from run_pilot import tokenize, passage_text

DEPTH, CAND = 10, 100
SEED = 6200
OUT = Path("runs_final")
CORE_PER_TYPE = 10


def load_topics(path="topics.tsv"):
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))


def choose_core(topics):
    """Stratified random core set: 10 topics per query type, fixed seed."""
    rng, core = random.Random(SEED), []
    for qt in ("symptom", "error", "howto"):
        ids = sorted((t["topic"] for t in topics if t["type"] == qt), key=lambda x: int(x[1:]))
        core += rng.sample(ids, CORE_PER_TYPE)
    return sorted(core, key=lambda x: int(x[1:]))


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def top(scores, n=CAND):
    return list(np.argsort(-scores, kind="stable")[:n])


def embed(passages, queries, name, query_prefix="", cache_tag="psg"):
    from sentence_transformers import SentenceTransformer
    cache = Path("data") / f"emb_{cache_tag}_{name.split('/')[-1]}.npy"
    model = SentenceTransformer(name)
    if cache.exists() and len(np.load(cache)) == len(passages):
        doc = np.load(cache)
    else:
        doc = model.encode([passage_text(p) for p in passages], batch_size=16,
                           normalize_embeddings=True, show_progress_bar=True)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, doc)
    q = model.encode([query_prefix + t["query"] for t in queries], normalize_embeddings=True)
    return q @ doc.T  # exact cosine, shape (n_topics, n_passages)


def make_windows(passages, size=200, step=150):
    """Fixed 200-word windows (50-word overlap) over each page, ignoring section boundaries.
    Each window records which section passages it spans, so its grade can be inferred."""
    pages, order = {}, []
    for p in passages:
        key = p["url"].split("#")[0]
        if key not in pages:
            pages[key], _ = [], order.append(key)
        pages[key].append(p)
    windows = []
    for key in order:
        words, owner = [], []
        for p in pages[key]:
            w = p["text"].split()
            words += w
            owner += [p["id"]] * len(w)
        starts = list(range(0, max(len(words) - size, 0) + 1, step))
        if starts[-1] + size < len(words):
            starts.append(len(words) - size)
        for j, st in enumerate(starts):
            span = list(dict.fromkeys(owner[st:st + size]))
            first = pages[key][0]
            windows.append({"id": f"win--{first['id'].split('--')[0]}--{j}", "page_title": first["page_title"],
                            "section": "", "url": key, "text": " ".join(words[st:st + size]),
                            "spans": span})
    return windows


def rrf(ranked_lists, k):
    s = {}
    for ranked in ranked_lists:
        for r, i in enumerate(ranked, 1):
            s[i] = s.get(i, 0.0) + 1.0 / (k + r)
    return sorted(s, key=lambda i: (-s[i], i))[:CAND]


def write_trec(run, passages, name):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.txt", "w") as f:
        for tid, ranked in run.items():
            for r, i in enumerate(ranked[:DEPTH], 1):
                f.write(f"{tid} Q0 {passages[i]['id']} {r} {1.0 / r:.4f} {name}\n")


def main(corpus, bm25_only=False, core_only=False):
    passages = [json.loads(l) for l in open(corpus, encoding="utf-8")]
    topics = load_topics()
    tids = [t["topic"] for t in topics]
    core = choose_core(topics)
    Path("core_topics.txt").write_text("\n".join(core) + "\n")
    print(f"{len(passages)} passages, {len(topics)} topics, core set: {' '.join(core)}")

    bm25 = BM25Okapi([tokenize(passage_text(p)) for p in passages])
    bm25_s = np.array([bm25.get_scores(tokenize(t["query"])) for t in topics])
    runs = {"bm25": {tid: top(bm25_s[i]) for i, tid in enumerate(tids)}}

    if not bm25_only:
        mini_s = embed(passages, topics, "sentence-transformers/all-MiniLM-L6-v2")
        bge_s = embed(passages, topics, "BAAI/bge-small-en-v1.5",
                      "Represent this sentence for searching relevant passages: ")
        runs["minilm"] = {tid: top(mini_s[i]) for i, tid in enumerate(tids)}
        runs["bge"] = {tid: top(bge_s[i]) for i, tid in enumerate(tids)}
        for k in (10, 60, 100):
            runs[f"rrf{k}"] = {t: rrf([runs["bm25"][t], runs["minilm"][t]], k) for t in tids}
        runs["rrf60_bge"] = {t: rrf([runs["bm25"][t], runs["bge"][t]], 60) for t in tids}
        runs["linear"] = {tid: top(0.5 * minmax(bm25_s[i]) + 0.5 * minmax(mini_s[i]))
                          for i, tid in enumerate(tids)}

        from sentence_transformers import CrossEncoder
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        runs["ce_rrf60"] = {}
        for t in topics:
            cand = runs["rrf60"][t["topic"]][:50]
            sc = ce.predict([(t["query"], passage_text(passages[i])) for i in cand])
            runs["ce_rrf60"][t["topic"]] = [cand[j] for j in np.argsort(-sc, kind="stable")]

    # ---------- chunking ablation (A tier) ----------
    windows = make_windows(passages)
    with open("data/windows.jsonl", "w", encoding="utf-8") as f:
        for w_ in windows:
            f.write(json.dumps({"id": w_["id"], "spans": w_["spans"]}) + "\n")
    print(f"chunking ablation: {len(windows)} fixed 200-word windows")
    wb = BM25Okapi([tokenize(passage_text(w_)) for w_ in windows])
    chunk_runs = {"chunk_bm25": {t["topic"]: top(wb.get_scores(tokenize(t["query"]))) for t in topics}}
    if not bm25_only:
        for short, name, pref in (("minilm", "sentence-transformers/all-MiniLM-L6-v2", ""),
                                  ("bge", "BAAI/bge-small-en-v1.5",
                                   "Represent this sentence for searching relevant passages: ")):
            sims = embed(windows, topics, name, pref, cache_tag="win")
            chunk_runs[f"chunk_{short}"] = {t["topic"]: top(sims[i]) for i, t in enumerate(topics)}
    for name, run in chunk_runs.items():
        write_trec(run, windows, name)

    for name, run in runs.items():
        write_trec(run, passages, name)
    print("wrote", ", ".join(f"{OUT}/{n}.txt" for n in runs))

    # ---------- judging pool ----------
    old = {}
    if Path("judge.csv").exists():
        for r in csv.DictReader(open("judge.csv", encoding="utf-8")):
            key = (r["topic"], r["passage_id"])
            mine = (r.get("my_grade") or "").strip()
            if not mine and r.get("grade_source") in ("report", "you"):
                mine = r["grade"].strip()
            ai = r["grade"].strip() if r.get("grade_source") == "ai_assisted" else ""
            old[key] = (mine, ai)
    if Path("judge_final.csv").exists():  # keep work already done in the new file
        for r in csv.DictReader(open("judge_final.csv", encoding="utf-8")):
            m, a = old.get((r["topic"], r["passage_id"]), ("", ""))
            old[(r["topic"], r["passage_id"])] = (r["my_grade"].strip() or m, r["ai_grade"].strip() or a)

    # Pool every passage-level system so all final runs are fully judged (A- pool coverage).
    pool_sys = list(runs)
    if core_only:
        pool_sys = [s for s in ("bm25", "minilm", "rrf60") if s in runs]
    pilot = {f"T{i}" for i in range(1, 11)}
    # order: core topics first (judge these first), then the other 20 topics
    pool_topics = sorted(topics, key=lambda t: (t["topic"] not in core and t["topic"] not in pilot,
                                                t["topic"] not in core, int(t["topic"][1:])))

    rows, rng = [], random.Random(42)
    for t in pool_topics:
        pool = {passages[i]["id"]: passages[i] for s in pool_sys for i in runs[s][t["topic"]][:DEPTH]}
        items = list(pool.values())
        rng.shuffle(items)  # judge blind to the system
        for p in items:
            mine, ai = old.get((t["topic"], p["id"]), ("", ""))
            rows.append({"topic": t["topic"], "type": t["type"], "core": int(t["topic"] in core),
                         "query": t["query"], "narrative": t["narrative"], "passage_id": p["id"],
                         "page": p["page_title"], "section": p["section"], "url": p["url"],
                         "text": p["text"][:900].replace("\n", " "),
                         "systems": "+".join(sorted(s for s in pool_sys
                                                    if p["id"] in {passages[i]["id"] for i in runs[s][t["topic"]][:DEPTH]})),
                         "ai_grade": ai, "my_grade": mine})
    # priority: 1 core topic, found by bm25/minilm/rrf60 (needed for B/B+)
    #           2 core topic, found only by the extra systems (A- pool coverage)
    #           3 other 20 topics, bm25/minilm/rrf60 (A- full topic set)
    #           4 other 20 topics, extra systems only
    main3 = {"bm25", "minilm", "rrf60"}
    for r in rows:
        in_main = bool(main3 & set(r["systems"].split("+"))) or not (main3 & set(pool_sys))
        r["priority"] = (1 if in_main else 2) if r["core"] else (3 if in_main else 4)
    rows.sort(key=lambda r: (r["priority"], int(r["topic"][1:])))
    rows = [{"priority": r.pop("priority"), **r} for r in rows]
    with open("judge_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    todo = sum(1 for r in rows if not r["my_grade"])
    print(f"judge_final.csv: {len(rows)} pooled pairs over {len(pool_topics)} topics "
          f"(pool = {'+'.join(pool_sys)}); {todo} still need your grade")
    by = {}
    for r in rows:
        if not r["my_grade"]:
            by[r["priority"]] = by.get(r["priority"], 0) + 1
    print("  still to grade by priority (work top to bottom): " +
          ", ".join(f"P{k}={by.get(k, 0)}" for k in (1, 2, 3, 4)))


if __name__ == "__main__":
    main(sys.argv[1], bm25_only="--bm25-only" in sys.argv, core_only="--core-only" in sys.argv)
