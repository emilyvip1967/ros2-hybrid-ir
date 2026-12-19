"""Pilot experiment: BM25 vs dense (MiniLM) vs hybrid (RRF, k=60) on 10 ROS 2 topics.

Usage:
    python run_pilot.py data/corpus.jsonl

Writes:
    runs/bm25.txt, runs/dense.txt, runs/rrf.txt   top-10 runs in TREC format
    judge.csv                                     the pooled passages to grade (0/1/2)

Rows whose grade is already filled come from the judgments in the progress report.
Fill in every empty grade, then run:  python evaluate.py
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DEPTH = 10
RRF_K = 60

TOPICS = [
    ("T1", "symptom", "why is my ros2 subscriber not receiving messages",
     "Publisher and subscriber run without errors but no messages arrive. Relevant: why they fail to connect "
     "(incompatible QoS, different domain IDs, mismatched topic names or types). General topic descriptions "
     "with no diagnostic help are partially relevant at most."),
    ("T2", "symptom", "lidar topic shows up in ros2 topic list but rviz displays nothing",
     "The topic exists, so discovery and domain ID are fine. Likely a best-effort publisher with a reliable "
     "subscriber. Relevant: reliability compatibility or the sensor data profile."),
    ("T3", "symptom", "ros2 nodes on two different computers can't see each other",
     "Nodes work on one machine but are not discovered across machines on the same network. Relevant: "
     "discovery range settings, matching domain IDs, multicast or firewall issues."),
    ("T4", "error", "Package 'my_robot_pkg' not found after colcon build",
     "Build succeeded but ros2 run / ros2 launch cannot find the package. Usual cause: the workspace overlay "
     "is not sourced. Relevant: sourcing install/setup.bash after a build."),
    ("T5", "error", "ros2: command not found",
     "ROS 2 is installed but the shell does not recognise ros2. Relevant: sourcing /opt/ros/jazzy/setup.bash, "
     "once or in .bashrc."),
    ("T6", "symptom", "service call inside a timer callback hangs forever",
     "A synchronous service call inside a callback never returns: an executor deadlock. Relevant: callback "
     "groups, multi-threaded executors, avoiding deadlocks."),
    ("T7", "error", "Lookup would require extrapolation into the future tf2",
     "A tf2 lookup fails with a timing error. Relevant: tf2 timestamps, waiting for transforms, debugging "
     "tf trees."),
    ("T8", "symptom", "subscriber started late never gets the map message",
     "A message published once (e.g. a map) is missed by nodes that start later. Relevant: durability, "
     "transient local vs volatile, and the need for both sides to match."),
    ("T9", "howto", "how do I load parameters from a yaml file when launching a node",
     "The node should start with parameter values from a YAML file. Relevant: the file format and how to "
     "pass it on the command line or in a launch file."),
    ("T10", "error", "colcon build Could not find a package configuration file provided by",
     "CMake fails because a dependency is missing. Relevant: installing dependencies with rosdep and "
     "declaring them in package.xml."),
]

# Judgments already made in the progress report: (topic, substring of passage id, grade)
REPORT_JUDGMENTS = [
    ("T1", "about-quality-of-service-settings--qos-compatibilities--", 2),
    ("T1", "about-domain-id--overview", 2),
    ("T1", "understanding-ros2-topics--tasks-4-ros2-topic-echo", 1),
    ("T1", "understanding-ros2-topics--tasks-5-ros2-topic-info", 1),
    ("T1", "qos-policies-comparison-to-ros-1", 0),
    ("T2", "about-quality-of-service-settings--qos-compatibilities--", 2),
    ("T2", "about-quality-of-service-settings--qos-profiles", 2),
    ("T2", "about-domain-id--overview", 0),
    ("T3", "improved-dynamic-discovery--configuration-parameters", 2),
    ("T3", "installation-troubleshooting--linux-firewall-blocks-multicast", 2),
    ("T3", "3-1-the-ros-domain-id", 1),
    ("T3", "about-domain-id--choosing-a-domain-id", 1),
    ("T4", "colcon-tutorial--basics-source-the-environment", 2),
    ("T4", "creating-your-first-ros2-package--tasks-3-source-the-setup-file", 2),
    ("T4", "configuring-ros2-environment--tasks-1-source-the-setup-files", 1),
    ("T4", "colcon-tutorial--setup-colcon-cd", 0),
    ("T5", "configuring-ros2-environment--tasks-1-source-the-setup-files", 2),
    ("T5", "configuring-ros2-environment--tasks-2-add-sourcing", 2),
    ("T5", "3-1-the-ros-domain-id", 0),
    ("T6", "using-callback-groups--avoiding-deadlocks", 2),
    ("T6", "about-executors--callback-groups", 1),
    ("T6", "about-executors--types-of-executors", 1),
    ("T6", "understanding-ros2-services--tasks-7-ros2-service-cal", 0),
    ("T7", "debugging-tf2-problems--", 2),
    ("T7", "learning-about-tf2-and-time", 2),
    ("T7", "writing-a-tf2-broadcaster", 1),
    ("T7", "about-tf2--overview", 1),
    ("T8", "about-quality-of-service-settings--qos-compatibilities--", 2),
    ("T8", "about-quality-of-service-settings--qos-policies--0", 2),
    ("T8", "about-quality-of-service-settings--qos-profiles", 1),
    ("T8", "understanding-ros2-topics--tasks-7-ros2-topic-pub", 0),
    ("T9", "understanding-ros2-parameters--tasks-7-load-paramet", 2),
    ("T9", "2-parameters-2-2-loading-parameters-from-yaml", 2),
    ("T9", "understanding-ros2-parameters--tasks-5-ros2-param-d", 1),
    ("T9", "about-parameters--overview", 1),
    ("T10", "rosdep--how-do-i-use-the-rosdep-tool", 2),
    ("T10", "creating-a-workspace--tasks-4-resolve-dependencies", 2),
    ("T10", "creating-your-first-ros2-package--tasks-6-customize-package-xml", 1),
]


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def passage_text(p):
    return f"{p['page_title']}. {p['section']}. {p['text']}"


def bm25_run(passages, queries):
    bm25 = BM25Okapi([tokenize(passage_text(p)) for p in passages])
    return {tid: list(np.argsort(-bm25.get_scores(tokenize(q)))[:100]) for tid, q in queries}


def dense_run(passages, queries, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    doc_emb = model.encode([passage_text(p) for p in passages], batch_size=64,
                           normalize_embeddings=True, show_progress_bar=True)
    q_emb = model.encode([q for _, q in queries], normalize_embeddings=True)
    sims = q_emb @ doc_emb.T  # exact cosine search
    return {tid: list(np.argsort(-sims[i])[:100]) for i, (tid, _) in enumerate(queries)}


def rrf_run(*runs, k=RRF_K):
    fused = {}
    for tid in runs[0]:
        scores = {}
        for run in runs:
            for rank, idx in enumerate(run[tid], start=1):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
        fused[tid] = sorted(scores, key=scores.get, reverse=True)[:100]
    return fused


def write_trec(run, passages, path, name):
    with open(path, "w") as f:
        for tid, ranked in run.items():
            for rank, idx in enumerate(ranked[:DEPTH], start=1):
                f.write(f"{tid} Q0 {passages[idx]['id']} {rank} {1.0 / rank:.4f} {name}\n")


def main(corpus_path, use_dense=True):
    passages = [json.loads(line) for line in open(corpus_path, encoding="utf-8")]
    queries = [(t[0], t[2]) for t in TOPICS]
    print(f"{len(passages)} passages, {len(queries)} topics")

    runs = {"bm25": bm25_run(passages, queries)}
    if use_dense:
        runs["dense"] = dense_run(passages, queries)
        runs["rrf"] = rrf_run(runs["bm25"], runs["dense"])

    Path("runs").mkdir(exist_ok=True)
    for name, run in runs.items():
        write_trec(run, passages, f"runs/{name}.txt", name)
        print(f"wrote runs/{name}.txt")

    # Pool: union of every system's top 10, shuffled so you judge without knowing the system
    old = {}
    if Path("judge.csv").exists():  # keep grades you already entered
        for r in csv.DictReader(open("judge.csv", encoding="utf-8")):
            if r["grade"].strip():
                old[(r["topic"], r["passage_id"])] = r["grade"].strip()

    rows, rng = [], random.Random(42)
    for tid, qtype, query, narrative in TOPICS:
        pool = {passages[i]["id"]: passages[i] for run in runs.values() for i in run[tid][:DEPTH]}
        items = list(pool.values())
        rng.shuffle(items)
        for p in items:
            grade, source = old.get((tid, p["id"]), ""), "you" if (tid, p["id"]) in old else ""
            if not grade:
                for t, sub, g in REPORT_JUDGMENTS:
                    if t == tid and sub in p["id"]:
                        grade, source = str(g), "report"
                        break
            rows.append({"topic": tid, "type": qtype, "query": query, "narrative": narrative,
                         "passage_id": p["id"], "page": p["page_title"], "section": p["section"],
                         "url": p["url"], "text": p["text"][:700].replace("\n", " "),
                         "grade": grade, "grade_source": source})

    with open("judge.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    todo = sum(1 for r in rows if not r["grade"])
    print(f"wrote judge.csv: {len(rows)} pooled passages, {len(rows) - todo} already graded, "
          f"{todo} left for you to grade")


if __name__ == "__main__":
    main(sys.argv[1], use_dense="--no-dense" not in sys.argv)
