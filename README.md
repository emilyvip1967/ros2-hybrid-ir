# Evaluating Hybrid IR for ROS 2 Troubleshooting

CS6200 final project (Vi Phan). A 50-topic test collection for retrieving ROS 2 Jazzy documentation
passages from a developer's problem description, and a comparison of BM25, dense retrieval
(all-MiniLM-L6-v2, bge-small-en-v1.5), RRF and linear fusion, cross-encoder reranking, and a
chunking ablation.

## Reproduce every number

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install rank_bm25 sentence-transformers numpy scipy

# 1. Corpus: ROS 2 docs source, jazzy branch
git clone --depth 1 -b jazzy https://github.com/ros2/ros2_documentation.git data/ros2_documentation
python build_corpus.py data/ros2_documentation/source data/corpus.jsonl
#    -> 1466 passages (15 duplicates dropped)

# 2. All runs + judging pool (downloads 3 small models once; ~20 min on a laptop CPU/MPS)
python run_all.py data/corpus.jsonl
#    -> runs_final/*.txt, core_topics.txt, data/windows.jsonl
#    (judge_final.csv in this repo already contains all grades; run_all.py keeps them)

# 3. Evaluation
python evaluate_final.py
#    -> results/summary.csv, per_topic.csv, by_type.csv, significance.csv,
#       agreement.txt, failure_analysis.md, qrels.txt
```

If the GPU runs out of memory while embedding, lower `batch_size` in `embed()` in `run_all.py`.

## Files

| File | Contents |
|---|---|
| `build_corpus.py` | reST source to section passages (id, page title, section, URL, text) |
| `run_pilot.py` | 10-topic pilot (BM25, MiniLM, RRF); also provides tokenisation helpers |
| `run_all.py` | All 12 runs, core-set selection (seed 6200), judging pool |
| `evaluate_final.py` | P@10, nDCG@10, MRR@10, Recall@10, judged@10, randomization tests, per type, agreement |
| `topics.tsv` | 50 topics: id, type, query, narrative |
| `core_topics.txt` | The 30-topic core set |
| `judge_final.csv` | Every judged query-passage pair (1261) with grade and annotator |
| `overlap_judgments.csv` | Second annotator's grades for the 4 double-judged topics |
| `results/qrels.txt` | TREC qrels (0/1/2) |
| `runs_final/` | TREC run files, top 10 per topic |
| `guidelines.md` | Relevance guidelines with worked examples |
| `grader.html` | The judging tool (open locally in a browser) |
| `DATA_CARD.md` | Scope, annotation process, known limitations |
