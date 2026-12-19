# Data card: ROS 2 Troubleshooting Passage Retrieval collection

**Task.** Given a developer's ROS 2 problem description, rank documentation passages so that those
explaining the cause or giving the fix come first.

**Corpus.** 1,466 passages from 233 pages of the ROS 2 Jazzy documentation, built from the
ros2/ros2_documentation repository (jazzy branch) with `build_corpus.py`. Release notes and
project-governance pages are excluded. Passages are section-based (median 115 words); sections under
50 words are merged forward and sections over 400 words are split on paragraphs. The documentation is
published under CC BY 4.0 by Open Robotics; see the source repository for its license.

**Topics.** 50 TREC-style topics (query + narrative): 17 symptom, 17 error message, 16 how-to.
Written by the project author, modelled on typical Robotics Stack Exchange and ROS Discourse questions
(paraphrased; error strings kept verbatim). A stratified random core set of 30 topics (seed 6200).

**Judgments.** Graded 0/1/2 (not / partially / highly relevant) against the narrative, following
`guidelines.md`. Pool: union of the top 10 of nine passage-level systems, 1,261 pairs, all judged
(25.2 per topic). Four annotators: the author (493 pairs, incl. the 10-topic pilot) and three CS6200
classmates (259, 274, 235 pairs), split by whole topic, with TA approval. Judging was blind to the
system. Pilot grades began as AI-suggested labels reviewed and corrected by the author.

**Agreement.** Four core topics (115 pairs) double-judged: raw agreement 0.843, Cohen's kappa 0.733,
quadratic-weighted kappa 0.844. The qrels use the first annotator's grades.

**Known limitations.**
- One annotator per topic for 46 of 50 topics.
- Pool depth 10 from related systems: some relevant passages are unjudged; four topics (T2, T18, T21,
  T22) have no highly relevant passage in the pool.
- Fixed-window runs are scored with grades inferred from overlapping section passages (54-62% coverage).
- Topics written after reading the docs may share their vocabulary.
- Documentation only; forum answers and issue trackers are out of scope.
- Passage IDs depend on the jazzy branch at build time (December 2026); later doc edits may change them.
