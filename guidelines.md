# Relevance guidelines: ROS 2 troubleshooting test collection

Judge each passage **against the narrative**, not the query words. Imagine the developer
in the narrative reading only this passage.

| Grade | Meaning | Test |
|---|---|---|
| **2** highly relevant | Explains the cause of this problem or gives the fix / steps directly | "After reading this, they could fix it or do it." |
| **1** partially relevant | Useful background, a diagnostic tool, or a fix for only part of the problem | "It moves them closer, but they still need another page." |
| **0** not relevant | Shares vocabulary or the same page, but would not help this developer | "They would close it and keep searching." |

## Rules for close calls

1. **The narrative decides.** If the narrative rules a cause out, a passage about that cause is 0 even if it is a perfect answer to a similar problem.
2. **Same page is not enough.** Judge the section, not the page it lives on.
3. **Diagnose ≠ fix.** A tool that only shows the problem (ros2 topic info, QoS events, view_frames when the issue is elsewhere) is at most 1.
4. **Partial fix = 1.** Covers one of two required steps (e.g. sourcing the underlay but not the overlay).
5. **Concept without application = 1** only if the concept is the one named in the narrative; otherwise 0.
6. **Language variants count the same.** The C++ and Python versions of the same tutorial step get the same grade.
7. **Don't reward length or truncation.** If the excerpt in judge_final.csv is cut off, open the URL before deciding between 1 and 2.
8. **Be consistent across topics.** If a passage is the canonical fix named in the narrative, it should be a 2 every time it appears.

## Worked borderline examples (from the pilot)

1. **T1 vs T2, "About Domain ID › Overview".** T1 (subscriber gets nothing): **2**, different domain IDs are a direct cause. T2 (topic visible in ros2 topic list, RViz empty): **0**, the visible topic proves the domain ID already matches. Same passage, opposite grades (rule 1).
2. **T4, "Configuring environment › Source the setup files".** **1**: it sources the ROS underlay, but the problem is the unsourced workspace overlay (rule 4).
3. **T6, "Understanding services › ros2 service call".** **0**: matches "service call" but is the command-line tool, not the in-callback deadlock (vocabulary match only).
4. **T5, "Configuring environment › The ROS_DOMAIN_ID variable".** **0**: same page as the fix, wrong section (rule 2).
5. **T2, "QoS settings › QoS events".** **1**: shows how to detect the incompatibility, not how to fix it (rule 3).
6. **T8, "Understanding topics › ros2 topic pub".** **0**: matches "publish" but says nothing about durability or late joiners.
7. **T10, "Installation troubleshooting".** **0**: install-level problems, not a missing package dependency in a workspace build.
