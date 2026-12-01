# Figure captions (draft, for the paper and slides)

All figures share one style (`src/plot_style.py`): the same fonts and sizes, a colorblind-checked palette in which **red is always negative links** and **blue positive links** (line charts of methods skip both), and gray for reference lines (chance, null models, baselines). Every figure is rebuilt by `run_all.sh`; numbers in the captions come from the matching `results/` CSV and `results/partN_SUMMARY.md`.

| Figure | Script | Use |
|---|---|---|
| `pipeline_overview` | `pipeline_diagram.py` | paper Fig. 1, slide 2 |
| `part1_roles` | `part1_roles.py` | RQ2 |
| `part1_triads` | `part1_triads.py` | structure (balance) |
| `part2_community_sizes` | `part2_communities.py` | appendix |
| `part2_hostility` | `part2_polarization.py` | RQ1 |
| `part2_hostility_time` | `part2_temporal.py` | RQ3 |
| `part2_burstiness` | `part2_temporal.py` | RQ3 (appendix) |
| `part3_curves` | `part3_main.py` | RQ4 |
| `prelim_*` | `prelim_analysis.py` | 11/24 project update only; superseded, not for the paper |

**pipeline_overview.** Project pipeline. SNAP Reddit hyperlinks are cleaned into a data contract (core graph of 7,854 subreddits with at least 20 links). Part 1 describes structure and roles (RQ2), Part 2 finds communities and measures polarization and hostility over time (RQ1, RQ3), and Part 3 predicts a subreddit's first negative link to another (RQ4), using Part 2's communities as features.

**part1_roles.** Top-100 attackers (most negative links sent) and top-100 targets (most negative links received) compared with the other 7,677 core subreddits, on degree, PageRank, betweenness and the share of negative links sent and received (box plots without outliers; log axes drop zeros). Both groups are much more central than the rest (all 12 Mann-Whitney tests Bonferroni p < 0.001), and attackers send a far higher share of negative links (median 20% vs. 1.6%).

**part1_triads.** Signed triangles in the undirected core graph (2.32M triangles; a pair's sign is the majority sign of its links). Left: share of each triangle type, observed (red) vs. 100 sign-shuffled networks (gray, ± 1 sd), with tied pairs signed negative. Right: observed / null ratio under three tie rules (circles: ties negative, squares: ties positive, triangles: ties dropped). Triangles with two or three negative edges are 1.4–3.2x more common than chance under every rule, which fits weak rather than strong structural balance.

**part2_community_sizes.** Community size against rank (log-log) for Leiden, Louvain and spectral clustering on the positive-link core graph. Leiden (used throughout) finds 47 communities (modularity 0.498); the 12 largest hold 78% of subreddits.

**part2_hostility.** Negative links between the 12 largest Leiden communities, all years. Left: percentage of links from the row (source) community to the column (target) community that are negative. Right: each cell's rate relative to its source row's overall rate (log2; red = more negative than the source usually is). Gray cells have fewer than 100 links or no negative link. Negativity is mainly a property of the source: Politics, news & drama (C1) sends 20% negative links, topical communities 3–6%; among cells that differ significantly from the source's own rate (Bonferroni), the most over-targeted all point into C1.

**part2_hostility_time.** Negative-link rate between labeled communities per quarter (bands: 95% Wilson intervals; dashed: all core links; 2017Q2 is April only). Left: the pairs with the most negative links, on the fixed all-data communities. Middle: the most over-targeted pairs relative to the source's own rate (dotted: that rate), fixed communities. Right: the most negative pairs when each quarter has its own Leiden partition matched to the labels (noisy; quarterly communities are unstable, which is why the fixed communities are used). The overall negative share is flat at 10–12% per quarter; only C1 → C7 and C1 → C0 trend downward.

**part2_burstiness.** Weekly negative links (red) and positive links divided by 10 (blue) in the core graph; black dots mark the top 1% of weeks by negative links. Negative links are no burstier than linking overall (top-1% weeks hold 1.6% of negative links, the same as with signs shuffled).

**part3_curves.** ROC (top) and precision-recall (bottom) curves on the test window (Oct 2016–Apr 2017) for predicting a subreddit's first negative link to another, with hard negatives (pairs that link only positively in the window, left) and random negatives (pairs that do not link, right). Lines: the best heuristic chosen on validation, logistic regression and gradient boosting on pair features, node2vec (Hadamard + node vectors) and GraphSAGE (seed 42; legend AUC/AP for GraphSAGE are means over 3 seeds). Dashed: chance. With hard negatives the learned models reach AUC 0.75–0.76 vs. 0.70 for the attacker's past negativity; with random negatives every plotted method is near ceiling (AUC ≥ 0.968).
