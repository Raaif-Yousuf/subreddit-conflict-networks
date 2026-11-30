# Part 3 summary (draft, #19–#21): predicting new negative links (RQ4)

Scripts (run from `src/`): `part3_task.py`, `part3_heuristics.py`, `part3_features.py`. Still to come: node2vec (#22), GNN (#23), ablations (#24), main table and figure (#25).

- **Task (#19)** (`part3_task.py`, `part3_task_stats.csv`): predict which directed pairs (u, v) of core subreddits get their **first** negative link u → v in a label window, using only the links before it.
  - Splits follow the plan: train = graph before 2016-04, labels Apr–Jun 2016; val = graph before 2016-07, labels Jul–Sep 2016; test = graph before 2016-10, labels Oct 2016–Apr 2017 (7 months).
  - Candidates are pairs whose endpoints both linked before the window. Positives: 2,400 / 2,471 / 5,537 (train / val / test). Repeat attacks are excluded: 39–46% of the pairs with a negative link in a window had one before (1,982 / 2,083 / 3,574). Another 187–639 new negative pairs per window involve a subreddit with no earlier link (cold start, not scored).
  - Two 1:1 negative sets (seed 42): **random** pairs with no link in the window, and **hard** pairs whose window links are all positive.
  - Metrics: ROC-AUC, AP and Hits@50 (share of positives above the 50th-highest negative, ties count as misses).
- **Heuristics (#20)** (`part3_heuristics.csv`; test split, random / hard negatives):
  - Neighborhood scores solve the random setting but not the hard one: Adamic-Adar AUC 0.959 / 0.579, common neighbors 0.953 / 0.586, preferential attachment 0.933 / 0.593, Jaccard 0.869 / 0.524. Random negatives are mostly pairs of small, distant subreddits (61% of test random negatives share no neighbor, vs. 2% of positives), so "are these two connected at all" already separates them.
  - The attacker's own history is the best hard-setting heuristic: source negativity (negative links u sent before) AUC 0.854 / 0.692, attacker × target 0.879 / 0.670.
  - "Did u attack v before?" cannot score anything here, because positives are new pairs by definition. The closest variant, retaliation (v attacked u before), is near chance (0.520 / 0.506): only 4.1% of new attacks answer an earlier attack (2.8% of hard negatives also have one). A prior positive link u → v helps only in the random setting (0.702 / 0.503).
  - Val numbers are within 0.02 AUC of test for every heuristic.
- **Feature models (#21)** (`part3_feature_models.csv`, `part3_feature_tuning.csv`, `part3_feature_importance.csv`): 31 pair features (heuristics; Part 1 node stats of u and v; Leiden communities of the split's own graph with same-community and smoothed community-pair negativity), all from the split's graph. Fit on train, choose hyperparameters by val AP, refit on train + val, test once.
  - Random negatives: logistic regression AUC 0.982, AP 0.982; gradient boosting 0.982, 0.983 (best heuristic: Adamic-Adar 0.959, 0.960).
  - Hard negatives: logistic regression AUC 0.753, AP 0.741; gradient boosting 0.754, 0.741 (best heuristic: source negativity 0.692, 0.683). That is +0.06 AUC over the best single heuristic, and the two models are indistinguishable.
  - Hits@50 is 0.74–0.76 (random) and 0.06–0.07 (hard): in the hard setting the top-scored negatives are habitual attackers linking positively, so few positives rank above them.
  - What drives the hard setting: permuting u's negative-link ratio costs gradient boosting 0.15 test AP, and the next features cost ≤ 0.02 (source negativity, attacker × target, v's incoming negative ratio, u's community negativity). This matches Part 2: negativity is mainly a property of the source. In the random setting the top features are Adamic-Adar and the prior positive link.

**Caveats.**
- Signs come from the dataset's sentiment classifier, so "attack" means a link the classifier calls negative.
- Random negatives are an easy, structurally different population; the hard setting is the meaningful test of predicting conflict rather than contact.
- Hits@50 with 1:1 negatives depends on how many negatives there are (2,471 val vs. 5,537 test), so it is not comparable across splits, and in the hard setting it rests on the 50 highest-scoring negatives.
- The test window is 7 months vs. 3 for train and val, so test pairs have more time to be labeled.
- Logistic regression picked the weakest regularization in the random setting (C = 100), but val AP changes by < 0.002 for C ≥ 0.1.
- Single seed and no confidence intervals yet; the main table (#25) should add bootstrap intervals for the test differences.

## Methods blurb (for the paper)

We frame RQ4 as temporal link prediction: given all core links before a cutoff, rank directed pairs (u, v) by how likely u is to send its first negative link to v in the following window. Training, validation and test windows are April–June 2016, July–September 2016 and October 2016–April 2017; each window's input graph contains only earlier links. Positives are pairs with a negative link in the window and none before; we pair them 1:1 with either random pairs that do not link in the window or hard pairs that link only positively in the window. We report ROC-AUC, average precision and Hits@50. Heuristic baselines are common neighbors, Jaccard, Adamic-Adar and preferential attachment on the undirected graph of all earlier links, plus directed conflict-history scores (retaliation, the source's past negative links, and attacker × target activity). The feature models are logistic regression and gradient boosting on these scores, per-node activity, negativity and centrality statistics, and community features from Leiden run on each input graph's positive links. We tune on validation AP and evaluate once on test.
