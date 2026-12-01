# Subreddit Conflict Networks

CS 4352 (Social Network Analysis) project: community structure, conflict, and prediction of negative interactions in the SNAP Reddit Hyperlink Network. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan and [figures/pipeline_overview.pdf](figures/pipeline_overview.pdf) for a one-page overview.

Research questions: **RQ1** are negative links concentrated between communities (polarization)? **RQ2** who attacks whom (roles)? **RQ3** how does hostility between communities change over time? **RQ4** can we predict a subreddit's first negative link to another?

## Setup
Python 3.12. A CPU is enough (no GPU needed for the GNNs).
```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt      # pinned versions; exact reruns depend on them
```
Without `uv`: `python3.12 -m venv .venv`, then `.venv/Scripts/pip install -r requirements.txt` (Windows) or `.venv/bin/pip install -r requirements.txt`.
`requirements.txt` covers every step: pandas/numpy/scipy, networkx, python-igraph + leidenalg (communities), scikit-learn (feature models), gensim (node2vec skip-gram), torch + torch_geometric (GraphSAGE / GCN), matplotlib, pytest.

## Data
The two SNAP TSVs (~650 MB) from https://snap.stanford.edu/data/soc-RedditHyperlinks.html go into `data/raw/` (git-ignored):
```bash
python src/download.py      # skips files that already exist
```

## Reproduce everything
```bash
bash run_all.sh             # download if needed, then steps 1-20 below, then the tests (~2.5 h on a laptop)
bash run_all.sh --from 13   # resume at a step
```
Every step is seeded (42) and deterministic, so a rerun reproduces the committed `results/` and `figures/`. Slow Part 3 steps cache node2vec embeddings and node statistics in `data/processed/part3_cache/` (git-ignored, keyed by a hash of the input graph).

## Steps (run from `src/`, in this order)
| Step | Command | Output |
|---|---|---|
| 1. Data contract | `python preprocess.py` | `data/processed/`: edges, nodes, core_nodes (≥ 20 links), quarterly snapshots |
| 2. Project-update analysis | `python prelim_analysis.py` | `results/prelim_*.csv`, `figures/prelim_*` (11/24 update; superseded by Parts 1–3) |
| 3. Project-update baselines | `python baselines.py` | `results/prelim_baselines.csv` (superseded by Part 3) |
| 4. Part 1 descriptive stats (#8) | `python part1_descriptive.py` | `results/part1_descriptive.csv` |
| 5. Part 1 roles, RQ2 (#9) | `python part1_roles.py` | `results/part1_node_roles.csv`, `results/part1_roles_tests.csv`, `figures/part1_roles.*` |
| 6. Part 1 reciprocity | `python part1_reciprocity.py` | `results/part1_reciprocity.csv` |
| 7. Part 1 signed triads | `python part1_triads.py` | `results/part1_triads.csv`, `results/part1_triads_hubs.csv`, `figures/part1_triads.*` |
| 8. Part 2 communities (#13) | `python part2_communities.py` | `results/part2_node_community.csv`, `part2_memberships.csv`, `part2_communities.csv`, `part2_community_sizes.csv`, `part2_method_ari.csv`, `part2_leiden_seeds.csv`, `figures/part2_community_sizes.*` |
| 9. Part 2 community labels (#14), after 8 | `python part2_labels.py` | `results/part2_community_labels.json` |
| 10. Part 2 polarization, RQ1 (#15), after 8, 9 | `python part2_polarization.py` (~5 min) | `results/part2_polarization.csv`, `part2_polarization_seeds.csv`, `part2_hostility_matrix.csv`, `part2_hostility_long.csv`, `figures/part2_hostility.*` |
| 11. Part 2 negative edges vs. communities (#16), after 8 | `python part2_negative_edges.py` (~2 min) | `results/part2_partition_ari.csv`, `part2_partition_variants.csv`, `part2_partition_memberships.csv` |
| 12. Part 2 temporal + burstiness, RQ3 (#17), after 8–10 | `python part2_temporal.py` (~1 min) | `results/part2_temporal_quarters.csv`, `part2_temporal_polarization.csv`, `part2_community_tracking.csv`, `part2_hostility_time.csv`, `part2_burstiness.csv`, `part2_burst_top_weeks.csv`, `part2_cell_source_check.csv`, `figures/part2_hostility_time.*`, `figures/part2_burstiness.*` |
| 13. Part 3 task setup, RQ4 (#19) | `python part3_task.py` (~20 s) | `results/part3_task_stats.csv` |
| 14. Part 3 heuristics (#20) | `python part3_heuristics.py` (~30 s) | `results/part3_heuristics.csv`, `part3_heuristic_diagnostics.csv` |
| 15. Part 3 feature models (#21) | `python part3_features.py` (~4 min) | `results/part3_feature_models.csv`, `part3_feature_tuning.csv`, `part3_feature_importance.csv` |
| 16. Part 3 node2vec (#22) | `python part3_node2vec.py` (~20 min first run) | `results/part3_node2vec.csv`, `part3_node2vec_tuning.csv`, `part3_node2vec_alignment.csv` |
| 17. Part 3 GNNs (#23) | `python part3_gnn.py` (~25 min) | `results/part3_gnn.csv`, `part3_gnn_tuning.csv` |
| 18. Part 3 ablations (#24), after 16 | `python part3_ablations.py` (~45 min) | `results/part3_ablations.csv` |
| 19. Part 3 main table + curves (#25), after 14–17 | `python part3_main.py` (~10 min) | `results/part3_main_table.csv`, `figures/part3_curves.*` |
| 20. Pipeline figure (#29) | `python pipeline_diagram.py` | `figures/pipeline_overview.*` |

Part 3 steps 13–19 read the processed data only; they import code (not outputs) from `part1_roles.py` and `part2_communities.py`, and build every graph, community and node statistic from links before each prediction window.

## Predict new negative links
`src/predict.py` refits the val-best Part 3 model (logistic regression on pair features) and scores pairs on the graph of all links before `--cutoff` (default: the end of the data):
```bash
python predict.py --source subredditdrama --top 20                  # most likely new targets of a subreddit
python predict.py --pairs my_pairs.csv --negatives hard              # CSV with src,dst columns
```
Output: a ranking with the strongest feature contributions, saved to `results/part3_predictions.csv` (or `--out`).

## Code layout
- `src/load.py`: shared loaders (`load_edges`, `load_graph`, `load_snapshot`, `list_snapshots`, `load_core_nodes`, `aggregate`, `to_undirected_signed`).
- `src/part3_task.py`: the shared Part 3 setup (`build_splits`, history-only candidates via `history_core`, random and hard negatives, `evaluate` = ROC-AUC, AP, Hits@50).
- `src/plot_style.py`: the shared figure style (fonts, colorblind-checked palette, reproducible PDFs); every figure script saves through it.
- Every `src/` module starts with a docstring stating what it computes, its outputs and how to run it.
- `tests/`: unit tests, mostly on small hand-built inputs (`python -m pytest tests` from the repo root). `test_load.py` skips without `data/processed/`; `test_committed_main_table_matches_per_method_results` reads the committed `results/` CSVs.
- `notebooks/`, `paper/`, `slides/`: exploration, the AAAI paper source, and the presentation (see the README in each).

## Reports and figures
- `results/part1_SUMMARY.md`, `results/part2_SUMMARY.md`, `results/part3_SUMMARY.md`: per-part results, caveats and methods blurbs for the paper.
- `figures/CAPTIONS.md`: a draft caption for every paper figure.
- `report/project_update.pdf`: merged Proposal + Project Update (11/24).
