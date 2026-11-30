# Subreddit Conflict Networks

CS 4352 (Social Network Analysis) project: community structure, conflict, and prediction of negative interactions in the SNAP Reddit Hyperlink Network. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Setup
```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
```

## Data
Download the two SNAP TSVs (~650 MB total) from https://snap.stanford.edu/data/soc-RedditHyperlinks.html into `data/raw/`:
```bash
python src/download.py
```

## Run (from `src/`)
| Step | Command | Output |
|---|---|---|
| 1. Build data contract | `python preprocess.py` | `data/processed/` (edges, nodes, core_nodes, quarterly snapshots) |
| 2. Descriptive + communities | `python prelim_analysis.py` | `results/prelim_*.csv`, `figures/prelim_*` |
| 3. Link-prediction baselines | `python baselines.py` | `results/prelim_baselines.csv` |
| 4. Part 1 descriptive stats (#8) | `python part1_descriptive.py` | `results/part1_descriptive.csv` |
| 5. Part 1 roles, RQ2 (#9) | `python part1_roles.py` | `results/part1_node_roles.csv`, `results/part1_roles_tests.csv`, `figures/part1_roles.*` |
| 6. Part 2 communities (#13) | `python part2_communities.py` | `results/part2_node_community.csv` (Leiden, for Part 3), `results/part2_memberships.csv`, `results/part2_communities.csv`, `results/part2_community_sizes.csv`, `results/part2_method_ari.csv`, `results/part2_leiden_seeds.csv`, `figures/part2_community_sizes.*` |
| 7. Part 2 community labels (#14), after 6 | `python part2_labels.py` | `results/part2_community_labels.json` |
| 8. Part 2 polarization, RQ1 (#15), after 6 and 7 | `python part2_polarization.py` (~5 min) | `results/part2_polarization.csv`, `results/part2_polarization_seeds.csv`, `results/part2_hostility_matrix.csv`, `results/part2_hostility_long.csv`, `figures/part2_hostility.*` |
| 9. Part 2 negative edges vs. communities (#16), after 6 | `python part2_negative_edges.py` (~2 min) | `results/part2_partition_ari.csv`, `results/part2_partition_variants.csv`, `results/part2_partition_memberships.csv` |
| 10. Part 2 temporal + burstiness, RQ3 (#17), after 6, 7 and 8 | `python part2_temporal.py` (~1 min) | `results/part2_temporal_quarters.csv`, `results/part2_temporal_polarization.csv`, `results/part2_community_tracking.csv`, `results/part2_hostility_time.csv`, `results/part2_burstiness.csv`, `results/part2_burst_top_weeks.csv`, `figures/part2_hostility_time.*`, `figures/part2_burstiness.*` |
| 11. Part 3 task setup, RQ4 (#19) | `python part3_task.py` (~20 s) | `results/part3_task_stats.csv`; `part3_task.py` holds the shared splits, pair sampling and metrics for every Part 3 method |
| 12. Part 3 heuristic baselines (#20) | `python part3_heuristics.py` (~30 s) | `results/part3_heuristics.csv` |
| 13. Part 3 feature models (#21; imports code from `part1_roles.py` and `part2_communities.py`, needs none of their outputs) | `python part3_features.py` (~4 min) | `results/part3_feature_models.csv`, `results/part3_feature_tuning.csv`, `results/part3_feature_importance.csv` |
| 14. Part 3 node2vec (#22) | `python part3_node2vec.py` (~20 min first run; embeddings cached in `data/processed/part3_cache/`) | `results/part3_node2vec.csv`, `results/part3_node2vec_tuning.csv`, `results/part3_node2vec_alignment.csv` |
| 15. Part 3 GNN, GraphSAGE + GCN (#23) | `python part3_gnn.py` (~25 min on CPU) | `results/part3_gnn.csv`, `results/part3_gnn_tuning.csv` |
| 16. Part 3 ablations (#24), after 14 (reuses its cache) | `python part3_ablations.py` (~45 min) | `results/part3_ablations.csv` |

`src/load.py` has the shared loaders: `load_edges`, `load_graph` (date range or `window="2016Q3"`), `load_snapshot`, `list_snapshots`, `load_core_nodes`, `aggregate`, and `to_undirected_signed` (one sign per pair, for triads and community detection). Part 3 methods share `src/part3_task.py`: `build_splits` (history-only candidates via `history_core`, positives, random and hard negatives) and `evaluate` (ROC-AUC, AP, Hits@50).

Check the data contract with `python -m pytest tests` from the repo root.

## Reports
- `results/part1_SUMMARY.md`, `results/part2_SUMMARY.md`, `results/part3_SUMMARY.md` (draft, #19–#24): per-part results, caveats, methods blurbs
- `report/project_update.pdf`: merged Proposal + Project Update (11/24)
