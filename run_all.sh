#!/usr/bin/env bash
# Reproduce every result, figure and table end to end (issue #31).
#
#   bash run_all.sh            # download (if data/raw is empty), preprocess, then every analysis step
#   bash run_all.sh --from 11  # resume at step 11 (steps are numbered as in README.md)
#   PYTHON=python3 bash run_all.sh
#
# Total time on a laptop CPU: about 2.5 hours on a fresh clone. node2vec embeddings and node stats are
# cached in data/processed/part3_cache/ (keyed by a hash of the input graph), so a second run takes
# about 1.5 hours. Every step is deterministic (seed 42), so a rerun reproduces the committed results.
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/Scripts/python.exe ]]; then PYTHON="$ROOT/.venv/Scripts/python.exe"   # Windows venv
  elif [[ -x .venv/bin/python ]]; then PYTHON="$ROOT/.venv/bin/python"
  else PYTHON=python3; fi
fi
FROM=1
if [[ "${1:-}" == "--from" ]]; then FROM="${2:?--from needs a step number}"; fi

STEPS=(
  "preprocess.py"            #  1 data contract (data/processed/)
  "prelim_analysis.py"       #  2 project-update figures and tables (prelim_*)
  "baselines.py"             #  3 project-update link-prediction baselines (prelim_baselines.csv)
  "part1_descriptive.py"     #  4 Part 1 descriptive stats
  "part1_roles.py"           #  5 Part 1 roles, RQ2
  "part1_reciprocity.py"     #  6 Part 1 reciprocity
  "part1_triads.py"          #  7 Part 1 signed triads
  "part2_communities.py"     #  8 Part 2 communities
  "part2_labels.py"          #  9 Part 2 community labels (after 8)
  "part2_polarization.py"    # 10 Part 2 polarization + hostility, RQ1 (after 8, 9)
  "part2_negative_edges.py"  # 11 Part 2 negative edges vs. communities (after 8)
  "part2_temporal.py"        # 12 Part 2 temporal + burstiness, RQ3 (after 8-10)
  "part3_task.py"            # 13 Part 3 task setup
  "part3_heuristics.py"      # 14 Part 3 heuristics
  "part3_features.py"        # 15 Part 3 feature models
  "part3_node2vec.py"        # 16 Part 3 node2vec
  "part3_gnn.py"             # 17 Part 3 GNNs
  "part3_ablations.py"       # 18 Part 3 ablations (after 16)
  "part3_main.py"            # 19 Part 3 main table + curves (after 14-17)
  "pipeline_diagram.py"      # 20 pipeline overview figure
)

if [[ "$FROM" -le 1 ]] && ! ls data/raw/*.tsv >/dev/null 2>&1; then
  echo "== downloading SNAP data into data/raw/"
  "$PYTHON" src/download.py
fi

cd src
for i in "${!STEPS[@]}"; do
  n=$((i + 1))
  [[ "$n" -lt "$FROM" ]] && continue
  start=$(date +%s)
  echo "== [$n/${#STEPS[@]}] ${STEPS[$i]}"
  "$PYTHON" "${STEPS[$i]}"
  echo "   done in $(( $(date +%s) - start )) s"
done
cd "$ROOT"

echo "== tests"
"$PYTHON" -m pytest tests -q -p no:cacheprovider
echo "== all steps finished; 'git status results figures' shows any output that changed"
