#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_ablation_matrix.sh [--dry-run] [--help]

Environment variables:
  OUTPUT_ROOT   Root directory for per-seed outputs. Default: runs

The script launches the cleaned five-stage ablation matrix:
  - stage0_baseline_no_anchor.yaml
  - stage1_evidence_semantics.yaml
  - stage2_policy_split_anchor.yaml
  - stage3_anchor.yaml
  - stage4_online_calibration.yaml
EOF
}

DRY_RUN=0
case "${1:-}" in
  --help|-h)
    usage
    exit 0
    ;;
  --dry-run)
    DRY_RUN=1
    ;;
  "")
    ;;
  *)
    echo "Unknown argument: $1" >&2
    usage >&2
    exit 1
    ;;
esac

CONFIGS=(
  configs/stage0_baseline_no_anchor.yaml
  configs/stage1_evidence_semantics.yaml
  configs/stage2_policy_split_anchor.yaml
  configs/stage3_anchor.yaml
  configs/stage4_online_calibration.yaml
)
SEEDS=(0 1 2 3 4)
OUTPUT_ROOT="${OUTPUT_ROOT:-runs}"
for cfg in "${CONFIGS[@]}"; do
  name=$(basename "$cfg" .yaml)
  for seed in "${SEEDS[@]}"; do
    cmd=(python -m ecgcrl.train --config "$cfg" --set train.seed="$seed" --set train.output_dir="${OUTPUT_ROOT}/${name}/seed_${seed}")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "$DRY_RUN" -eq 0 ]]; then
      "${cmd[@]}"
    fi
  done
done
