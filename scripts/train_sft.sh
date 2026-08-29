#!/usr/bin/env bash
#
# One-command launcher for Milestone 1 GUI-grounding SFT.
#
#   ./scripts/train_sft.sh                 # smoke run (8 steps, CPU-friendly)
#   ./scripts/train_sft.sh smoke           # same, explicitly
#   ./scripts/train_sft.sh full            # the real run (expects a GPU)
#   ./scripts/train_sft.sh smoke --set max_steps=3 --set max_samples=8
#
# Anything after the profile name is forwarded to `train_sft.py`, so config
# values can be overridden without editing the YAML.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROFILE="${1:-smoke}"
if [[ "$#" -gt 0 ]]; then shift; fi

case "$PROFILE" in
  smoke) CONFIG="configs/sft/qwen2_5_vl_3b_grounding_smoke.yaml" ;;
  full)  CONFIG="configs/sft/qwen2_5_vl_3b_grounding.yaml" ;;
  -h|--help)
    sed -n '2,14p' "${BASH_SOURCE[0]}"
    exit 0
    ;;
  *) echo "unknown profile '$PROFILE' (expected 'smoke' or 'full')" >&2; exit 2 ;;
esac

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG" >&2
  exit 2
fi

# Make `gui_post_training` importable without installing the package.
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# -u: unbuffered, so logs stream into nohup/CI output.
echo "==> training with ${CONFIG}"
exec python3 -u -m gui_post_training.train_sft --config "$CONFIG" "$@"
