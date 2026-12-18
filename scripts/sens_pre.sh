#!/usr/bin/env bash
# Pre-step for the decoder-sensitivity pods: CUDA sanity check (a pod with a
# broken GPU removes itself) and, for MobileNetV2, the paper's checkpoint.
#   bash scripts/sens_pre.sh [mnv2]
set -uo pipefail
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.ones(4).cuda().sum().item()==4 else 1)"; then
  echo "CUDA not usable on this pod"
  [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
  exit 1
fi
if [ "${1:-}" = mnv2 ]; then
  git fetch -q origin models/mnv2 || exit 1
  mkdir -p checkpoints
  for f in mobilenetv2_cifar100_s42.pth mobilenetv2_cifar100_s42.pth.json mobilenetv2_cifar100_s42_int8.pt; do
    git show "FETCH_HEAD:$f" > "checkpoints/$f" || exit 1
  done
  ls -la checkpoints
fi
