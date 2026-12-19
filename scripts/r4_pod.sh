#!/usr/bin/env bash
# Driver for the MAKE referee-report runs of "Which Code Where?" (eccmarl/revision4.py).
# Started by the pod's args after cloning the repo (branch rev4) into /workspace/repo.
# Environment:
#   GH_TOKEN, GH_REPO   push access (RunPod secret); results -> branch r/rev4-$POD_TAG
#   ROLE                r18 | mnv2-count | mnv2-hsiao | mnv2-misc | mnv2-s7 | r50
#   MAX_HOURS           hard stop; the pod is TERMINATED at the end (no disk left)
set -uo pipefail
WORK=/workspace
REPO=$WORK/repo
cd $REPO
exec > >(tee -a $WORK/pod.log) 2>&1
say() { echo "[$(date -u '+%F %T')] $*"; }
URL="https://x-access-token:${GH_TOKEN}@github.com/$GH_REPO.git"
RB="r/rev4-$POD_TAG"

push_results() {
  rm -rf $WORK/pub && mkdir -p $WORK/pub
  [ -d $REPO/runs/rev4 ] && cp -r $REPO/runs/rev4 $WORK/pub/
  cp $WORK/pod.log $WORK/pub/ 2>/dev/null
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > $WORK/pub/gpu.txt 2>/dev/null
  echo "$1 $(date -u +%FT%TZ)" > $WORK/pub/STATUS
  (cd $WORK/pub && rm -rf .git && git init -q && git checkout -q -b r && git add -A &&
   git -c user.name="rev4-pod" -c user.email="rev4-pod@users.noreply.github.com" commit -qm "rev4 $POD_TAG: $1" &&
   git push -qf "$URL" r:refs/heads/$RB) && say "pushed ($1)" || say "push failed ($1)"
}
kill_pod() {
  say "terminating pod"
  runpodctl remove pod "$RUNPOD_POD_ID" 2>/dev/null || runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null
}

( sleep "$(python3 -c "print(int(float('${MAX_HOURS:-6}')*3600))")"; say "MAX_HOURS reached"
  push_results "max-hours"; kill_pod ) &
( while true; do sleep 900; push_results "running"; done ) &

if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.ones(4).cuda().sum().item()==4 else 1)"; then
  say "CUDA not usable"; push_results "no-cuda"; kill_pod; sleep infinity
fi
python -c "import torch;print('GPU:', torch.cuda.get_device_name(0))"
pip install -q -e . huggingface_hub pyarrow 2>&1 | tail -1

# resume from an earlier copy of this pod's branch
if git ls-remote --exit-code --heads "$URL" "$RB" >/dev/null 2>&1; then
  git fetch -q --depth 1 "$URL" "$RB" && mkdir -p runs && git archive FETCH_HEAD rev4 | tar -x -C runs 2>/dev/null \
    && say "resumed from $RB"
fi

mkdir -p checkpoints
getmnv2() {
  git fetch -q --depth 1 "$URL" models/mnv2 && for f in mobilenetv2_cifar100_s42.pth mobilenetv2_cifar100_s42.pth.json mobilenetv2_cifar100_s42_int8.pt; do
    git show "FETCH_HEAD:$f" > "checkpoints/$f"; done
}
prep() { [ -f "data/splits_$1_test_half.pt" ] || python scripts/rev3_data.py "$1" data || say "HF data failed; torchvision will download"; }

R() {   # one revision4 job; on a P0 mismatch (exit 3) rebuild the split cache from torchvision
  python -m eccmarl.revision4 "$@"; local rc=$?
  if [ $rc -eq 3 ]; then
    say "P0 mismatch with the HF data: falling back to torchvision"
    rm -f data/splits_*_test_half.pt; python -m eccmarl.revision4 "$@"; rc=$?
  fi
  push_results "after $1 rc=$rc"
}
MAINF="iid:3e-3 burst0.30:3e-3 burst0.60:3e-3"
ALLF="iid:3e-3 burst0.15:3e-3 burst0.30:3e-3 burst0.45:3e-3 burst0.60:3e-3 burst0.30:1e-3"
KEEP="iid_keep:3e-3 burst0.30_keep:3e-3 burst0.60_keep:3e-3"
HKEEP="iid_hsiao_keep:3e-3 burst0.30_hsiao_keep:3e-3 burst0.60_hsiao_keep:3e-3"
CI="--model resnet18 --dataset cifar10 --runs refruns/a2runs --out runs/rev4"
CM="--model mobilenetv2 --dataset cifar100 --runs refruns/a2runs --out runs/rev4"

case "$ROLE" in
  r18)
    prep cifar10
    R policies $CI --faults $MAINF --seeds 0 1 2 3 4
    R uniform100 $CI --faults $ALLF
    R guard $CI --faults $MAINF
    R ratio $CI
    R addheld $CI
    R study $CI --faults $KEEP $HKEEP --seeds 0 1 2 ;;
  mnv2-count)
    prep cifar100; getmnv2
    R study $CM --faults $KEEP --seeds 0 1 2 ;;
  mnv2-hsiao)
    prep cifar100; getmnv2
    R study $CM --faults $HKEEP --seeds 0 1 2 ;;
  mnv2-misc)
    prep cifar100; getmnv2
    R study $CM --faults burst0.30:1e-4 burst0.30:3e-4 --seeds 0 1 2 --menus codes
    R policies $CM --faults $MAINF --seeds 0 1 2 3 4
    R uniform100 $CM --faults $ALLF
    R guard $CM --faults $MAINF
    R ratio $CM
    R addheld $CM
    R sweep $CM --faults burst0.60:3e-3 --seeds 0 1 2 ;;
  mnv2-s7)
    prep cifar100
    mkdir -p ckpt_s7
    python -c "
from eccmarl.config import ExperimentConfig
from eccmarl.modelzoo import load_fp32
import torch
cfg = ExperimentConfig(model='mobilenetv2', dataset='cifar100', checkpoint_dir='ckpt_s7', experiment_seed=7)
load_fp32(cfg, torch.device('cuda'))
"
    say "training rc=$?"; cat ckpt_s7/*.json
    mkdir -p runs/rev4/ckpt_s7 && cp ckpt_s7/*.json runs/rev4/ckpt_s7/
    rm -rf $WORK/ck && mkdir -p $WORK/ck && cp ckpt_s7/* $WORK/ck/ &&
      (cd $WORK/ck && git init -q && git checkout -q -b m && git add -A &&
       git -c user.name="rev4-pod" -c user.email="rev4-pod@users.noreply.github.com" commit -qm "MobileNetV2 CIFAR-100, experiment seed 7" &&
       git push -qf "$URL" m:refs/heads/models/mnv2-s7) && say "checkpoint pushed to models/mnv2-s7"
    S7="--exp-seed 7 --ckpt ckpt_s7 --no-p0-check"
    R uniform100 $CM $S7 --faults iid:3e-3 burst0.30:3e-3 burst0.60:3e-3 burst0.30:1e-3 --n 20
    R study $CM $S7 --faults burst0.60:3e-3 burst0.30:3e-3 --seeds 0 1 2 ;;
  r50)
    RN="--model resnet50 --dataset imagenetv2 --runs refruns/r50runs --out runs/rev4"
    R policies $RN --faults iid:1e-3 iid:3e-3 beam28:1e-3 beam28:3e-3 --seeds 0 1 2 --fracs 0.25 0.5 1.0
    R uniform100 $RN --faults iid:1e-3 iid:3e-3 beam28:1e-3 beam28:3e-3 ;;
esac
push_results "done"
kill_pod
sleep infinity
