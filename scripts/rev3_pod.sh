#!/usr/bin/env bash
# Driver for the second-review runs of "Which Code Where?" (eccmarl/revision3.py).
# Started by the pod's dockerArgs after cloning the repo (branch rev3) into
# /workspace/repo. Environment:
#   GH_TOKEN, GH_REPO   push access (RunPod secret); results -> branch r/rev3-$POD_TAG
#   ROLE                light | search
#   SEARCH_MENU         codes:1.0 | codes+il:1.0        (ROLE=search)
#   SEARCH_FAULTS       e.g. "iid:3e-3"                  (ROLE=search)
#   MAX_HOURS           hard stop
set -uo pipefail
WORK=/workspace
REPO=$WORK/repo
cd $REPO
exec > >(tee -a $WORK/pod.log) 2>&1
say() { echo "[$(date -u '+%F %T')] $*"; }
URL="https://x-access-token@github.com/$GH_REPO.git"
RB="r/rev3-$POD_TAG"

push_results() {
  rm -rf $WORK/pub && mkdir -p $WORK/pub
  [ -d $REPO/runs/rev3 ] && cp -r $REPO/runs/rev3 $WORK/pub/
  cp $WORK/pod.log $WORK/pub/ 2>/dev/null
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > $WORK/pub/gpu.txt 2>/dev/null
  echo "$1 $(date -u +%FT%TZ)" > $WORK/pub/STATUS
  (cd $WORK/pub && git init -q && git checkout -q -b r && git add -A &&
   git -c user.name="rev3-pod" -c user.email="rev3-pod@users.noreply.github.com" commit -qm "rev3 $POD_TAG: $1" &&
   git push -qf "$URL" r:refs/heads/$RB) && say "pushed ($1)" || say "push failed ($1)"
}
stop_pod() {
  say "stopping pod"
  runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null || runpodctl remove pod "$RUNPOD_POD_ID" 2>/dev/null
}

# hard stop
( sleep "$(python3 -c "print(int(float('${MAX_HOURS:-5}')*3600))")"; say "MAX_HOURS reached"
  push_results "max-hours"; stop_pod ) &
# periodic sync
( while true; do sleep 1200; push_results "running"; done ) &

if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.ones(4).cuda().sum().item()==4 else 1)"; then
  say "CUDA not usable"; push_results "no-cuda"; stop_pod; sleep infinity
fi
python -c "import torch;print('GPU:', torch.cuda.get_device_name(0))"
pip install -q -e . huggingface_hub pyarrow 2>&1 | tail -1

# resume from an earlier copy of this pod's branch
if git ls-remote --exit-code --heads "$URL" "$RB" >/dev/null 2>&1; then
  git fetch -q --depth 1 "$URL" "$RB" && mkdir -p runs && git archive FETCH_HEAD rev3 | tar -x -C runs 2>/dev/null \
    && say "resumed from $RB"
fi

# main-study results (results.json only) -> data/a2runs
mkdir -p data/a2runs
for b in $(git ls-remote --heads "$URL" 'results/a2*' | awk '{print $2}' | sed 's#refs/heads/##' | grep -v -e pilot -e zen); do
  git fetch -q --depth 1 "$URL" "$b" || continue
  for f in $(git ls-tree -r --name-only FETCH_HEAD | grep 'results.json$'); do
    d="data/a2runs/${b#results/}/$(dirname "$f")"; mkdir -p "$d"; git show "FETCH_HEAD:$f" > "$d/results.json"
  done
done
say "main-study results: $(find data/a2runs -name results.json | wc -l) files"

# checkpoints: article 2 (models/mnv2) and article 1 (ckpt/mobilenetv2_cifar100)
mkdir -p checkpoints ckpt_a1
git fetch -q --depth 1 "$URL" models/mnv2 && for f in mobilenetv2_cifar100_s42.pth mobilenetv2_cifar100_s42.pth.json mobilenetv2_cifar100_s42_int8.pt; do
  git show "FETCH_HEAD:$f" > "checkpoints/$f"; done
git fetch -q --depth 1 "$URL" ckpt/mobilenetv2_cifar100 && for f in mobilenetv2_cifar100_s42.pth mobilenetv2_cifar100_s42.pth.json mobilenetv2_cifar100_s42_int8.pt; do
  git show "FETCH_HEAD:$f" > "ckpt_a1/$f"; done
ls -la checkpoints ckpt_a1

# run one revision3 job; on a P0 mismatch (exit 3) rebuild the split cache from torchvision
rj() {
  local ds=$2
  python -m eccmarl.revision3 "$@" ; local rc=$?
  if [ $rc -eq 3 ]; then
    say "P0 mismatch with the HF data: falling back to torchvision"
    rm -f "data/splits_${DS}_test_half.pt"; python -m eccmarl.revision3 "$@"; rc=$?
  fi
  push_results "after $1 $MODEL rc=$rc"
  return $rc
}
prep() {   # $1 dataset
  DS=$1
  [ -f "data/splits_${DS}_test_half.pt" ] || python scripts/rev3_data.py "$DS" data || say "HF data failed; torchvision will download"
}

if [ "$ROLE" = light ]; then
  MODEL=mobilenetv2; prep cifar100
  rj all_light --model mobilenetv2 --dataset cifar100
  rj crosscheck --model mobilenetv2 --dataset cifar100
  MODEL=resnet18; prep cifar10
  rj all_light --model resnet18 --dataset cifar10
elif [ "$ROLE" = cc2 ]; then
  MODEL=mobilenetv2; prep cifar100
  rj crosscheck --model mobilenetv2 --dataset cifar100 --cc-file crosscheck2.json \
     --cc-faults iid:3e-3 burst0.30:3e-3 burst0.60:3e-3
elif [ "$ROLE" = search ]; then
  MODEL=mobilenetv2; prep cifar100
  rj search --model mobilenetv2 --dataset cifar100 --menus $SEARCH_MENU --faults $SEARCH_FAULTS \
     --seeds ${SEARCH_SEEDS:-0 1 2} --q ${SEARCH_Q:-738}
fi
push_results "done"
stop_pod
sleep infinity
