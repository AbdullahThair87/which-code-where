#!/usr/bin/env bash
# Second-network study (MobileNetV2 / CIFAR-100) on RunPod, driven by pod_run.sh:
#
#   PRE_SHELL="bash scripts/second_network.sh train"   one pod trains the network
#                                                      and publishes the checkpoint
#   PRE_SHELL="bash scripts/second_network.sh wait"    the other pods wait for it
#   SHELL_CMDS="bash scripts/second_network.sh final"  the last pod waits for the
#       run pods ($WAIT_FOR), merges, builds the held-out report, the matched
#       comparison of every run, and archives models + agents + results to the
#       Zenodo draft ($ZENODO_BUCKET, $ZENODO_TOKEN).
set -uo pipefail
cd /workspace/eccmarl
MODEL=mobilenetv2
DATASET=cifar100
ARGS="--model $MODEL --dataset $DATASET"
EXP=${MODEL}_${DATASET}_seed42
CK=checkpoints/${MODEL}_${DATASET}_s42
BR=ckpt/${MODEL}_${DATASET}
say() { echo "[$(date -u '+%F %T')] second_network: $*"; }

case "${1:-}" in
train)
  python -u -m eccmarl train-model $ARGS || exit 1
  rm -rf /workspace/ck && mkdir -p /workspace/ck && cp ${CK}* /workspace/ck/ && cd /workspace/ck && \
    git init -q && git add -A && git commit -qm "$MODEL/$DATASET checkpoint (FP32/BN-folded + INT-8 export)" && \
    git push -q -f "$REPO" HEAD:refs/heads/$BR && say "checkpoint published to $BR"
  ;;
wait)
  until git ls-remote --exit-code --heads origin "$BR" >/dev/null 2>&1; do say "waiting for $BR"; sleep 120; done
  git fetch -q origin "$BR" && mkdir -p checkpoints && git archive FETCH_HEAD | tar -x -C checkpoints && ls -la checkpoints
  ;;
final)
  git pull -q origin main && pip install -q -e . >/dev/null 2>&1   # pick up any fix pushed while the runs were going
  # wait for every study pod: the ones named in $WAIT_FOR plus any results/mnv2* branch
  # created later (pods added while the study was running)
  others="${WAIT_FOR:-}"
  for br in $(git ls-remote --heads origin 'results/mnv2*' | awk '{print $2}' | sed 's#refs/heads/results/##'); do
    case " $others " in *" $br "*) ;; *) [ "$br" != "${POD_NAME:-}" ] && others="$others $br" ;; esac
  done
  say "waiting for: $others"
  for other in $others; do
    until git ls-remote --exit-code --heads origin "results/$other" >/dev/null 2>&1 && \
          git fetch -q origin "results/$other" && git show FETCH_HEAD:DONE >/dev/null 2>&1; do
      say "waiting for results/$other"; sleep 600
    done
    git archive FETCH_HEAD runs | tar -x -k 2>/dev/null
    say "merged results/$other"
  done
  python -u -m eccmarl report $ARGS
  python -u -m eccmarl figures $ARGS || say "figures failed (non-fatal)"
  python -u -m eccmarl match-all $ARGS
  python -u -m eccmarl interaction $ARGS --summary-only || true

  Z=/workspace/zen_$MODEL; rm -rf $Z; mkdir -p $Z
  cp ${CK}.pth $Z/${EXP}_model_fp32.pth
  cp ${CK}.pth.json $Z/${EXP}_model_training.json
  cp ${CK}_int8.pt $Z/${EXP}_model_int8.pt
  tar -czf $Z/${EXP}_runs.tar.gz runs/$EXP
  (cd runs/$EXP && find . -name agent_weights.pt | tar -czf $Z/${EXP}_agent_weights.tar.gz -T -)
  git archive --format=tar.gz -o $Z/eccmarl_code_$(git rev-parse --short HEAD).tar.gz HEAD
  python - "$Z" "$EXP" <<'EOF'
import csv, json, sys
z, exp = sys.argv[1], sys.argv[2]
H = json.load(open(f"runs/{exp}/report/heldout_all.json"))
with open(f"{z}/{exp}_policies.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["group", "alpha", "seed", "action_bits", "heldout_accuracy", "R_over_Rmax", "redundancy"])
    for r in H["runs"]:
        h = r["heldout"]
        w.writerow([r["group"], r["alpha"], r["seed"], h["action_bits"], h["accuracy"], h["r_over_rmax"],
                    h["redundancy"]])
meta = json.load(open(f"{z}/{exp}_model_training.json"))
lines = [f"# {exp}: model card", "",
         "CIFAR-style MobileNetV2 (width 1.0, stride-1 stem, stage-2 stride 1), 100 classes,",
         "trained on the first 45,000 CIFAR-100 training images (the last 5,000 are the",
         "search/selection pool; the 10,000-image test split is held out).",
         "Weights: per-tensor symmetric INT-8 after BatchNorm folding (w = scale * qweight).", "",
         "Files: *_model_fp32.pth (torch state dict; 'format' says whether BN is folded),",
         "*_model_int8.pt (qweight/scale/bias per layer, in memory order),",
         "*_agent_weights.tar.gz (trained QMIX / VDN / sequential-DQN networks, one per run),",
         "*_runs.tar.gz (every run, held-out report, matched comparison, interaction checks),",
         "*_policies.csv (the reported protection policy of every run).", "",
         "Training record:", "```", json.dumps(meta, indent=1), "```"]
open(f"{z}/{exp}_MODEL_CARD.md", "w").write("\n".join(lines) + "\n")
EOF
  (cd $Z && sha256sum * > ${EXP}_SHA256SUMS)
  ls -la $Z
  if [ -n "${ZENODO_TOKEN:-}" ] && [ -n "${ZENODO_BUCKET:-}" ]; then
    pip install -q requests && python -u scripts/zenodo_deposit.py add $Z/* && say "ZENODO_ADDED"
  else
    say "no Zenodo credentials; archive left in $Z"
  fi
  ;;
*) echo "usage: $0 train|wait|final"; exit 2 ;;
esac
