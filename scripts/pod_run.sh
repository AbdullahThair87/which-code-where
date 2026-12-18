#!/usr/bin/env bash
# Unattended driver for one RunPod pod. Everything is configured by env vars:
#
#   DEPLOY_KEY_B64   base64 of an SSH private key registered as a read/write
#                    deploy key on the repository (clone + push results)
#   REPO             git@github.com:owner/repo.git
#   POD_NAME         label; results go to branch results/$POD_NAME
#   JOBS             ';'-separated jobs, each "methods|seeds[|budget]",
#                    e.g. "qmix|0,1,2;sequential_dense|0,1"
#   PRE_SHELL        one bash command line run BEFORE the jobs (train / fetch a checkpoint)
#   SHELL_CMDS       one bash command line run after CMDS (e.g. the Zenodo deposit)
#   CMDS             ';'-separated arbitrary eccmarl commands run after JOBS,
#                    e.g. "interaction --fault-models iid --bers 0.01"
#                    (each is run as: python -m eccmarl <cmd>)
#   ALPHAS           default 0.1,0.2,0.3,0.4
#   EXP_ARGS         extra experiment options for every job, e.g. "--model mobilenetv2 --dataset cifar100"
#   WAIT_FOR         (report pod only) space-separated pod names whose
#                    results/<name> branch must contain DONE before the report
#   REPORT=1         merge every results/* branch, then build report + figures
#   SELF_TERMINATE=1 terminate this pod when finished (needs RUNPOD_API_KEY)
#
# Results are pushed every SYNC_MIN minutes (default 20) and at the end, so a
# pod that dies loses at most the run in progress; a replacement pod with the
# same POD_NAME resumes from the branch (finished runs are skipped).
set -uo pipefail
ALPHAS=${ALPHAS:-0.1,0.2,0.3,0.4}
SYNC_MIN=${SYNC_MIN:-20}
WORK=/workspace
mkdir -p $WORK && cd $WORK
exec > >(tee -a $WORK/pod_${POD_NAME}.log) 2>&1
say() { echo "[$(date -u '+%F %T')] $*"; }

# ---- git over SSH with the deploy key --------------------------------------
mkdir -p ~/.ssh && echo "$DEPLOY_KEY_B64" | base64 -d > ~/.ssh/id_deploy && chmod 600 ~/.ssh/id_deploy
ssh-keyscan -t ed25519,rsa github.com >> ~/.ssh/known_hosts 2>/dev/null
export GIT_SSH_COMMAND="ssh -i ~/.ssh/id_deploy -o IdentitiesOnly=yes"
git config --global user.name "eccmarl-pod-$POD_NAME"
git config --global user.email "pod-$POD_NAME@users.noreply.github.com"

if [ ! -d $WORK/eccmarl/.git ]; then
  git clone "$REPO" $WORK/eccmarl || { say "clone failed"; sleep 600; exit 1; }
fi
cd $WORK/eccmarl && git pull -q || true
pip install -q -e . 2>&1 | tail -1

# ---- results branch (a separate worktree so code checkout stays clean) -----
RB="results/$POD_NAME"
RDIR=$WORK/results_wt
if [ ! -d $RDIR ]; then
  if git ls-remote --exit-code --heads origin "$RB" >/dev/null 2>&1; then
    git fetch -q origin "$RB:$RB" && git worktree add -q $RDIR "$RB"
  else
    git worktree add -q --orphan -b "$RB" $RDIR 2>/dev/null || {
      git worktree add -q --detach $RDIR && (cd $RDIR && git checkout -q --orphan "$RB" && git rm -rqf . 2>/dev/null); }
  fi
fi
# restore finished runs from the branch (resume after a pod replacement)
[ -d $RDIR/runs ] && mkdir -p runs && cp -rn $RDIR/runs/. runs/ 2>/dev/null

sync_results() {
  mkdir -p $RDIR/runs
  rsync -a --include 'agent_weights.pt' --exclude '*.pt' --exclude 'splits_*' runs/ $RDIR/runs/ 2>/dev/null || cp -r runs/. $RDIR/runs/
  cp $WORK/pod_${POD_NAME}.log $RDIR/ 2>/dev/null
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > $RDIR/gpu.txt 2>/dev/null
  (cd $RDIR && git add -A && git commit -qm "results $POD_NAME $(date -u +%FT%TZ) $1" && \
   git push -q origin "$RB") >/dev/null 2>&1 && say "synced results ($1)" || say "sync: nothing new or push failed"
}
( while true; do sleep $((SYNC_MIN*60)); sync_results periodic; done ) &
SYNC_PID=$!

python -c "import torch;print('GPU:', torch.cuda.get_device_name(0))"
python -m pytest -q tests 2>&1 | tail -2

# ---- optional pre-step (e.g. train the network, or wait for its checkpoint) ---
if [ -n "${PRE_SHELL:-}" ]; then
  say "pre: $PRE_SHELL"
  bash -c "$PRE_SHELL" || { say "pre-step failed"; sync_results "pre failed"; sleep infinity; }
  sync_results "after pre"
fi

# ---- jobs --------------------------------------------------------------------
IFS=';' read -ra JOBLIST <<< "${JOBS:-}"
for job in "${JOBLIST[@]}"; do
  IFS='|' read -r M S B <<< "$job"
  [ -z "$M" ] && continue
  say "job: methods=$M seeds=$S budget=${B:-none}"
  if [ -n "${B:-}" ]; then
    python -u -m eccmarl budget ${EXP_ARGS:-} --methods "$M" --seeds "$S" --alphas "$ALPHAS" --budget "$B"
  else
    python -u -m eccmarl run ${EXP_ARGS:-} --methods "$M" --seeds "$S" --alphas "$ALPHAS"
  fi
  sync_results "after $M"
done

IFS=';' read -ra CMDLIST <<< "${CMDS:-}"
for c in "${CMDLIST[@]}"; do
  [ -z "${c// }" ] && continue
  say "cmd: python -m eccmarl $c"
  eval "python -u -m eccmarl $c ${EXP_ARGS:-}"
  sync_results "after cmd"
done

if [ -n "${SHELL_CMDS:-}" ]; then
  say "shell: $SHELL_CMDS"
  bash -c "$SHELL_CMDS"
  sync_results "after shell"
fi

# ---- report pod: wait for the others, merge, report --------------------------
if [ "${REPORT:-0}" = "1" ]; then
  for other in ${WAIT_FOR:-}; do
    until git ls-remote --exit-code --heads origin "results/$other" >/dev/null 2>&1 && \
          git fetch -q origin "results/$other" && git show FETCH_HEAD:DONE >/dev/null 2>&1; do
      say "waiting for results/$other ..."; sleep 600
    done
  done
  for br in $(git ls-remote --heads origin 'results/*' | awk '{print $2}' | sed 's#refs/heads/##'); do
    git fetch -q origin "$br" && git archive FETCH_HEAD runs 2>/dev/null | tar -x -k 2>/dev/null
    say "merged $br"
  done
  python -u -m eccmarl report ${EXP_ARGS:-} && python -u -m eccmarl figures ${EXP_ARGS:-}
  sync_results "report"
fi

date -u +%FT%TZ > $RDIR/DONE
sync_results "done"
kill $SYNC_PID 2>/dev/null
say "all jobs finished"

if [ "${SELF_TERMINATE:-0}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  say "terminating pod $RUNPOD_POD_ID"
  if command -v runpodctl >/dev/null; then runpodctl remove pod "$RUNPOD_POD_ID"; fi
  curl -s -X POST https://api.runpod.io/graphql -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
    -H 'Content-Type: application/json' \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}"
fi
sleep infinity
