#!/bin/bash
# STAGE 2 of 2 — train a corpus that stage 1 already built.
#
# Takes JOB_ID from a prepare.sbatch run and resumes it. The job is in
# `training`, so the runner goes straight to the train stage via
# _resume_artifacts — the same path a preempted job takes. Nothing is
# re-streamed, and the seeded split is the one the corpus was built with.
#
#   JOB_ID=<id> ubelix/submit.sh ubelix/train.sbatch [-- sbatch options]
#   e.g. -- --partition=gpu --qos=job_gratis --cpus-per-task=12 --time=15:00:00
#   (submit.sh refuses a stale checkout and an over-cap request first, #147)
#
# Preemptable and resumable: --requeue, a stable job id (it is given, not
# generated), SIGTERM requeues from the trap, and the trainer resumes from the
# newest COMPLETE checkpoint.
#
#SBATCH --job-name=train
#SBATCH --account=gratis
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@120
#SBATCH --output=/storage/homefs/%u/ubelix/logs/%x-%j.out

set -uo pipefail

S=/scratch/network/users/$USER
REPO=${ATR_TRAIN_REPO:-$HOME/training-atr-models}
# Run the commit this job was submitted with (#147): REPO becomes a worktree of it.
# shellcheck source=pin_code.sh
source "$REPO/ubelix/pin_code.sh"; pin_code || exit 1
# Overridable so the same job can run under the transformers 5.x image:
#   ubelix/submit.sh ubelix/train.sbatch -- --export=ALL,SIF=$HOME/ubelix/vlm-train-tf5.sif
# Die Vorgabe ist tf5, weil das alte Abbild die Modelle nicht laden kann, die
# wir heute trainieren: vlm-train.sif hat transformers 4.57.6 und kennt
# `qwen3_5` NICHT, vlm-train-tf5.sif hat 5.17.0 und kennt es. Job 17808414
# starb daran nach 59 Sekunden, weil es ohne SIF= eingereicht wurde.
# Gemessen 10.10.2026. Wer einen alten Lauf nachstellen will, setzt SIF
# ausdrücklich — und sieht in dessen Log nach, welches Abbild es war.
SIF=${SIF:-$HOME/ubelix/vlm-train-tf5.sif}
JOB_ID=${JOB_ID:-$(cat "$S/runs/last-prepared.jobid" 2>/dev/null)}
[ -n "${JOB_ID:-}" ] || { echo "set JOB_ID=<id> from a prepare run" >&2; exit 2; }

export HF_HOME=/storage/research/wbkolleg_dh_1/Textrecognition_Training/hf_hub

# Same split as prepare.sbatch, for the same reason: the research fileset is at
# 11.83 T of a 12 T hard limit, and an arrow cache that grows into it stops jobs
# with `Errno 122` disguised as a `DatasetGenerationError`. Downloads stay on the
# share, arrow goes to scratch. Both stages must agree, or the GPU stage
# re-materializes what prepare already wrote.
export HF_DATASETS_CACHE=$S/hf_datasets
mkdir -p "$HF_DATASETS_CACHE"

# HF token, if one is present. Read from a PRIVATE file in $HOME, never from
# $HF_HOME/token: HF_HOME points at the group-readable research share, so the
# default location would expose the token to everyone in wbkolleg_dh_1.
#
# Without it, prepare is rate-limited as an anonymous IP and a corpus with many
# project directories dies mid-stream:
#   429 … We had to rate limit your IP … make sure you pass a HF_TOKEN
# (job 14710443, koenigsfelden-charters-post-1500, 1,185 project globs.)
# `-r` (readable) is not enough, and that is not hypothetical: the token file
# existed, was mode 600, and held ZERO bytes, while every job logged "present".
# The trainer's "unauthenticated requests" warning was the true signal. Require a
# non-empty file whose content looks like a token, and say which check failed.
HF_TOKEN=""
if [ -s "$HOME/.hf_token" ]; then
  HF_TOKEN=$(tr -d '[:space:]' < "$HOME/.hf_token")
fi
case "$HF_TOKEN" in
  hf_?*) export HF_TOKEN; echo "== HF token: present (${#HF_TOKEN} chars)" ;;
  "")    unset HF_TOKEN; echo "== HF token: ABSENT or EMPTY (~/.hf_token) — anonymous rate limits apply" ;;
  *)     unset HF_TOKEN; echo "== HF token: ~/.hf_token does not look like a token (expected hf_…) — ignoring it" ;;
esac
# Ohne diese Zeile stand in keinem Log und in keinem Jobdatensatz, in
# welchem Container eine Zahl gemessen wurde — bei zwei Abbildern, die
# sich um eine transformers-Hauptversion unterscheiden.
TF_VERSION=$(apptainer exec "$SIF" /opt/vlm-train/bin/python -c 'import transformers; print(transformers.__version__)' 2>/dev/null)
echo "== SIF: $SIF (transformers ${TF_VERSION:-nicht abfragbar})"
export ATR_TRAIN_JOBS_ROOT=$S/runs/jobs
export ATR_TRAIN_CHECKPOINT_ROOT=$S/runs/checkpoints
export ATR_TRAIN_TRAINED_ROOT=$S/runs/trained
# Where register copies the weights before scratch forgets them (#441, #440).
export ATR_TRAIN_SHARE_BACKUP_ROOT=/storage/research/wbkolleg_dh_1/Textrecognition_Training/trained-ubelix
export ATR_TRAIN_ARTEFACT_CACHE_ROOT=$S/expA/artefacts
export PYTHONPATH=$REPO/src:$REPO/engines
export ATR_TRAIN_VENVS_ROOT=/opt
# The image is the venv: one interpreter, chosen with SIF for the base (#162).
export ATR_TRAIN_IMAGE_PYTHON=/opt/vlm-train/bin/python
export ATR_TRAIN_GPU=0
export ATR_TRAIN_PREEMPTABLE=1

run() {
  ${RUN_EXEC:-} apptainer exec --nv \
    --bind /storage/research:/storage/research \
    --bind /scratch:/scratch --bind /rs_scratch:/rs_scratch \
    --env HF_HOME="$HF_HOME" --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    --env ATR_TRAIN_JOBS_ROOT="$ATR_TRAIN_JOBS_ROOT" \
    --env ATR_TRAIN_CHECKPOINT_ROOT="$ATR_TRAIN_CHECKPOINT_ROOT" \
    --env ATR_TRAIN_TRAINED_ROOT="$ATR_TRAIN_TRAINED_ROOT" \
    --env ATR_TRAIN_SHARE_BACKUP_ROOT="$ATR_TRAIN_SHARE_BACKUP_ROOT" \
    --env ATR_TRAIN_ARTEFACT_CACHE_ROOT="$ATR_TRAIN_ARTEFACT_CACHE_ROOT" \
    --env PYTHONPATH="$PYTHONPATH" --env ATR_TRAIN_VENVS_ROOT=/opt --env ATR_TRAIN_IMAGE_PYTHON="$ATR_TRAIN_IMAGE_PYTHON" \
    --env ATR_TRAIN_GPU=0 --env ATR_TRAIN_PREEMPTABLE=1 \
    "$SIF" "$@"
}

# A requeue must never re-run a job that already finished. Seen for real: the
# Qwen3.5-2B arm (14764647) completed, and Slurm then showed it PENDING again.
# Re-entering a `completed` record is an illegal transition, and the failure path
# would try to write over a finished result. Checked before anything is loaded.
STATUS=$(python3 -c "import json;print(json.load(open('$ATR_TRAIN_JOBS_ROOT/$JOB_ID/job.json'))['status'])" 2>/dev/null)
case "$STATUS" in
  completed|failed|cancelled)
    echo "== job $JOB_ID is already $STATUS — nothing to do, not re-running"
    exit 0 ;;
esac

echo "== attempt $((${SLURM_RESTART_COUNT:-0} + 1)) — job $JOB_ID ($STATUS) on $(hostname) $(date -Is)"

# The trap requeues ONCE. Measured 12.10.2026 (17890142, the 24 h wall): two TERMs
# in the same second, the handler ran twice, and the second `scontrol requeue`
# of a job that was already requeued printed "(requeue refused)" into a log that
# had requeued — the line a reader looks for to decide whether the wall requeues
# (#232). Where the second TERM comes from is read, not measured: most likely the
# requeue itself, since Slurm tears the step down to put the job back. A flag
# rather than `trap - TERM`: with the trap reset, a TERM between the echo and
# `scontrol requeue` would end this shell before the requeue.
# What the requeue says is in one place for both files (#150): a requeue
# Slurm does not accept during a preemption is not a job that ends.
. "$REPO/ubelix/requeue_trap.sh"
REQUEUED=
trap '
  if [ -n "$REQUEUED" ]; then
    echo "== SIGTERM at $(date -Is) — again; $SLURM_JOB_ID is already requeueing, the step is being torn down"
  else
    REQUEUED=1
    echo "== SIGTERM at $(date -Is) — requeueing $SLURM_JOB_ID"
    kill -TERM "$PID" 2>/dev/null
    requeue_once
  fi
' TERM

# `run … &` alone backgrounds a subshell running the function, and $! is that
# subshell: the trap's TERM ended there, the runner never saw it, and the trainer
# ran on until KillWait (kraken 21288367, #171). With `exec` the subshell becomes
# apptainer, which passes the signal on to the runner.
RUN_EXEC=exec run python -m vlm_train_svc.runner --root "$ATR_TRAIN_JOBS_ROOT" --job-id "$JOB_ID" &
PID=$!
# `wait` returns on a trapped signal with 128+signum without waiting for the
# child; re-wait for the real status.
wait "$PID"; CODE=$?
while [ "$CODE" -gt 128 ]; do wait "$PID"; CODE=$?; done

echo "== runner exited $CODE"
python3 "$REPO/ubelix/report.py" "$ATR_TRAIN_JOBS_ROOT" "$JOB_ID" || true
exit "$CODE"
