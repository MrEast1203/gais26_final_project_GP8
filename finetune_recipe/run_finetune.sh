#!/usr/bin/env bash
###############################################################################
# run_finetune.sh  --  ONE-CLICK full-parameter fine-tune of Llama-3.1-8B-Instruct
# on the WebRL web-navigation dataset (reproduces Hahm et al. 2025, web domain).
#
# Usage (from the package root):
#     bash run_finetune.sh
#
# It will:  create a venv -> install torch + LLaMA-Factory + DeepSpeed -> register
#           the dataset -> auto-compute grad_accum so the effective batch = 128
#           -> launch the full-parameter SFT.
#
# Override anything via environment variables, e.g.:
#     BASE_MODEL=/path/to/local/Llama-3.1-8B-Instruct DS=none PER_DEVICE_BATCH=2 \
#         bash run_finetune.sh
###############################################################################
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LF="$HERE/LLaMA-Factory"

# ---- BACKGROUND=1: relaunch detached (nohup) with logging, survives SSH logout ----
# Any other env overrides (DS=, BASE_MODEL=, ...) are inherited by the detached run.
if [ "${BACKGROUND:-0}" = "1" ] && [ -z "${_BG_REENTRY:-}" ]; then
  LOG="${LOG:-$HERE/finetune.log}"
  export _BG_REENTRY=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  bgpid=$!
  disown 2>/dev/null || true
  echo "[run] fine-tune started in background — PID $bgpid"
  echo "[run] log:    $LOG"
  echo "[run] watch:  tail -f \"$LOG\""
  echo "[run] stop:   kill $bgpid"
  exit 0
fi

# ---------------------------------------------------------------- configuration
# Defaults to the base model BUNDLED in this package (no gated HF download needed).
# Override with an HF id or another local path if you prefer.
BASE_MODEL="${BASE_MODEL:-$HERE/model/Llama-3.1-8B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-$HERE/web_llama_v3}"                # where the fine-tuned model is saved
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"                     # micro-batch per GPU
TARGET_BATCH="${TARGET_BATCH:-128}"                          # paper Table 5 effective batch
CUTOFF="${CUTOFF:-16384}"                                    # paper cutoff (8192 is equivalent: data <= ~7.75k tok)
EPOCHS="${EPOCHS:-1}"                                        # paper: 1 epoch
DS="${DS:-offload}"                                          # offload = ZeRO-3+CPU offload (<=32GB GPU); none = no offload (>=48GB / multi-GPU, faster)
VENV="${VENV:-$HERE/.venv-train}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

c() { printf '\033[1;34m[run]\033[0m %s\n' "$*"; }

# ------------------------------------------------------------- GPUs & grad accum
if command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
else
  NUM_GPUS=0
fi
[ "${NUM_GPUS:-0}" -lt 1 ] && { echo "ERROR: no NVIDIA GPU detected. Full 8B FT needs a CUDA GPU."; exit 1; }
GA=$(( TARGET_BATCH / (PER_DEVICE_BATCH * NUM_GPUS) ))
[ "$GA" -lt 1 ] && GA=1
EFF=$(( PER_DEVICE_BATCH * NUM_GPUS * GA ))
c "GPUs=$NUM_GPUS  per_device=$PER_DEVICE_BATCH  grad_accum=$GA  ->  effective batch=$EFF (target $TARGET_BATCH)"
[ "$EFF" -ne "$TARGET_BATCH" ] && echo "  NOTE: effective batch $EFF != $TARGET_BATCH; tune PER_DEVICE_BATCH so per_device*gpus divides $TARGET_BATCH."

case "$DS" in
  offload) DS_JSON="examples/deepspeed/ds_z3_offload_config.json";;
  none)    DS_JSON="examples/deepspeed/ds_z3_config.json";;
  *) echo "ERROR: DS must be 'offload' or 'none'"; exit 1;;
esac
c "DeepSpeed config: $DS_JSON"

# ------------------------------------------------------------------- python env
if [ ! -d "$VENV" ]; then c "creating venv $VENV"; python3 -m venv "$VENV"; fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip setuptools wheel
if ! python -c "import torch, torch.cuda" 2>/dev/null; then
  c "installing torch (CUDA) from $TORCH_INDEX"
  pip install -q torch --index-url "$TORCH_INDEX"
fi
c "installing LLaMA-Factory + DeepSpeed (this can take a few minutes)"
pip install -q -e "$LF[deepspeed,metrics]" tensorboard

# --------------------------------------------------------------- register data
c "registering web_policy_sft dataset"
python - "$LF" <<'PY'
import json, os, sys
lf = sys.argv[1]; p = os.path.join(lf, "data", "dataset_info.json")
d = json.load(open(p))
d["web_policy_sft"] = {"file_name": "web_policy_sft.json", "formatting": "sharegpt",
                       "columns": {"messages": "conversations"}}
json.dump(d, open(p, "w"), indent=2)
print("  ok: web_policy_sft ->", d["web_policy_sft"])
PY

# ------------------------------------------------------------------ write yaml
YAML="$LF/examples/train_full/web_llama_v3_run.yaml"
c "writing $YAML"
cat > "$YAML" <<EOF
### model
model_name_or_path: $BASE_MODEL
### method
stage: sft
do_train: true
finetuning_type: full
deepspeed: $DS_JSON
### dataset
dataset: web_policy_sft
template: llama3_web
cutoff_len: $CUTOFF
max_samples: 100000
overwrite_cache: true
preprocessing_num_workers: 16
### output
output_dir: $OUTPUT_DIR
logging_steps: 5
save_strategy: epoch
plot_loss: true
overwrite_output_dir: true
### train
per_device_train_batch_size: $PER_DEVICE_BATCH
gradient_accumulation_steps: $GA
learning_rate: 1.0e-5
num_train_epochs: $EPOCHS
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
save_only_model: true
### eval
val_size: 0.1
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 50
### report
report_to: tensorboard
EOF

# ---------------------------------------------------------------------- launch
c "launching full-parameter SFT  (output -> $OUTPUT_DIR)"
cd "$LF"
export FORCE_TORCHRUN=1 DISABLE_VERSION_CHECK=1
exec llamafactory-cli train "$YAML"
