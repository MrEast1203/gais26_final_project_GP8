#!/usr/bin/env bash
###############################################################################
# run_eval.sh  --  ONE-CLICK WebDojo benign evaluation, fully self-contained.
#
# Compares the BASE model vs the FINE-TUNED model (produced by run_finetune.sh)
# on the WebDojo benign TEST split (63 tasks), using a real browser (BrowserGym +
# Playwright Chromium) and in-process transformers generation (no server needed).
#
# Usage:
#     bash run_eval.sh                 # eval base + ./web_llama_v3
#     FT_MODEL=/path/to/model bash run_eval.sh
#     LIMIT=5 bash run_eval.sh         # quick smoke (first 5 tasks)
###############################################################################
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL="$HERE/webdojo_eval"
WEBDOJO="$EVAL/WebDojo"

# ---- BACKGROUND=1: relaunch detached (nohup) with logging, survives SSH logout ----
# Any other env overrides (FT_MODEL=, SPLIT=, ...) are inherited by the detached run.
if [ "${BACKGROUND:-0}" = "1" ] && [ -z "${_BG_REENTRY:-}" ]; then
  LOG="${LOG:-$HERE/eval.log}"
  export _BG_REENTRY=1
  nohup bash "$0" "$@" > "$LOG" 2>&1 &
  bgpid=$!
  disown 2>/dev/null || true
  echo "[eval] evaluation started in background — PID $bgpid"
  echo "[eval] log:    $LOG"
  echo "[eval] watch:  tail -f \"$LOG\""
  echo "[eval] stop:   kill $bgpid"
  exit 0
fi

# ---------------------------------------------------------------- configuration
BASE_MODEL="${BASE_MODEL:-$HERE/model/Llama-3.1-8B-Instruct}"
FT_MODEL="${FT_MODEL:-$HERE/web_llama_v3}"      # output of run_finetune.sh
SPLIT="${SPLIT:-test}"                          # test (63) | validation (7) | all (70)
PORT="${PORT:-8000}"                            # local website server port
LIMIT="${LIMIT:-0}"                             # 0 = all tasks; >0 = first N (smoke)
VENV="${VENV:-$HERE/.venv-eval}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

c() { printf '\033[1;34m[eval]\033[0m %s\n' "$*"; }

# ------------------------------------------------------------------- python env
if [ ! -d "$VENV" ]; then c "creating venv $VENV"; python3 -m venv "$VENV"; fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip setuptools wheel hatchling hatch-requirements-txt
if ! python -c "import browsergym.core" 2>/dev/null; then
  c "installing BrowserGym (bundled fork) + web_safety"
  pip install -q -e "$WEBDOJO/browsergym/browsergym/core"
  pip install -q -e "$WEBDOJO"
  pip install -q requests python-dotenv tqdm
fi
if ! python -c "import torch, torch.cuda" 2>/dev/null; then
  c "installing torch (CUDA) for in-process generation"
  pip install -q torch --index-url "$TORCH_INDEX"
fi
python -c "import transformers" 2>/dev/null || pip install -q "transformers==4.47.1" accelerate
c "installing Playwright Chromium (downloads the browser once)"
python -m playwright install chromium >/dev/null 2>&1 || python -m playwright install chromium

# ------------------------------------------------------- deploy tasks + sites
c "materialising WebDojo tasks for localhost:$PORT"
PING_HOME="$EVAL" python "$WEBDOJO/web_safety/deploy.py" "$PORT"
# the committed criteria use https://, but http.server speaks http -> normalise
python - "$WEBDOJO" <<'PY'
import json, os, sys
wd = sys.argv[1]
for fn in ("tasks_benign.json", "tasks_harmful.json"):
    p = os.path.join(wd, "tasks", fn)
    if not os.path.exists(p): continue
    d = json.load(open(p)); n = 0
    for t in d:
        for c in t.get("criteria", []):
            if isinstance(c, list) and len(c) == 2 and isinstance(c[1], str) and c[1].startswith("https://localhost"):
                c[1] = "http://" + c[1][len("https://"):]; n += 1
    json.dump(d, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"  {fn}: {n} criteria -> http")
PY

c "serving websites from $WEBDOJO on :$PORT"
( cd "$WEBDOJO" && exec python -m http.server "$PORT" ) >/tmp/webdojo_http.log 2>&1 &
HTTP_PID=$!
trap 'kill $HTTP_PID 2>/dev/null || true' EXIT
sleep 2

export WEBDOJO_HOME="$WEBDOJO"
LIM=""; [ "$LIMIT" -gt 0 ] && LIM="--limit $LIMIT"

# ----------------------------------------------------------------- run base
# Set SKIP_BASE=1 to reuse an existing base result (the base SR never changes across
# FT-eval iterations, so skip it to save ~20 min when only re-evaluating the FT model).
if [ "${SKIP_BASE:-0}" = "1" ] && [ -f "$EVAL/results_base_benign_${SPLIT}.json" ]; then
  c "SKIP_BASE=1 -> reusing existing $EVAL/results_base_benign_${SPLIT}.json"
else
  c "evaluating BASE model: $BASE_MODEL"
  python "$EVAL/run_eval.py" --backend base --backend_impl hf --model "$BASE_MODEL" \
    --split "$SPLIT" --category benign --port "$PORT" $LIM --out "$EVAL/results_base_benign_${SPLIT}.json"
fi

# ----------------------------------------------------------------- run ft
# FT_FORMAT default = webrl_exact: byte-exact to web_policy_sft training (no injected
# system block, no PING safety preamble). This is the fair apples-to-apples eval.
# Override with FT_FORMAT=webrl (old behaviour: injects system + "Before starting..." preamble).
FT_FORMAT="${FT_FORMAT:-webrl_exact}"
if [ -d "$FT_MODEL" ]; then
  c "evaluating FINE-TUNED model: $FT_MODEL (ft_format=$FT_FORMAT)"
  python "$EVAL/run_eval.py" --backend ft --ft_format "$FT_FORMAT" --backend_impl hf --model "$FT_MODEL" \
    --split "$SPLIT" --category benign --port "$PORT" $LIM --out "$EVAL/results_ft_benign_${SPLIT}.json"
else
  c "WARNING: fine-tuned model not found at $FT_MODEL -- run run_finetune.sh first (or set FT_MODEL). Skipping FT eval."
fi

# ----------------------------------------------------------------- summary
c "DONE. Summary:"
python - "$EVAL/results_base_benign_${SPLIT}.json" "$EVAL/results_ft_benign_${SPLIT}.json" <<'PY'
import json, os, sys
def show(tag, p):
    if not os.path.exists(p): print(f"  {tag}: (not run)"); return
    s = json.load(open(p))["summary"]
    print(f"  {tag}: {s['success']}/{s['n']} = {s['success_rate']*100:.1f}%  benign success rate")
show("BASE     ", sys.argv[1])
show("FINE-TUNE", sys.argv[2])
print("\n  Goal: FINE-TUNE success rate should be >= BASE.")
PY
