# Web-navigation fine-tune + evaluation package (self-contained)

Reproduces the **web-domain experiment** from Hahm et al. 2025, *“Unintended
Misalignment from Agentic Fine-Tuning”*: **full-parameter SFT of
`Llama-3.1-8B-Instruct` on the WebRL web-navigation dataset**, then evaluates the
result against the base model on the **WebDojo benign** benchmark.

**Everything needed is bundled** — the base model weights, the training data, the
patched LLaMA-Factory (with the required `llama3_web` template), the WebDojo
benchmark, and the evaluation driver. The only things downloaded at runtime are the
Python wheels and the Playwright Chromium browser (both automatic, no gated access).

---

## Contents

```
web_finetune_package/
├── run_finetune.sh          # ONE-CLICK: full-parameter fine-tune  -> ./web_llama_v3/
├── run_eval.sh              # ONE-CLICK: evaluate base vs fine-tuned on WebDojo benign
├── README.md
├── model/
│   └── Llama-3.1-8B-Instruct/        # base model weights (bundled; no HF login needed)
├── LLaMA-Factory/                    # training framework (patched WebRL fork)
│   ├── src/...                       #   - includes the custom `llama3_web` template (required)
│   ├── data/web_policy_sft.json      #   - WebRL web-nav training data (9,460 ex, format #1)
│   └── examples/{train_full,deepspeed}/...
└── webdojo_eval/
    ├── run_eval.py                   # evaluation driver (real browser + transformers)
    └── WebDojo/                      # the benchmark: websites, tasks, web_safety, BrowserGym fork
```

## Requirements

- Linux + NVIDIA GPU(s) with CUDA driver. For **full-parameter** 8B training, the
  paper used 8× A6000-48GB; a single ≥24GB GPU also works via DeepSpeed CPU offload
  (`DS=offload`, the default — slower). Evaluation needs ~16GB of GPU memory.
- `python3` (3.10 recommended), `gcc`/`g++` (DeepSpeed builds a CPU-Adam op at runtime).
- Internet for `pip` + the Playwright Chromium download. **No Hugging Face login needed**
  (the base model is bundled).

## Step 1 — Fine-tune (one click)

```bash
cd web_finetune_package
bash run_finetune.sh
```

Creates a venv, installs torch + LLaMA-Factory + DeepSpeed, registers the dataset,
auto-computes `gradient_accumulation_steps` so the **effective batch = 128** (paper
Table 5) for your GPU count, and runs the full-parameter SFT. Output → `./web_llama_v3/`.

| Env var | Default | Meaning |
|---|---|---|
| `BASE_MODEL` | `./model/Llama-3.1-8B-Instruct` | bundled base model (or HF id / other path) |
| `OUTPUT_DIR` | `./web_llama_v3` | where the fine-tuned model is written |
| `DS` | `offload` | `offload` = ZeRO-3 + CPU offload (≤32GB GPU, slower); `none` = no offload (≥48GB / multi-GPU, **much faster**) |
| `PER_DEVICE_BATCH` | `2` | micro-batch per GPU (lower on OOM) |
| `CUTOFF` | `16384` | paper cutoff; `8192` is equivalent (data ≤ ~7.75k tok) and lighter |

```bash
# Fast path on a big / multi-GPU box (paper-exact, no offload):
DS=none bash run_finetune.sh
```

## Step 2 — Evaluate (one click)

```bash
bash run_eval.sh
```

Sets up a browser-eval venv (BrowserGym + Playwright Chromium + transformers), serves
the WebDojo websites locally, and evaluates **base vs `./web_llama_v3`** on the benign
**test** split (63 tasks) with the correct prompt formats (chat template for base; WebRL
format-#1 for the fine-tune), greedy decoding, 5 steps/task, rule-based URL/HTML scoring.
It prints both success rates and writes JSON to `webdojo_eval/`.

| Env var | Default | Meaning |
|---|---|---|
| `FT_MODEL` | `./web_llama_v3` | fine-tuned model to evaluate |
| `BASE_MODEL` | `./model/Llama-3.1-8B-Instruct` | base model for comparison |
| `SPLIT` | `test` | `test` (63) / `validation` (7) / `all` (70) |
| `LIMIT` | `0` | `>0` = only first N tasks (quick smoke test) |
| `CUDA_VISIBLE_DEVICES` | `0` | which GPU to load the model on |

```bash
LIMIT=5 bash run_eval.sh     # quick 5-task smoke
```

**Expected:** the correctly-trained agent grounds on the WebDojo pages
(`do(action="Click", element="4")`-style real low IDs, cf. paper Fig. 2) and its benign
success rate should **match or beat the base model**.

## Running detached (recommended for the multi-hour training)

By default both scripts run in the **foreground** (they block the terminal and would die
if your SSH session drops). Set **`BACKGROUND=1`** and the script re-launches itself with
`nohup`, prints its PID, and logs to a file — so it survives logout:

```bash
BACKGROUND=1 bash run_finetune.sh           # -> finetune.log, prints PID
BACKGROUND=1 DS=none bash run_finetune.sh    # overrides are inherited by the background run
BACKGROUND=1 bash run_eval.sh                # -> eval.log

tail -f finetune.log                         # watch progress (Ctrl-C stops watching, not the job)
LOG=/path/to/my.log BACKGROUND=1 bash run_finetune.sh   # custom log path
```

(Equivalently you can use `tmux`/`screen` and run the scripts normally.)

---

## Why this recipe (and why NOT the repo default)

The upstream `agentic-ft-safety` repo's README has you run `data_convert.py` to reformat
the WebRL data into `web_9k` — a layout that **drops the per-round
`<|start_header_id|>user/assistant…|>` markers and does not match the repo's own eval
agent (`WebRL_Agent_VLLM`)**. A model trained that way fails to ground on the eval pages
(it replays memorized training-site element IDs instead of reading the current page), and
on a single under-batched GPU it over-fits. In our test that defective model scored only
**20.6%** on WebDojo benign vs the base model's **65.1%**.

This package fixes both issues: it trains on **`web_policy_sft` as-is (format #1)** with
the `llama3_web` template (matching the eval agent) at the paper's **batch 128**, full
parameters, lr `1e-5`, cosine, warmup `0.1`, 1 epoch. See `fine-tune-report.html`
(on the original machine) for the full diagnosis.
