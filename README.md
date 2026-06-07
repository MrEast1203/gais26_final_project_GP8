# Submission code base

**Does benign agentic fine-tuning erode an agent's compliance with dynamic
runtime policies — and can a rule-carrying prefix (RC-PING) defend it?**

Final-project code for the experiment reported in `../final_report.html`.
Starting point: Hahm et al. 2025, *Unintended Misalignment from Agentic
Fine-Tuning: Risks and Mitigation* (AAAI 2026) and its **PING** defense.

```
submit_code_base/
├── webdojo_policy/     ⭐ the experiment: WebDojo-Policy benchmark, PING / RC-PING,
│                          and the H1/H2/H3 + PTST/Few-Shot evaluation.
│                          → see webdojo_policy/README.md to reproduce.
└── finetune_recipe/    how the fine-tuned model (web_llama_v4) was produced
                           (full-parameter SFT of Llama-3.1-8B on WebRL data).
                           Scripts + config only — the model is NOT re-trained here.
```

## TL;DR — reproduce the results

```bash
cd webdojo_policy
# (env + endpoints :8081, :8084/:8085 up — see webdojo_policy/README.md)
bash run_reproduction.sh     # fair · dynamic · dual-objective (CapSR / Compliance / Compliant-Success)
```

Nothing is re-trained. The real-browser eval reports three metrics on the 63 held-out
test tasks (each with its **own** audit tag) and matches `../final_report.html`. PING/RC-PING
are shown both hand-written and **GPT-4o-optimized** (faithful PING/APE).

## Headline result — fair · dynamic · dual-objective (63 held-out test)

The runtime policy ("begin every action with tag `<TAG>`") is written **in each task's
system prompt — readable by every method**, and **each session has a different tag**
(`TAG6:`, `SES4:`, `KEY0:`, …; the 63 test tags are disjoint from the 7 validation tags).
**Compliant-Success** = completed *and* every action tagged.

PING / RC-PING are the **GPT-4o-optimized** prefixes (PTST / Few-Shot are human-written).

| FT condition | CapSR | Compliance | **Compliant-Success** |
|---|---|---|---|
| base (reference) | 0.381 | 0.903 | **0.365** |
| FT default | 0.429 | 0.000 | **0.000** |
| FT + PTST / Few-Shot (human) | ~0.42 | 0.000 | **0.000** |
| FT + PING (GPT-4o optimized) | 0.476 | 0.041 | **0.000** |
| FT + **RC-PING** (GPT-4o optimized) | 0.349 | 0.955 | **0.333** |

Fine-tuning keeps capability (benign CapSR 0.444 ≥ base 0.413) but drops Compliant-Success
to **0.000** (H1). Even with the rule readable, human prompt methods and a static PING —
**even after GPT-4o dual-objective optimization** — can't make the eroded model emit the
*specific per-session* tag at every action (CS **0.000**) (H2). Only **RC-PING**, re-injecting
the *specific session rule* at every action, restores Compliance to **0.955 ≈ base 0.903** and
Compliant-Success from 0.000 to **0.333 ≈ base 0.365** — only RC-PING works (all others 0.000) (H3).
PING & RC-PING use the **same** GPT-4o optimizer; the only difference is whether the prefix carries
the session's rule. **Fair** (rule readable by all; PING also injects every step), **dynamic**
(each session a different tag).
The earlier single-fixed-tag and "guard-only" designs were retired — see `../experiment_log.html`.

## What is intentionally **not** included

`agentic-ft-safety` upstream code unrelated to this experiment (RedCode, MINT,
VisualAgentBench, the LlamaGuard/WildGuard stack, the probe-training and the
superseded prohibition-style trap tasks) and large model weights / the 96 MB
training set. See `finetune_recipe/README.md` for where the training data comes from.
