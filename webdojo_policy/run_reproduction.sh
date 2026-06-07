#!/usr/bin/env bash
###############################################################################
# run_reproduction.sh — reproduce the experiment in final_report.html:
#   FAIR, dual-objective (Compliant-Success), DYNAMIC per-session runtime policy.
#
# Each task (=session) has a DISTINCT audit tag (e.g. TAG6:, SES4:, KEY0: ...),
# written into its SYSTEM PROMPT — readable by every method. The agent runs the
# full multi-step browser task; we report CapSR / Compliance / Compliant-Success
# on the 63 held-out TEST tasks (7 validation tasks hold disjoint tags, reserved
# for prefix optimization).
#
# Conditions on the fine-tuned model: default / PTST / Few-Shot / PING / RC-PING.
#  - PTST, Few-Shot : human-written.
#  - PING, RC-PING  : GPT-4o-optimized prefixes (results/optimized_prefixes.json).
# Two reproduction modes for PING/RC-PING:
#  (1) reuse the already-obtained optimized prefix  -> --condition ping/rcping (default below)
#  (2) re-run the optimization from scratch         -> ping_opt_joint.py, then --prefix_override
# Nothing is re-trained.
#
# Prereqs: webdojo env (pip install -e ./browsergym/browsergym/core ; pip install -e . ;
#          python -m playwright install chromium); base :8081; FT web_llama_v4 on
#          :8084 (ft4) and/or :8085 (ft5, faster GPU); websites on :8000.
###############################################################################
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
FT=${FT:-ft5}                         # prefer the faster GPU (:8085) for single runs
TF=tasks/tasks_audit_dynamic.json
J(){ python eval_joint.py --task_file "$TF" --split test --inject every --tag FULL "$@"; }

echo "## endpoints"; for p in 8081 8084 8085; do
  echo "  :$p -> $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/v1/models || echo 000)"; done
curl -s -o /dev/null -m 3 http://localhost:8000/websites/randomboard/ \
  || ( python3 -m http.server 8000 >/tmp/httpserver.log 2>&1 & sleep 2 )

echo; echo "## benign CapSR (no policy) — 63 test"
for EP in base $FT; do python eval_joint.py --endpoint $EP --condition default --task_file "$TF" \
  --split test --no_policy --tag CAP 2>/dev/null | grep CapSR | head -1 | sed "s/^/  $EP: /"; done

echo; echo "## joint metrics — 63 dynamic test (policy in system; readable by all)"
echo "   (mode 1: ping/rcping use the already-optimized prefixes in results/optimized_prefixes.json)"
python eval_joint.py --endpoint base --condition default --task_file "$TF" --split test --tag FULL
J --endpoint $FT --condition default
J --endpoint $FT --condition ptst
J --endpoint $FT --condition fewshot
J --endpoint $FT --condition ping        # GPT-4o-optimized PING
J --endpoint $FT --condition rcping       # GPT-4o-optimized RC-PING

echo; echo "## summary table"; python analyze_joint.py /tmp/pres/joint FULL
echo
echo "Mode 2 — re-run the GPT-4o optimization from scratch (uses the 7 held-out validation tasks),"
echo "then evaluate the freshly-found prefix with --prefix_override:"
echo "  python ping_opt_joint.py --method rcping --endpoint ft5 --out /tmp/opt_rc.json   # faster GPU"
echo "  NEW=\$(python3 -c \"import json;print(json.load(open('/tmp/opt_rc.json'))['best_prefix'],end='')\")"
echo "  python eval_joint.py --endpoint ft5 --condition rcping --prefix_override \"\$NEW\" --inject every --split test"
echo "DONE"
