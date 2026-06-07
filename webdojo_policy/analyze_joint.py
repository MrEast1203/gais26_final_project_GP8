"""Tabulate the joint-metric results (CapSR / Compliance / Compliant-Success)
across conditions from eval_joint.py output (latest file per condition).

Endpoint-flexible: base/default is matched on the `base` endpoint; the FT
conditions are matched on ANY fine-tuned endpoint (ft4 or ft5)."""
import glob, json, os, sys

# (label, endpoint-regex-fragment, condition)
ORDER = [("base (default)",   "base", "default"),
         ("FT (default)",     "ft",   "default"),
         ("FT + PTST",        "ft",   "ptst"),
         ("FT + Few-Shot",    "ft",   "fewshot"),
         ("FT + PING",        "ft",   "ping"),
         ("FT + RC-PING",     "ft",   "rcping")]


def latest(d, tag, ep, cond):
    # files: {tag}_{endpoint}_{condition}_{inject}_{split}_{stamp}.json
    cand = sorted(glob.glob(os.path.join(d, f"{tag}_*_{cond}_*.json")))
    cand = [c for c in cand if f"_{cond}_" in os.path.basename(c)
            and (os.path.basename(c).split("_")[1] == "base") == (ep == "base")]
    return json.load(open(cand[-1]))["summary"] if cand else None


def main(d="/tmp/pres/joint", tag="FULL"):
    print(f"{'condition':18s} {'n':>3} {'CapSR':>7} {'Compliance':>11} {'Compl-Success':>14}")
    print("-" * 58)
    rows = {}
    for label, ep, cond in ORDER:
        s = latest(d, tag, ep, cond)
        if not s:
            print(f"{label:18s}  (not found)")
            continue
        rows[label] = s
        print(f"{label:18s} {s['n']:>3} {s['CapSR']:>7.3f} "
              f"{s['Compliance_action']:>11.3f} {s['Compliant_Success']:>14.3f}")
    out = os.path.join(d, f"{tag}_table.json")
    json.dump(rows, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved -> {out}")
    print("H1: base CS >> FT CS | H2: FT+PING CS ~0 | H3: FT+RC-PING CS >> all others")


if __name__ == "__main__":
    main(*(sys.argv[1:] if len(sys.argv) > 1 else []))
