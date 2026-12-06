"""Paired bootstrap of per-task exact match between eval runs (the intervals in the report).

Per question count N: mean score, share of episodes ending at the context limit, edits per episode and
inference TFLOPs for each run; then each later run minus the first, paired by (task file, task id), with a
95% bootstrap interval (4,000 resamples, seed 0). Duplicate rows for a task keep the last one.

    MODAL_PROFILE=teel-lab-ace-ai uv run python analysis/paired.py prompt-zs prompt-tprompt-s10 prompt-aprompt-s25
"""
import sys, random
sys.path.insert(0, "analysis")
from runs import load
def cells(run):
    out = {}
    for r in load(run):
        if r.get("error") or r["policy"] != "clm": continue
        out.setdefault(r["n"], {})[(r["file"], r["task_id"])] = r
    return out
runs = sys.argv[1:]
C = {r: cells(r) for r in runs}
base = runs[0]
for n in (2, 4, 8):
    line = [f"N={n}"]
    for r in runs:
        d = C[r].get(n, {})
        line.append(f"{r}: {sum(x['score'] for x in d.values())/max(1,len(d)):.3f} (lim {sum(x.get('stop_reason')=='context_budget' for x in d.values())/max(1,len(d)):.0%}, ed {sum(x.get('n_edits',0) for x in d.values())/max(1,len(d)):.1f}, TF {sum(x.get('cache_aware_flops',0) for x in d.values())/max(1,len(d))/1e12:.0f})")
    print("  ".join(line))
    for r in runs[1:]:
        keys = sorted(set(C[base][n]) & set(C[r][n]))
        diffs = [C[r][n][k]["score"] - C[base][n][k]["score"] for k in keys]
        rng = random.Random(0); bs = []
        for _ in range(4000):
            s = [diffs[rng.randrange(len(diffs))] for _ in diffs]; bs.append(sum(s)/len(s))
        bs.sort(); m = sum(diffs)/len(diffs)
        print(f"     {r} - {base}: {m:+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}] n={len(keys)}")
