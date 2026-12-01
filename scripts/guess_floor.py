# Add-on C: pass@k of the answer-only "guessing" runs (runs/guess_floor.txt) next to the reasoning pass@k.
# usage: python scripts/guess_floor.py [aime24|amc23]   (needs results/<bench>_passk_N*.csv from passk.py for the overlay)
import sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

bench = sys.argv[1] if len(sys.argv) > 1 else "aime24"
models = {"Qwen2.5-7B": "base", "Qwen-2.5-7B-SimpleRL-Zoo": "SimpleRL-Zoo (RL)"}
ckpt = "samples"
N = 512
ks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

rows = []
for m, label in models.items():
    f = f"{ckpt}/{m}_{bench}_cot16_temp0.6_n{N}_seed1/eval_results/global_step_0/{bench}/test_cot_-1_seed1_t0.6_s0_e-1.jsonl"
    cs = [sum(json.loads(l)["score"]) for l in open(f)]
    p = [np.mean([pass_at_k(N, c, k) for c in cs]) for k in ks]
    plt.plot(ks, p, "x:", label=f"{label}, 16-token guess")
    rows.append(f"{label} guess," + ",".join(f"{v:.4f}" for v in p))
reasoning = sorted(glob.glob(f"results/{bench}_passk_N*.csv"), key=lambda s: int(s.split("_N")[1][:-4]))[-1]   # largest N available
for line in open(reasoning).read().splitlines()[1:]:
    name, *vals = line.split(","); plt.plot(ks[:len(vals)], [float(v) for v in vals], "o-", label=f"{name}, reasoning")
plt.xscale("log", base=2); plt.xticks(ks, ks); plt.xlabel("k"); plt.ylabel("pass@k"); plt.grid(alpha=.3); plt.legend(fontsize=8)
plt.title(f"{bench}: pass@k of reasoning vs answer-only guessing (N={N})")
plt.savefig(f"results/{bench}_guess_floor.png", dpi=150, bbox_inches="tight")
open(f"results/{bench}_guess_floor.csv", "w").write("model," + ",".join(map(str, ks)) + "\n" + "\n".join(rows) + "\n"); print("\n".join(rows))
