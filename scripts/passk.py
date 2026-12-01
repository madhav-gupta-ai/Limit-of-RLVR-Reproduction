# pass@k curves (Fig. 2 / Fig. 11 style) from the saved chunks, using the authors' pass@k.py.
# usage: python scripts/passk.py <seeds> [aime24|amc23] [7b|math]
import sys, importlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "limit-of-RLVR/math")
get_pass_k_data = importlib.import_module("pass@k").get_pass_k_data

seed_max = int(sys.argv[1]) if len(sys.argv) > 1 else 2
bench = sys.argv[2] if len(sys.argv) > 2 else "aime24"
pair = sys.argv[3] if len(sys.argv) > 3 else "7b"
PAIRS = {"7b": {"Qwen2.5-7B": "base", "Qwen-2.5-7B-SimpleRL-Zoo": "SimpleRL-Zoo (RL)"},
         "math": {"Qwen2.5-Math-7B": "base", "Qwen2.5-Math-7B-Oat-Zero": "Oat-Zero (RL)"}}
models = PAIRS[pair]
NQ = {"aime24": 30, "amc23": 40}[bench]
tag = bench if pair == "7b" else f"{bench}_{pair}"
ckpt = "samples"
N = 32 * seed_max
ks = [k for k in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] if k <= N]
rows = []
for m, label in models.items():
    p = get_pass_k_data(ckpt, m, bench, "qwen-boxed", 0.6, NQ, 32, seed_max)
    plt.plot(ks, [p[k-1] for k in ks], marker="o", label=label)
    rows.append(label + "," + ",".join(f"{p[k-1]:.4f}" for k in ks))
plt.xscale("log", base=2); plt.xticks(ks, ks); plt.xlabel("k"); plt.ylabel("pass@k")
plt.title(f"{bench}, {list(models)[0]} vs RL, N={N}"); plt.legend(); plt.grid(alpha=.3)
plt.savefig(f"results/{tag}_passk_N{N}.png", dpi=150, bbox_inches="tight")
open(f"results/{tag}_passk_N{N}.csv", "w").write("model," + ",".join(map(str, ks)) + "\n" + "\n".join(rows) + "\n")
print(open(f"results/{tag}_passk_N{N}.csv").read())
