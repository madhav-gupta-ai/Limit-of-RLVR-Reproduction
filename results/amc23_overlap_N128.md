# amc23, Qwen2.5-7B vs Qwen-2.5-7B-SimpleRL-Zoo, N=128 samples/problem, 40 problems

| model | pass@1 | problems solved at least once (pass@N) |
|---|---|---|
| base | 0.369 | 39 |
| SimpleRL-Zoo (RL) | 0.558 | 37 |

| solved by | problems |
|---|---|
| both | 36 |
| base only | 3 |
| RL only | 1 |
| neither | 0 |

RL-only problems (idx: base count / RL count): 11: 0/2
base-only problems: 12: 1/0, 31: 2/0, 32: 1/0
