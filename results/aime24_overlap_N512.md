# aime24, Qwen2.5-7B vs Qwen-2.5-7B-SimpleRL-Zoo, N=512 samples/problem, 30 problems

| model | pass@1 | problems solved at least once (pass@N) |
|---|---|---|
| base | 0.072 | 20 |
| SimpleRL-Zoo (RL) | 0.156 | 19 |

| solved by | problems |
|---|---|
| both | 17 |
| base only | 3 |
| RL only | 2 |
| neither | 8 |

RL-only problems (idx: base count / RL count): 28: 0/1, 29: 0/1
base-only problems: 10: 3/0, 17: 55/0, 19: 1/0
