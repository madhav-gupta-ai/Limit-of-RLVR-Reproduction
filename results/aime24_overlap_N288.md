# aime24, Qwen2.5-7B vs Qwen-2.5-7B-SimpleRL-Zoo, N=288 samples/problem, 30 problems

| model | pass@1 | problems solved at least once (pass@N) |
|---|---|---|
| base | 0.075 | 20 |
| SimpleRL-Zoo (RL) | 0.158 | 18 |

| solved by | problems |
|---|---|
| both | 17 |
| base only | 3 |
| RL only | 1 |
| neither | 9 |

RL-only problems (idx: base count / RL count): 29: 0/1
base-only problems: 10: 1/0, 17: 29/0, 19: 1/0
