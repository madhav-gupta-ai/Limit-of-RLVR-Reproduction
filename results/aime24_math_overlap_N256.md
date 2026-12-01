# aime24, Qwen2.5-Math-7B vs Qwen2.5-Math-7B-Oat-Zero, N=256 samples/problem, 30 problems

| model | pass@1 | problems solved at least once (pass@N) |
|---|---|---|
| base | 0.131 | 20 |
| Oat-Zero (RL) | 0.300 | 23 |

| solved by | problems |
|---|---|
| both | 18 |
| base only | 2 |
| RL only | 5 |
| neither | 5 |

RL-only problems (idx: base count / RL count): 6: 0/7, 10: 0/4, 11: 0/1, 13: 0/1, 29: 0/1
base-only problems: 5: 1/0, 20: 145/0
