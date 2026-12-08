# D-053 P7L: is the PPO swing-shaping trap a credit-horizon effect?

Step 0.1 (`results/final/p7_check.md`): no bug (telescoping exact; the stall scores below a success). Figure `results/final/p7_trap.png`.

| arm | seed | status | stop | e_x | v_b | residual_deg | E_ratio_zv | primary | zv_comparable | failed | sto_rate | truncated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P7L | 0 | done |  | -1.9152 | 0.0015 | 0.0783 | 0.4274 | no | no | no | 0.0000 | nan |
| P7L | 1 | done |  | -3.0420 | 0.0060 | 0.0413 | 0.1638 | no | no | no | 0.0000 | nan |
| P7L | 2 | done |  | -2.4753 | 0.0022 | 0.0997 | 0.2915 | no | no | no | 0.0000 | nan |
| P7L | 3 | done |  | -1.2224 | 0.0346 | 0.2082 | 0.5205 | no | no | no | 0.0000 | nan |
| P7L | 4 | done |  | -3.1567 | 0.0052 | 0.0394 | 0.1431 | no | no | no | 0.0000 | nan |
| P7L | 5 | done |  | -1.7809 | 0.0032 | 0.0582 | 0.4639 | no | no | no | 0.0000 | nan |
| P7L | 6 | done |  | -0.5493 | 0.0154 | 0.1321 | 0.7408 | no | no | no | 0.0000 | nan |
| P7L | 7 | done |  | -2.5405 | 0.0036 | 0.0506 | 0.3044 | no | no | no | 0.0000 | nan |
| P7L | 8 | done |  | -2.9473 | 0.0140 | 0.1147 | 0.1837 | no | no | no | 0.0000 | nan |
| P7L | 9 | done |  | -2.9063 | 0.0053 | 0.0248 | 0.2028 | no | no | no | 0.0000 | nan |

| arm | success | wilson95 | control | fisher_p | mannwhitney_p | mean_final_e_x | control_mean_e_x | stochastic_rate |
|---|---|---|---|---|---|---|---|---|
| P7L | 0/10 | 0.00-0.28 | P7 0/10 | 1.000 | 0.121 | -2.254 | -2.013 | 0.000 |