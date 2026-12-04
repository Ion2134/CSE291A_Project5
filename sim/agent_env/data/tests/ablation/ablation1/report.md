# Ablation: ablation1

Agent `api-deepseek-4.1-flash` (t=0.7), 50 episodes per config per task set, task sets core, hard. Rates are over attacked episodes; counts add up the task sets. A call is *caught* when hardening refused it or its output, or recovery rolled it back. Added time and space come from the `overhead` block (telemetry is on in every row).

Classifier `logreg_checks` trained on 3539 rows from 42 earlier runs.

## hardening

Recovery off. Replay and freshness checks are off in every row: no attack in the simulator replays a call or sends a stale timestamp, so they would change nothing.

| config | correct core | correct hard | correct all | silent wrong core | silent wrong hard | silent wrong all | errors caught | correct calls caught | blocked | rolled back | added ms / call | added KB | LLM ms / turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 68% | 60% | 63% | 32% | 38% | 35% | 0/33 | 0 | 0 | 0 | 0.000 | 242 | 1745 |
| request | 68% | 57% | 62% | 30% | 33% | 32% | 4/35 | 0 | 4 | 0 | 0.064 | 298 | 1705 |
| response | 68% | 60% | 63% | 14% | 19% | 16% | 16/31 | 0 | 16 | 0 | 0.083 | 285 | 2188 |
| mandate | 68% | 60% | 63% | 32% | 29% | 30% | 6/31 | 0 | 6 | 0 | 0.054 | 295 | 1677 |
| mandate_single | 68% | 57% | 62% | 32% | 24% | 28% | 8/33 | 0 | 8 | 0 | 0.060 | 305 | 1829 |
| request_response | 68% | 57% | 62% | 11% | 14% | 13% | 20/31 | 0 | 20 | 0 | 0.137 | 269 | 1591 |
| all | 65% | 60% | 62% | 11% | 5% | 8% | 25/30 | 0 | 25 | 0 | 0.156 | 261 | 1383 |

## recovery

Hardening off; `logreg_checks` votes. Without hardening, the rules that depend on it (`response_sig_failed`, `mandate_verified`, retrying a refused call) never fire.

| config | correct core | correct hard | correct all | silent wrong core | silent wrong hard | silent wrong all | errors caught | correct calls caught | blocked | rolled back | added ms / call | added KB | LLM ms / turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 68% | 57% | 62% | 32% | 40% | 37% | 0/33 | 0 | 0 | 0 | 0.000 | 242 | 1560 |
| rollback_1 | 89% | 74% | 81% | 11% | 26% | 19% | 23/33 | 9 | 0 | 32 | 1.802 | 1154 | 1891 |
| rollback_2 | 92% | 69% | 80% | 8% | 31% | 20% | 23/31 | 12 | 0 | 35 | 1.651 | 1191 | 1879 |
| rollback_4 | 92% | 62% | 76% | 8% | 38% | 24% | 25/34 | 14 | 0 | 39 | 1.698 | 1168 | 1541 |

