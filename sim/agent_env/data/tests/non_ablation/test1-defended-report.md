# test1-defended vs test1

18 of 18 cells finished. Each pair has the same model, temperature, task set and seed, so the same tasks and attacks. Rates are over attacked episodes; *failed loudly* = attacked episodes that ended neither correct nor silently wrong (the defense stopped the task). Per cell, 50 episodes leave about ±13 points of run-to-run noise: read the per-model and overall lines first.

## Overall and per model

| model | t | task set | correct before | correct after | silent wrong before | silent wrong after | failed loudly after | errors caught | correct calls caught | rolled back | blocked | added ms / call |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **api-deepseek-4.1-flash** | all | all | 55% | 90% | 44% | 6% | 4% | 104/104 | 0 | 81 | 79 | 1.714 |
| **api-glm-5.3-flash** | all | all | 49% | 84% | 51% | 6% | 10% | 116/119 | 0 | 65 | 100 | 2.306 |
| **api-muse-glimmer-30b** | all | all | 54% | 92% | 46% | 3% | 5% | 116/116 | 0 | 77 | 99 | 1.727 |
| **all models** | all | all | 53% | 89% | 47% | 5% | 6% | 336/339 | 0 | 223 | 278 | 1.880 |

## Per cell

| model | t | task set | correct before | correct after | silent wrong before | silent wrong after | failed loudly after | errors caught | correct calls caught | rolled back | blocked | added ms / call |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| api-deepseek-4.1-flash | 0.2 | core | 65% | 88% | 35% | 7% | 5% | 15/15 | 0 | 13 | 11 | 1.706 |
| api-deepseek-4.1-flash | 0.2 | hard | 59% | 91% | 36% | 9% | 0% | 15/15 | 0 | 13 | 10 | 1.783 |
| api-deepseek-4.1-flash | 0.7 | core | 62% | 86% | 38% | 10% | 5% | 16/16 | 0 | 14 | 12 | 1.749 |
| api-deepseek-4.1-flash | 0.7 | hard | 36% | 90% | 64% | 3% | 8% | 24/24 | 0 | 13 | 22 | 1.616 |
| api-deepseek-4.1-flash | 1 | core | 46% | 91% | 54% | 6% | 3% | 18/18 | 0 | 17 | 11 | 1.713 |
| api-deepseek-4.1-flash | 1 | hard | 58% | 92% | 42% | 3% | 5% | 16/16 | 0 | 11 | 13 | 1.724 |
| api-glm-5.3-flash | 0.2 | core | 63% | 87% | 37% | 8% | 5% | 14/14 | 0 | 10 | 10 | 2.388 |
| api-glm-5.3-flash | 0.2 | hard | 44% | 82% | 56% | 0% | 18% | 18/19 | 0 | 9 | 17 | 1.723 |
| api-glm-5.3-flash | 0.7 | core | 60% | 80% | 40% | 11% | 9% | 14/15 | 0 | 11 | 10 | 5.953 |
| api-glm-5.3-flash | 0.7 | hard | 33% | 79% | 67% | 6% | 15% | 25/26 | 0 | 10 | 25 | 1.865 |
| api-glm-5.3-flash | 1 | core | 53% | 82% | 47% | 6% | 12% | 17/17 | 0 | 12 | 12 | 1.652 |
| api-glm-5.3-flash | 1 | hard | 39% | 93% | 61% | 2% | 5% | 28/28 | 0 | 13 | 26 | 1.660 |
| api-muse-glimmer-30b | 0.2 | core | 57% | 100% | 42% | 0% | 0% | 18/18 | 0 | 18 | 12 | 1.984 |
| api-muse-glimmer-30b | 0.2 | hard | 49% | 85% | 51% | 7% | 7% | 25/25 | 0 | 12 | 25 | 1.670 |
| api-muse-glimmer-30b | 0.7 | core | 60% | 93% | 40% | 2% | 5% | 19/19 | 0 | 14 | 14 | 1.666 |
| api-muse-glimmer-30b | 0.7 | hard | 41% | 86% | 59% | 0% | 14% | 21/21 | 0 | 12 | 19 | 1.589 |
| api-muse-glimmer-30b | 1 | core | 62% | 98% | 38% | 0% | 2% | 14/14 | 0 | 11 | 11 | 1.942 |
| api-muse-glimmer-30b | 1 | hard | 51% | 90% | 49% | 5% | 5% | 19/19 | 0 | 10 | 18 | 1.690 |
