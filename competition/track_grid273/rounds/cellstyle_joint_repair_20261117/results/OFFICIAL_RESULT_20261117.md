# Grid273 official feedback — 2026-11-17

The submitted low-flow trial has now been scored by the competition website. The exact parent was also scored, so this comparison uses official feedback for both files.

| Metric | Native Causal parent | GPU low-flow trial | Relative change |
|---|---:|---:|---:|
| MAE | 128564.3098 | 128586.5428 | up 0.017293% |
| RMSE | 554265.8582 | 554269.1905 | up 0.000601% |
| MAPE | 501.9669 | 422.4361 | down 15.843834% |
| Masked MAPE >=1e4 | 48.9127 | 49.4408 | up 1.079679% |
| Masked MAPE >=1e5 | 41.5168 | 41.5301 | up 0.032035% |

The mean of the five equal-weight relative gains is **2.942845%**. This is the declared custom comparison, not an official overall score. Only MAPE improves; the other four metrics worsen. This confirms a bounded-cost MAPE/average-risk tradeoff, not an all-five improvement or proof of beating all prior submissions.

MAPE changes by -79.5308 percentage points. Masked>=1e4 changes by 0.5281 percentage points. Do not confuse these absolute changes with the relative percentages in the table.

Initial archive and release assets remain frozen as training-time records. This feedback is a later update. No final competition submission was selected by the agent.
