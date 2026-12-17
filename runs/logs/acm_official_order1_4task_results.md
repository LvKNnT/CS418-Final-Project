# Run 105: official ACM on the exact Order 1 prefix (E2E -> rest -> hotel -> SGD_hotel)

Tasks 1-3 are copied from run 103 (`--z_debug --z_debug_tsk_num 3`); only SGD_hotel_nlg was trained.
The test (`--task_test 4`) evaluated the final model only, so rows 1-3 of the BLEU matrix come from run 103.

## Final-model BLEU (from `SGD.hotel.nlg/metrics.json`)

| Task | Just after learning (diag) | Final | Change |
|---|---|---|---|
| E2E | 23.02 (run 103) | 24.37 | +1.35 |
| rnnlg.rest | 81.17 (run 103) | 79.92 | -1.25 |
| rnnlg.hotel | 83.66 (run 103) | 84.11 | +0.45 |
| SGD_hotel | 27.95 | 27.95 | - |

- AVE = 54.09
- BWT = +0.18 (mean over the first 3 tasks)
- FWT: not available (the official tester doesn't do zero-shot rows)

## Adapters
- The adapter list is all zeros: SGD_hotel reused E2E's adapter in all 12 layers (final reuse logits +0.07 to +0.15, starting from 0.15).
- In total there are 12 layer adapters (1.79M parameters), all trained on E2E; rest, hotel and SGD added none.

## Compared with SAFM, run 104 (same tasks, same order)

| | AVE | BWT | SGD_hotel BLEU | Layer adapters (params) |
|---|---|---|---|---|
| SAFM (run 104) | 54.01 | +1.83 | 22.14 | 15 (2.24M) |
| ACM (official, run 105) | 54.09 | +0.18 | 27.95 | 12 (1.79M) |
