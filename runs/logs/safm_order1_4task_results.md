# Run 104: SAFM on the first 4 tasks of the paper's Order 1 (seed 777)

E2ENLG -> RNNLG_rest -> RNNLG_hotel -> SGD_hotel_nlg. Tasks 1-3 reuse run 101's trained models (identical
settings); only SGD_hotel_nlg was trained here. BLEU (sacreBLEU, lower-cased).

Sources: rows 1-3 and the zero-shot column from safm_order1_4task_test_attempt3.log (they equal run 101's);
the last row from safm_order1_4task_test_lastrow.log (run in a separate process, because the tester ran out
of Windows commit memory after 16 evaluations).

| Model after | E2E | Rest. | Hotel | SGD hotel |
|---|---|---|---|---|
| E2E | 22.08 | *4.96* | | |
| Rest. | 24.18 | 82.06 | *66.10* | |
| Hotel | 24.41 | 83.33 | 84.28 | *10.64* |
| SGD hotel | 23.37 | 83.40 | 87.14 | 22.14 |

Italic: zero-shot score on the next task.

- AVE 54.01, BWT +1.83, FWT 27.23
- 15 layer-adapters (2,236,320 adapter parameters); new per task 6/5/3/1
- SGD_hotel path: new adapter in layer 5 (the layer the run script forces to be unshared), reuses E2E's
  adapter 1 in layer 6, empty in the other 10 layers.
