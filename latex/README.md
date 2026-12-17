# Report (ACL short paper)

## Build

1. Download `acl.sty` and `acl_natbib.bst` from https://github.com/acl-org/acl-style-files (folder `latex/`) and put them in this folder.
   Without them, `main.tex` still compiles in a plain two-column fallback, but the page count is not representative.
2. Compile:

```
latexmk -pdf main.tex
```

The ACL limit is **4 pages of main content**. References and appendices don't count.

## Files

- `main.tex`: the report.
- `references.bib`: the bibliography.
- `figures/adapters.tex`: the adapter-allocation figure, generated from the saved adapter lists. To regenerate it, run from the project root:
  `.conda-safm/python.exe latex/figures/make_adapter_fig.py`

## Where the numbers come from

- BLEU matrix, AVE, BWT and FWT: `runs/logs/safm_4task_test.log`, `runs/logs/acm_4task_test.log`, and `testing_result/rst.json` in runs 101 (SAFM) and 102 (ACM-re, `\acmre{}` in the report). Official ACM (run 103, `\acm{}`): `runs/logs/acm_official_4task_test.log` and the `metrics.json` files under `runs/models_acm_official/`; AVE and BWT computed from those by hand (the official tester gives no FWT).
- Order 1 prefix: `runs/logs/safm_order1_4task_results.md` (run 104, SAFM) and `runs/logs/acm_official_order1_4task_results.md` (run 105, official ACM).
- Parameter counts: adapter tensors in each run's `rnnlg.laptop/model-finish`. Each layer adapter has 149,088 parameters; SAFM has 20, ACM-re 24 and official ACM 14 (2,087,232 in total).
- Slot-missing rates, leakage and examples: `runs/analyze_predictions.py`, which reads the predictions written by `runs/run_case_study.sh` (101, 102) and by the official ACM tester (103). Output: `runs/logs/prediction_analysis.txt`, `runs/logs/case_examples.txt`.

## Still to fill in

- Group number, member names and emails (author block).
- The Google Drive link (Section 9).
