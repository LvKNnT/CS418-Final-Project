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

- BLEU matrix, AVE, BWT and FWT: `runs/logs/safm_4task_test.log`, `runs/logs/acm_4task_test.log`, and `testing_result/rst.json` in runs 101 (SAFM) and 102 (ACM).
- Parameter counts: adapter tensors in each run's `rnnlg.laptop/model-finish`. Each layer adapter has 149,088 parameters; SAFM has 20 and ACM has 24.
- Slot-missing rates and examples: `runs/analyze_predictions.py`, which reads the predictions written by `runs/run_case_study.sh`.

## Still to fill in

- Group number, member names and emails (author block).
- The Google Drive link (Section 9).
