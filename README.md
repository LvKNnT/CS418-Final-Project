# CS418 Final Project, topic LM46: Sparse Adapter Fusion (SAFM)

This project replicates SAFM (Zeng et al., EACL 2026) on a 4-task continual data-to-text sequence (E2E → RNNLG restaurant → hotel → laptop) with GPT-2, and compares it with ACM (Zhang et al., ACL 2022).

## Layout

| Path | What |
|---|---|
| `SAFM/` | The authors' SAFM code ([OzymandiasChen/SAFM](https://github.com/OzymandiasChen/SAFM) @ `28156c9`) with our changes in `SAFM/SAFM/` (listed below) |
| `ACM/` | The official ACM code ([SALT-NLP/Adaptive-Compositional-Modules](https://github.com/SALT-NLP/Adaptive-Compositional-Modules) @ `357aa2d`) with two Windows patches |
| `runs/` | Run scripts, training/test logs, and small result files (`rst.json`, `metrics.json`, `adapter_list.npy`, predictions) |
| `latex/` | Report draft (ACL short paper); see `latex/README.md` |
| `present/` | Presentation plan |
| `smoke_test/` | Tiny synthetic data and scripts for quick checks (including the checkpoint/resume test) |

Not in the repo: model weights, the dataset, and the conda env.

## Setup

1. Create the conda env (Python 3.9, PyTorch 2.2 + CUDA 11.8) as `.conda-safm/` in the project root. The `SAFM/` requirements also cover `ACM/`.
2. Download the preprocessed L2KD/LAMOL data into `data/l2kd_data/`. The files used are `{e2enlg,rnnlg.rest,rnnlg.hotel,rnnlg.laptop}_to_squad-{train,test}-v2.0.json`.

## Runs

| ID | Script | Method |
|---|---|---|
| 101 | `runs/run_safm_4task.sh` | SAFM (authors' code) |
| 102 | `runs/run_acm_4task.sh` | ACM re-implemented inside the SAFM code (SAFM with the empty adapter and the layer-wise loss off) |
| 103 | `runs/run_acm_official_4task.sh` | ACM with the official code |
| 104 | `runs/run_safm_order1_4task.sh` | SAFM on the exact first 4 tasks of the paper's Order 1 (4th task SGD_hotel_nlg, built with `runs/make_sgd_nlg.py`); reuses run 101's first 3 tasks |
| 105 | `runs/run_acm_official_order1_4task.sh` | Official ACM on the same Order 1 prefix; reuses run 103's first 3 tasks |

Results (seed 777, BLEU after the 4th task):

| Run | AVE | BWT | Layer adapters | Adapter params |
|---|---|---|---|---|
| 101 SAFM | 68.11 | +0.75 | 20 | 2.98M |
| 102 ACM-re | 69.19 | +2.27 | 24 | 3.58M |
| 103 ACM (official) | 68.95 | +2.87 | 14 | 2.09M |
| 104 SAFM, Order 1 prefix | 54.01 | +1.83 | 15 | 2.24M |
| 105 ACM (official), Order 1 prefix | 54.09 | +0.18 | 12 | 1.79M |

Run 103 took about 13.5 hours and is not resumable. Its tester writes `metrics.json` and `qa_<task>_15.csv` (predictions) into each task folder under `runs/models_acm_official/`.

Runs 101 and 102 can be resumed: run the same script again after a crash, or create the `PAUSE` file named in the script to stop cleanly after the current epoch.

## Our changes to the SAFM code

- `utils_myadaptor.py`: 0 data-loader workers on Windows.
- `train_myadaptor.py`:
  - Fix: `--cm_continue_from_task` skipped the decision stage of every later task; it now skips only the first.
  - Per-epoch checkpoints with exact resume (`--cm_epoch_ckpt --cm_auto_resume`), implemented in the new file `cm_ckpt.py`.
- `settings_myadaptor.py`: the two new flags.

## Our changes to the ACM code

- `utils_myadaptor.py`: 0 data-loader workers on Windows.
- `mytransformers/dependency_versions_check.py`: drop the `tokenizers` version check, whose pin string newer `packaging` rejects (the SAFM authors made the same change).
- `settings_myadaptor.py`:
  - Use GPU 0 directly; the original only accepted a GPU with under 5% memory in use, which fails on a desktop GPU.
  - Fixed token budget per batch (28,437), the value the SAFM code hard-codes. The original derives it from GPU memory.
- `test_myadaptor.py`: score NLG tasks with BLEU instead of ROUGE, as SAFM does; ROUGE needs the Perl ROUGE-1.5.5 toolkit. Training is unchanged.
- `metrics.py`: the `pyrouge` import is optional.
- The code loads GPT-2 from `ACM/PModel` (not in the repo). To create it, run inside `ACM/`:
  `../.conda-safm/python.exe -c "from mytransformers import GPT2LMHeadModel as M; M.from_pretrained('gpt2').save_pretrained('PModel')"`
