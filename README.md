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

Runs 101 and 102 can be resumed: run the same script again after a crash, or create the `PAUSE` file named in the script to stop cleanly after the current epoch.

## Our changes to the SAFM code

- `utils_myadaptor.py`: 0 data-loader workers on Windows.
- `train_myadaptor.py`:
  - Fix: `--cm_continue_from_task` skipped the decision stage of every later task; it now skips only the first.
  - Per-epoch checkpoints with exact resume (`--cm_epoch_ckpt --cm_auto_resume`), implemented in the new file `cm_ckpt.py`.
- `settings_myadaptor.py`: the two new flags.

## Our changes to the ACM code

- `metrics.py`: the `pyrouge` import is optional (ROUGE is only used for summarisation tasks).
- `utils_myadaptor.py`: 0 data-loader workers on Windows.
