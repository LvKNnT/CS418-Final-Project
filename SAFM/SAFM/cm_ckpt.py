"""Per-epoch checkpointing for SAFM training (added for this project; not in the upstream repo).

With --cm_epoch_ckpt, the decision (Mix) and tuning (Transfer) stages save
`<task model dir>/ckpt-<stage>.pt` after every epoch: model, optimizer, LR scheduler,
all RNG states and (for tuning) the pseudo-replay samples. Re-running the same command
with --cm_auto_resume picks up from the last finished epoch of the last unfinished stage.

Stage completion is recorded by marker files `stage-mix.done` / `stage-transfer.done`
written next to model-finish. Creating a file named PAUSE in --model_dir_root makes
training stop cleanly after the current epoch's checkpoint (exit code PAUSE_EXIT_CODE).
"""
import os
import random

import numpy as np
import torch

PAUSE_EXIT_CODE = 75
DONE_MARKER = "stage-{}.done"


def ckpt_path(model_dir, stage):
    return os.path.join(model_dir, "ckpt-{}.pt".format(stage))


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_epoch_ckpt(model_dir, stage, epochs_done, model, optimizer, scheduler, tot_n_steps, extra=None):
    """Atomically write the state after `epochs_done` finished epochs."""
    state = {
        "stage": stage,
        "epochs_done": epochs_done,
        "tot_n_steps": tot_n_steps,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": rng_state(),
        "extra": extra,
    }
    path = ckpt_path(model_dir, stage)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # never leaves a half-written checkpoint behind


def load_epoch_ckpt(model_dir, stage):
    path = ckpt_path(model_dir, stage)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu")


def restore_epoch_ckpt(ckpt, model, optimizer, scheduler):
    """Load model/optimizer/scheduler/RNG from `ckpt`; returns (start_epoch, tot_n_steps)."""
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    set_rng_state(ckpt["rng"])
    return ckpt["epochs_done"], ckpt["tot_n_steps"]


def finish_stage(model_dir, stage):
    """Mark the stage done (call after model-finish is saved) and drop its epoch checkpoint."""
    open(os.path.join(model_dir, DONE_MARKER.format(stage)), "w").close()
    path = ckpt_path(model_dir, stage)
    if os.path.exists(path):
        os.remove(path)


def stage_done(model_dir, stage):
    return os.path.exists(os.path.join(model_dir, DONE_MARKER.format(stage)))


def pause_requested(model_dir_root):
    return os.path.exists(os.path.join(model_dir_root, "PAUSE"))
