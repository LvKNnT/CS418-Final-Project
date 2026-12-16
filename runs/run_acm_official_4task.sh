#!/bin/bash
# ACM with the OFFICIAL code (github.com/SALT-NLP/Adaptive-Compositional-Modules, cloned into ACM/),
# on the same 4-task sequence, seed and training budget as run_safm_4task.sh / run_acm_4task.sh.
# Usage: bash runs/run_acm_official_4task.sh [train|test]   (default: both)
#
# Settings shared with our SAFM run: seed 777, lr 1.75e-4, batch 8, 12 tuning epochs per task,
# decision stage 6 epochs (3 warm-up), pseudo-replay 0.2, entropy_coe 0.01.
# ACM-specific: --mix_ini 0.15, the authors' recommended value for similar sequences (LAMOL_myadaptor.sh).
# Local patches to ACM/ (see `git --git-dir=.upstream/ACM.git --work-tree=ACM diff`):
#   - Windows: 0 data-loader workers; skip the broken `tokenizers` version check (same fix as the SAFM code);
#     use GPU 0 even though the display uses some of its memory.
#   - Batching: fixed token budget 28437 per batch, the value the SAFM code hard-codes (ACM derives it from GPU memory).
#   - Evaluation: BLEU for NLG tasks instead of ROUGE (as SAFM does; ROUGE needs Perl ROUGE-1.5.5). Training unchanged.
#   - pyrouge import made optional.
# Needs GPT-2 exported to ACM/PModel (the code loads it from there):
#   cd ACM && ../.conda-safm/python.exe -c "from mytransformers import GPT2LMHeadModel as M; M.from_pretrained('gpt2').save_pretrained('PModel')"
#
# NOT resumable: the official code has no per-epoch checkpoints. If the run dies, delete the run folder
# and start again.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models_acm_official"
LOGS="$R/runs/logs"
ID=103
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop"
mkdir -p "$MODELS" "$LOGS"
cd "$R/ACM"

if [ "$1" != "test" ]; then
  "$PY" train_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 \
    --mix_ini 0.15 --entropy_coe 0.01 \
    --z_max_batch_size 8 \
    --whole_mix_step 6 --warm_mix_step 3 \
    --tasks $TASKS \
    --z_train_epochs 12 12 12 12 \
    --z_train_lrs 1.75e-4 1.75e-4 1.75e-4 1.75e-4 \
    --fit_epoch 0 --random_replay_batch --clear_model \
    --lamaml --fp32 --adam_epsilon 1e-6 --learning_rate 1.75e-4 \
    --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/acm_official_4task_train.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "Training failed (exit $rc), see $LOGS/acm_official_4task_train.log"; exit $rc; }
fi

if [ "$1" != "train" ]; then
  # Evaluates the model after each task on every task seen so far (lower triangle of the BLEU matrix).
  "$PY" test_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 --task_test 1 2 3 4 \
    --tasks $TASKS --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/acm_official_4task_test.log" 2>&1
  echo "Done. Results: $LOGS/acm_official_4task_test.log and metrics.json in each task folder under $MODELS"
fi
