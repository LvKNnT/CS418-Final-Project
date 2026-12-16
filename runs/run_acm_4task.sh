#!/bin/bash
# ACM-style baseline on the same 4-task sequence, seed and hyperparameters as run_safm_4task.sh.
# Usage: bash runs/run_acm_4task.sh [train|test]   (default: both)
#
# This reuses the SAFM code with SAFM's two additions switched off, which leaves ACM's method
# (per-layer choice between reusing an old adapter or adding a new one, plus pseudo-replay):
#   - no empty-adapter option: --cm_mu -20 gives the empty choice a softmax weight of ~2e-9, so it is
#     never selected (a value like -1e4 would make the weight exactly 0 and the entropy loss NaN);
#   - no forced new adapter at layer 4 (no --cm_unshared_adapter_layer_list);
#   - no layer-wise loss (no --cm_kl_v_flag).
# It is not the official ACM code base; describe it as "ACM (our re-implementation in the SAFM code)".
#
# Resumable: re-run this script after a stop/crash to continue from the last finished epoch.
# To pause cleanly, create runs/models/gpt2/lll/102_e2enlg_rnnlg.rest_rnnlg.hotel_rnnlg.laptop_0.2_777/PAUSE.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models"
LOGS="$R/runs/logs"
ID=102
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop"
mkdir -p "$MODELS" "$LOGS"
cd "$R/SAFM/SAFM"

if [ "$1" != "test" ]; then
  "$PY" train_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --cm_lamol_flag --gen_lm_sample_percentage 0.2 \
    --cm_mu -20 --mix_ini 0.08 \
    --z_max_batch_size 8 --cm_test_batch_size 8 \
    --whole_mix_step 6 --warm_mix_step 3 \
    --tasks $TASKS \
    --z_train_epochs 12 12 12 12 \
    --z_train_lrs 1.75e-4 1.75e-4 1.75e-4 1.75e-4 \
    --fit_epoch 0 --random_replay_batch --clear_model \
    --lamaml --entropy_coe 0.01 --fp32 --adam_epsilon 1e-6 --learning_rate 1.75e-4 \
    --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    --cm_epoch_ckpt --cm_auto_resume \
    >> "$LOGS/acm_4task_train.log" 2>&1
  rc=$?
  if [ $rc -eq 75 ]; then echo "Paused (PAUSE file). Delete it and re-run to continue."; exit 75; fi
  [ $rc -ne 0 ] && { echo "Training failed (exit $rc), see $LOGS/acm_4task_train.log"; exit $rc; }
fi

if [ "$1" != "train" ]; then
  # First task is excluded from --cm_test_tasks: the repo's FWT/BWT code divides by zero on it.
  "$PY" test_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 --cm_fwt_dwt_flag --cm_bleu_for_nlg \
    --cm_test_batch_size 8 \
    --cm_test_tasks rnnlg.rest rnnlg.hotel rnnlg.laptop --tasks $TASKS \
    --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/acm_4task_test.log" 2>&1
  echo "Done. Results: $LOGS/acm_4task_test.log"
fi
