#!/bin/bash
# SAFM on a 4-task "similar" NLG sequence (subset of the paper's Order 1), paper hyperparameters.
# Usage: bash runs/run_safm_4task.sh [train|test]   (default: both)
#
# Training is resumable: a checkpoint is saved after every epoch (--cm_epoch_ckpt), and re-running
# this script continues from the last finished epoch (--cm_auto_resume); finished stages are skipped.
# To pause cleanly: create the file  runs/models/gpt2/lll/<ID>_<tasks>_0.2_<SEED>/PAUSE  and training
# stops after the current epoch (exit 75). Delete the file, then re-run this script to continue.
# Killing the process or a shutdown also works; you lose only the unfinished epoch.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models"
LOGS="$R/runs/logs"
ID=101
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop"
mkdir -p "$MODELS" "$LOGS"
cd "$R/SAFM/SAFM"

if [ "$1" != "test" ]; then
  # Paper Sec 4.3: lr 1.75e-4, batch 8, decision stage 6 epochs (3 warmup), tuning 12 epochs,
  # sparse factor alpha=0.11 (cm_mu), reuse factor beta=0.08 (mix_ini), pseudo-replay 0.2,
  # layer-wise loss weight 0.4 for the similar scenario. --cm_kl_v_flag enables the layer-wise loss
  # (the repo's scripts/run.sh omits it). No search at layer index 4 (= 5th layer), as in run.sh.
  "$PY" train_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --cm_lamol_flag --gen_lm_sample_percentage 0.2 \
    --cm_mu 0.11 --mix_ini 0.08 --cm_unshared_adapter_layer_list 4 \
    --z_max_batch_size 8 --cm_test_batch_size 8 \
    --whole_mix_step 6 --warm_mix_step 3 \
    --tasks $TASKS \
    --z_train_epochs 12 12 12 12 \
    --z_train_lrs 1.75e-4 1.75e-4 1.75e-4 1.75e-4 \
    --fit_epoch 0 --random_replay_batch --clear_model \
    --lamaml --entropy_coe 0.01 --fp32 --adam_epsilon 1e-6 --learning_rate 1.75e-4 \
    --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    --cm_kl_v_flag --cm_v_kl_lambda 0.4 \
    --cm_epoch_ckpt --cm_auto_resume \
    >> "$LOGS/safm_4task_train.log" 2>&1
  rc=$?
  if [ $rc -eq 75 ]; then echo "Paused (PAUSE file). Delete it and re-run to continue."; exit 75; fi
  [ $rc -ne 0 ] && exit $rc
fi

if [ "$1" != "train" ]; then
  # First task is excluded from --cm_test_tasks: the repo's FWT/BWT code divides by zero on it.
  "$PY" test_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 --cm_fwt_dwt_flag --cm_bleu_for_nlg \
    --cm_test_batch_size 8 \
    --cm_test_tasks rnnlg.rest rnnlg.hotel rnnlg.laptop --tasks $TASKS \
    --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/safm_4task_test.log" 2>&1
fi
