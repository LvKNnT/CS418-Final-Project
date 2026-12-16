#!/bin/bash
# Resume run_safm_4task.sh (stopped 2026-12-15 08:23) from the rnnlg.laptop checkpoint saved after
# its architecture search (08:07). Only the laptop tuning stage (12 epochs) and evaluation remain.
# Usage: bash runs/resume_safm_4task.sh
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models"
LOGS="$R/runs/logs"
ID=101
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop"
cd "$R/SAFM/SAFM" || exit 1

# Same hyperparameters as run_safm_4task.sh, plus the two resume flags.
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
  --cm_continue_from_task rnnlg.laptop --cm_ct_n_skip_Mix \
  > "$LOGS/safm_4task_train_resume.log" 2>&1 || exit 1

bash "$R/runs/run_safm_4task.sh" test
