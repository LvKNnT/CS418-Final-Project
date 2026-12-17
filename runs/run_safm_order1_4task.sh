#!/bin/bash
# SAFM on the exact first 4 tasks of the paper's Order 1 (similar scenario):
#   E2ENLG -> RNNLG_rest -> RNNLG_hotel -> SGD_hotel_nlg
# Same hyperparameters as run_safm_4task.sh (run 101), which differs only in its 4th task (RNNLG_laptop).
# Usage: bash runs/run_safm_order1_4task.sh [train|test]   (default: both)
#
# Data: SGD_hotel_nlg is not in the L2KD release. Build it first (1997/243/597 examples, the sizes in
# SAFM/SAFM/data_attrs.json) from the raw SGD data with ToDCL's preprocessing:
#   .conda-safm/python.exe -I runs/make_sgd_nlg.py data/sources/dstc8-schema-guided-dialogue data/l2kd_data/nlg_data
#
# Tasks 1-3 are identical to run 101 (same tasks, order, seed and settings), so instead of retraining them
# this script copies run 101's finished task folders and auto-resume starts at SGD_hotel's decision stage.
# Resumable and pausable like run 101 (PAUSE file in the run folder).
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models"
LOGS="$R/runs/logs"
ID=104
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel SGD.hotel.nlg"
RUN="$MODELS/gpt2/lll/${ID}_e2enlg_rnnlg.rest_rnnlg.hotel_SGD.hotel.nlg_0.2_${SEED}"
SRC="$MODELS/gpt2/lll/101_e2enlg_rnnlg.rest_rnnlg.hotel_rnnlg.laptop_0.2_${SEED}"
mkdir -p "$RUN" "$LOGS"
for t in NULL_task e2enlg rnnlg.rest rnnlg.hotel; do
  [ -e "$RUN/$t" ] || cp -r "$SRC/$t" "$RUN/$t" || exit 1
done
cd "$R/SAFM/SAFM"

if [ "$1" != "test" ]; then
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
    >> "$LOGS/safm_order1_4task_train.log" 2>&1
  rc=$?
  if [ $rc -eq 75 ]; then echo "Paused (PAUSE file). Delete it and re-run to continue."; exit 75; fi
  [ $rc -ne 0 ] && { echo "Training failed (exit $rc), see $LOGS/safm_order1_4task_train.log"; exit $rc; }
fi

if [ "$1" != "train" ]; then
  # First task is excluded from --cm_test_tasks: the repo's FWT/BWT code divides by zero on it.
  "$PY" test_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 --cm_fwt_dwt_flag --cm_bleu_for_nlg \
    --cm_test_batch_size 8 \
    --cm_test_tasks rnnlg.rest rnnlg.hotel SGD.hotel.nlg --tasks $TASKS \
    --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/safm_order1_4task_test.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "Testing failed (exit $rc), see $LOGS/safm_order1_4task_test.log"; exit $rc; }
  echo "Done. Results: $LOGS/safm_order1_4task_test.log and $RUN/testing_result/"
fi
