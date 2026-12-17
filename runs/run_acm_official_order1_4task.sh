#!/bin/bash
# Official ACM code on the exact first 4 tasks of the paper's Order 1:
#   E2ENLG -> RNNLG_rest -> RNNLG_hotel -> SGD_hotel_nlg
# Same settings as run_acm_official_4task.sh (run 103), which differs only in its 4th task (RNNLG_laptop).
# Usage: bash runs/run_acm_official_order1_4task.sh [train|test]   (default: both)
#
# Needs data/l2kd_data/nlg_data/SGD-['sgd_hotels']-NLG-*.json (see runs/make_sgd_nlg.py) and the SGD.hotel.nlg
# entries we added to ACM/settings_myadaptor.py and ACM/data_attrs.json.
#
# Tasks 1-3 are identical to run 103, so this copies run 103's trained task folders and uses the authors'
# recover-from-task option (--z_debug --z_debug_tsk_num 3): it loads the after-hotel model and starts at
# SGD_hotel's decision stage. NOT resumable within task 4: if it dies, delete the SGD.hotel.nlg folder and rerun.
# Testing covers only the final model (--task_test 4); rows 1-3 of the BLEU matrix are run 103's.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
DATA="$R/data/l2kd_data"
MODELS="$R/runs/models_acm_official"
LOGS="$R/runs/logs"
ID=105
SEED=777
TASKS="e2enlg rnnlg.rest rnnlg.hotel SGD.hotel.nlg"
RUN="$MODELS/gpt2/lll/${ID}_e2enlg_rnnlg.rest_rnnlg.hotel_SGD.hotel.nlg_0.2_${SEED}"
SRC="$MODELS/gpt2/lll/103_e2enlg_rnnlg.rest_rnnlg.hotel_rnnlg.laptop_0.2_${SEED}"
mkdir -p "$RUN" "$LOGS"
for t in e2enlg rnnlg.rest rnnlg.hotel; do
  [ -e "$RUN/$t" ] || cp -r "$SRC/$t" "$RUN/$t" || exit 1
done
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
    --z_debug --z_debug_tsk_num 3 \
    > "$LOGS/acm_official_order1_4task_train.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "Training failed (exit $rc), see $LOGS/acm_official_order1_4task_train.log"; exit $rc; }
fi

if [ "$1" != "train" ]; then
  "$PY" test_myadaptor.py --data_dir "$DATA" --model_dir_root "$MODELS" \
    --id $ID --gen_lm_sample_percentage 0.2 --task_test 4 \
    --tasks $TASKS --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed $SEED --n_workers 1 \
    > "$LOGS/acm_official_order1_4task_test.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "Testing failed (exit $rc), see $LOGS/acm_official_order1_4task_test.log"; exit $rc; }
  echo "Done. Results: $LOGS/acm_official_order1_4task_test.log and $RUN/SGD.hotel.nlg/metrics.json"
fi
