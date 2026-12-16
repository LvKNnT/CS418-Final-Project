#!/bin/bash
# Smoke test of the official ACM code (ACM/) on the 2 tiny synthetic tasks: train, then test.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
cd "$R/ACM"
"$PY" train_myadaptor.py --data_dir "$R/smoke_test/data" --model_dir_root "$R/smoke_test/models_acm" \
 --id 40 --gen_lm_sample_percentage 0.02 --mix_ini 0.15 --entropy_coe 0.01 \
 --z_max_batch_size 4 --whole_mix_step 2 --warm_mix_step 1 \
 --tasks e2enlg rnnlg.rest --z_train_epochs 1 1 --z_train_lrs 1.75e-4 1.75e-4 \
 --fit_epoch 0 --random_replay_batch --clear_model --lamaml --fp32 --adam_epsilon 1e-6 --learning_rate 1.75e-4 \
 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed 777 --n_workers 1 || exit 1
"$PY" test_myadaptor.py --data_dir "$R/smoke_test/data" --model_dir_root "$R/smoke_test/models_acm" \
 --id 40 --gen_lm_sample_percentage 0.02 --task_test 1 2 \
 --tasks e2enlg rnnlg.rest --seq_train_type lll --model_name gpt2 --add_task_tokens --seed 777 --n_workers 1 --fp32
