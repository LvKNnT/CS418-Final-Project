#!/bin/bash
# SAFM smoke test: 2 synthetic NLG tasks, tiny epochs. Run from anywhere.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
cd "$R/SAFM/SAFM"
"$PY" train_myadaptor.py --data_dir "$R/smoke_test/data" --model_dir_root "$R/smoke_test/models" \
 --id 1 --cm_lamol_flag --gen_lm_sample_percentage 0.02 --cm_mu 0.11 --mix_ini 0.08 --cm_unshared_adapter_layer_list 4 \
 --z_max_batch_size 4 --cm_test_batch_size 4 --whole_mix_step 2 --warm_mix_step 1 \
 --tasks e2enlg rnnlg.rest --z_train_epochs 1 1 --z_train_lrs 1.75e-4 1.75e-4 \
 --fit_epoch 0 --random_replay_batch --clear_model --lamaml --entropy_coe 0.01 --fp32 --adam_epsilon 1e-6 --learning_rate 1.75e-4 \
 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed 777 --n_workers 1 \
 --cm_kl_v_flag --cm_v_kl_lambda 0.4 "$@"
