#!/bin/bash
# SAFM smoke test evaluation (BLEU for NLG, plus FWT/BWT). Pass the same --id as training.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
cd "$R/SAFM/SAFM"
"$PY" test_myadaptor.py --data_dir "$R/smoke_test/data" --model_dir_root "$R/smoke_test/models" \
 --gen_lm_sample_percentage 0.02 --cm_fwt_dwt_flag --cm_bleu_for_nlg --cm_test_batch_size 4 \
 --cm_test_tasks rnnlg.rest --tasks e2enlg rnnlg.rest \
 --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed 777 --n_workers 1 "$@"
