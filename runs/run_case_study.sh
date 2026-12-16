#!/bin/bash
# Dump the final (after-laptop) model's test predictions for each task, for SAFM (101) and ACM (102).
# Writes qa_<task>_1.csv (columns y,pred) into each run's rnnlg.laptop/ folder.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
PY="$R/.conda-safm/python.exe"
cd "$R/SAFM/SAFM"
for ID in 101 102; do
  "$PY" test_myadaptor.py --data_dir "$R/data/l2kd_data" --model_dir_root "$R/runs/models" \
    --id $ID --gen_lm_sample_percentage 0.2 --cm_test_batch_size 8 \
    --cm_case_study_flag --cm_case_study_test_task e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop \
    --tasks e2enlg rnnlg.rest rnnlg.hotel rnnlg.laptop \
    --fp32 --seq_train_type lll --model_name gpt2 --add_task_tokens --seed 777 --n_workers 1 \
    > "$R/runs/logs/case_study_$ID.log" 2>&1 || { echo "case study $ID failed"; exit 1; }
done
echo DONE
