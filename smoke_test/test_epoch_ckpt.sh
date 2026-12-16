#!/bin/bash
# Checks per-epoch checkpointing: one uninterrupted run (id 10) vs. a run stopped after
# every single epoch via the PAUSE file and resumed with --cm_auto_resume (id 11).
# Both should end with the same per-epoch losses and the same final weights.
R="E:/APCS/sem7/[CS418] Introduction to Natural Language Processing/Final_Project"
S="$R/smoke_test"
PY="$R/.conda-safm/python.exe"
EP="--whole_mix_step 3 --warm_mix_step 1 --z_train_epochs 2 2 --cm_epoch_ckpt"
mkdir -p "$S/logs"

echo "== straight run (id 10)"
bash "$S/run_smoke_train.sh" --id 10 $EP > "$S/logs/ckpt_straight.log" 2>&1 || { echo "straight run failed"; exit 1; }

echo "== paused/resumed run (id 11)"
ROOT11="$S/models/gpt2/lll/11_e2enlg_rnnlg.rest_0.02_777"
mkdir -p "$ROOT11"; touch "$ROOT11/PAUSE"
for i in $(seq 1 20); do
  bash "$S/run_smoke_train.sh" --id 11 $EP --cm_auto_resume >> "$S/logs/ckpt_paused.log" 2>&1
  rc=$?
  echo "launch $i exit $rc"
  [ $rc -eq 0 ] && break
  [ $rc -ne 75 ] && { echo "paused run failed"; exit 1; }
done
rm -f "$ROOT11/PAUSE"

echo "== compare"
grep -hE "epoch [0-9]+/[0-9]+ done" "$S/models/gpt2/lll/10_e2enlg_rnnlg.rest_0.02_777/log_train.txt" | sed 's/.* - __main__ - //' > "$S/logs/ckpt_straight_epochs.txt"
grep -hE "epoch [0-9]+/[0-9]+ done" "$ROOT11/log_train.txt" | sed 's/.* - __main__ - //' > "$S/logs/ckpt_paused_epochs.txt"
diff "$S/logs/ckpt_straight_epochs.txt" "$S/logs/ckpt_paused_epochs.txt" && echo "epoch losses identical"
"$PY" -I -c "
import torch, sys
for t in ['e2enlg', 'rnnlg.rest']:
    a = torch.load(sys.argv[1] + '/' + t + '/model-finish', map_location='cpu')
    b = torch.load(sys.argv[2] + '/' + t + '/model-finish', map_location='cpu')
    assert a.keys() == b.keys()
    print(t, 'max |diff| over weights:', max((a[k].float() - b[k].float()).abs().max().item() for k in a))
" "$S/models/gpt2/lll/10_e2enlg_rnnlg.rest_0.02_777" "$ROOT11"
ls "$ROOT11"/*/ | grep -E "ckpt|done" ; ls "$ROOT11"/*/ckpt-* 2>/dev/null || echo "no leftover epoch checkpoints"
