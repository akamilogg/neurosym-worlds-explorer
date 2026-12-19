#!/bin/bash
set -e
cd /mnt/d/AntigravityWorkspace/neurosym-worlds-explorer/runs
O=$PWD/v3-mole-select
bash _msel.sh --phase harvest 2>&1 | grep -v "INFO\|WARNING\|it/s\]" > $O/harvest.log
[ -f $O/tensors.pt ] || bash _msel.sh --phase tensors 2>&1 | grep -v "INFO\|WARNING" > $O/tensors.log
[ -d $O/select.colony ] || bash _msel.sh --phase evolve 2>&1 | grep -v "INFO\|WARNING" > $O/evolve.log
bash _msel.sh --phase eval 2>&1 | grep -v "INFO\|WARNING\|it/s\]" > $O/eval.log
bash _msel.sh --phase report > $O/report.txt 2>&1
