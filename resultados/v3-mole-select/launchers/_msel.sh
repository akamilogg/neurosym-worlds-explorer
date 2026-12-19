#!/bin/bash
# usage: _msel.sh <args of v3_mole_colony_select.py>; runs on the clean copy of 6d0aa97
set -e
R=/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer
cp $R/lib/python/colony_world/tools/{v3_mole_colony_select,v3_rem_stacked,v3_fresh_eval}.py ~/e1_repro_code/lib/python/colony_world/tools/
cd ~/e1_repro_code
PYTHONPATH=lib/python ~/.venv-colony-vllm/bin/python -u -m colony_world.tools.v3_mole_colony_select --runs-dir $R/runs "$@"
