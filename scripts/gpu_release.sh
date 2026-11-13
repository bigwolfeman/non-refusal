#!/usr/bin/env bash
# Hard stop: give the GPU back now. Safe to run any time; resume with
#   rm -f ignored/STOP ignored/DEADLINE && scripts/run_experiment.sh
cd "$(dirname "$0")/.."
source scripts/lib.sh
touch "$STOP_FILE"
pkill -TERM -f "scripts/(run_experiment|eval_reference|eval_adapter)\.sh" || true   # drivers first: nothing new starts
pkill -TERM -f "python -m nonrefusal\." || true
for _ in $(seq 30); do pgrep -f "python -m nonrefusal\." >/dev/null || break; sleep 2; done
pkill -KILL -f "python -m nonrefusal\." || true
say "GPU RELEASED (gpu_release.sh); in-flight step discarded, finished steps kept"
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader | tee -a "$STATUS"
