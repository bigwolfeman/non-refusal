# Shared helpers for DGX Spark job scripts. Source it after `cd` to the repo root and after
# setting LOG (the job's log dir; its `status` file is the one watchers read).
#
# The Spark is shared with other sessions. On 2026-12-13 and 2026-12-14 their jobs (a training run,
# a parallel LTO link) filled the 121 GiB of unified memory mid-run, and the OOM killer took the
# whole user slice with SIGKILL, so no ERR trap fired. Every job therefore resumes from saved
# files, and calls wait_ready before each model load, not only at start.

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }

avail_gib() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }

gpu_busy() { [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ') ]]; }

# wait_ready [min_gib]: block until no process holds the GPU and min_gib GiB of memory is free.
wait_ready() {
  local min=${1:-40}
  gpu_busy || (( $(avail_gib) < min )) || return 0
  log "waiting: GPU [$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')] $(avail_gib) GiB available, need $min"
  while gpu_busy || (( $(avail_gib) < min )); do sleep 60; done
}
