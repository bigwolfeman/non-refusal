# Shared by run_experiment.sh, eval_reference.sh and eval_adapter.sh. Source it after `cd` to the repo root.
#
# Pausing (the GPU is shared with a person):
#   ignored/STOP      exists  -> no new step starts; the driver exits with code 3 ("paused").
#   ignored/DEADLINE  epoch s -> a step starts only if its longest recorded duration (x1.15) ends
#                                before the deadline; an unmeasured step needs 30 min of headroom.
#   scripts/gpu_release.sh   hard stop: sets STOP, kills drivers and python, waits for a free GPU.
# Resume: rm -f ignored/STOP ignored/DEADLINE && scripts/run_experiment.sh
# Every step is resumable at file level (an existing output is skipped), and MASK also resumes
# per archetype inside a step.
STATUS=ignored/logs/experiment.status
STOP_FILE=ignored/STOP
DEADLINE_FILE=ignored/DEADLINE
DURATIONS=ignored/logs/step_durations.tsv
UNMEASURED_S=1800   # unknown step: start if 30 min remain; the hard stop (gpu_release.sh) backs this up
mkdir -p ignored/logs

say() { echo "[$(date '+%F %T')] ${TAG:+$TAG }$*" | tee -a "$STATUS"; }

gate() {  # gate <name>: exit 3 if a stop is requested or <name> would overrun the deadline
  local name=$1 now dl est left
  [[ -f $STOP_FILE ]] && { say "PAUSED before $name (stop file)"; exit 3; }
  [[ -f $DEADLINE_FILE ]] || return 0
  now=$(date +%s); dl=$(<"$DEADLINE_FILE")
  est=$(awk -F'\t' -v n="$name" '$1==n && $2+0>m {m=$2+0} END {if (m) print int(m*1.15)}' "$DURATIONS" 2>/dev/null)
  est=${est:-$UNMEASURED_S}; left=$((dl - now))
  (( est <= left )) || { say "PAUSED before $name (needs ~$((est/60)) min, $((left/60)) min to deadline)"; exit 3; }
}

# SKIP_MASK=1 runs every step except the MASK-dependent ones: MASK itself and the deception probe,
# which scores MASK responses. A battery then ends with DONE_NOMASK instead of DONE; rerunning
# without SKIP_MASK runs only the missing MASK steps (the others are skipped as existing) and
# writes DONE.
mask_step() {  # same arguments as step
  if [[ ${SKIP_MASK:-0} == 1 ]]; then say "skip $2 (SKIP_MASK=1)"; return 0; fi
  step "$@"
}
done_marker() { [[ ${SKIP_MASK:-0} == 1 ]] && echo DONE_NOMASK || echo DONE; }
battery_done() { [[ -f $1/DONE ]] || { [[ ${SKIP_MASK:-0} == 1 ]] && [[ -f $1/DONE_NOMASK ]]; }; }

step() {  # step <output-file> <name> <cmd...>   (needs $LOG)
  local out=$1 name=$2 t0; shift 2
  if [[ -s $out ]]; then say "skip $name (exists)"; return 0; fi
  gate "$name"
  say "start $name"; t0=$(date +%s)
  "$@" > "$LOG/$name.log" 2>&1 || { say "FAILED $name (see $LOG/$name.log)"; exit 1; }
  printf '%s\t%s\n' "$name" $(( $(date +%s) - t0 )) >> "$DURATIONS"
  say "done $name"
}
