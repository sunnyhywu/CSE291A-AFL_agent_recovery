#!/usr/bin/env bash
# Held-out evaluation (A+B): clean and faulty runs on 18 unseen games never used during
# development (g003-g005 of every task type), for the base team (A) and the always-verify team
# (B), then every recovery analysis of Phase 2 from the response cache only.
#
#     experiments/heldout.sh                 # code and results in this repository
#     CODE=/path/to/frozen/worktree experiments/heldout.sh
#
# The Phase 2 held-out numbers were produced with CODE set to a worktree of the frozen
# integration commit e90119f, so that later changes could not touch them; outputs always go to
# this repository's results/. Resumable: rerun after an interruption. Needs .env
# (OPENAI_BASE_URL) and api_key.txt (never printed or committed).
set -uo pipefail
MAIN=$(cd "$(dirname "$0")/.." && pwd)
FROZEN=${CODE:-$MAIN}
RES=$MAIN/results
# One response cache for both: a frozen worktree reads and fills this repository's.
if [ "$FROZEN" != "$MAIN" ] && [ ! -e "$FROZEN/.llm_cache" ]; then
  ln -s "$MAIN/.llm_cache" "$FROZEN/.llm_cache"
fi
cd "$FROZEN"
PY=$MAIN/.venv/bin/python
TEAM=configs/llm_team.yaml
VERIFY=configs/llm_team_verify.yaml
HELD="1:3 1:4 1:5 2:3 2:4 2:5 3:3 3:4 3:5 4:3 4:4 4:5 5:3 5:4 5:5 6:3 6:4 6:5"
export ALFWORLD_DATA=$HOME/.cache/alfworld
export OPENAI_BASE_URL=$(grep '^OPENAI_BASE_URL=' $MAIN/.env | cut -d= -f2-)
export OPENAI_API_KEY_FILE=$MAIN/api_key.txt
unset LLM_CACHE_ONLY

log() { echo "=== $(date '+%m-%d %H:%M') $*"; }

# Before a rerun: delete traces an interruption left half-written, and move the traces of runs
# that ended in an error to <dir>/failed-infra/ (kept, as in Phase 1) so they are rerun.
sweep() {
  $PY - "$1" <<'PY'
import shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
moved = 0
for log in sorted(root.rglob('*.log')):
    if 'failed-infra' in log.parts:
        continue
    trace = log.with_suffix('.jsonl')
    text = log.read_text(errors='replace')
    if 'PROCESS_SECONDS' not in text:
        log.unlink(); trace.unlink(missing_ok=True); moved += 1
    elif 'SUCCESS:' not in text and 'STOPPED:' not in text:
        target = root / 'failed-infra' / log.parent.relative_to(root)
        target.mkdir(parents=True, exist_ok=True)
        for f in (log, trace):
            if f.exists():
                dest = target / f.name
                n = 1
                while dest.exists():
                    dest = target / f'{f.stem}.{n}{f.suffix}'; n += 1
                shutil.move(str(f), dest)
        moved += 1
print(moved)
PY
}

# Run a live step until it finishes without infrastructure failures (at most 3 passes).
live() {
  local dir=$1; shift
  for pass in 1 2 3; do
    log "$(basename $dir) pass $pass"
    "$@" > "$dir.pass$pass.out" 2>&1
    local failed; failed=$(sweep "$dir")
    log "$(basename $dir) pass $pass: $failed runs to redo"
    [ "$failed" = "0" ] && return 0
  done
}

mkdir -p $RES/heldout-clean $RES/heldout-faults $RES/heldout-verify-clean $RES/heldout-verify-faults

# A1, B1: clean runs of the held-out games (base team, always-verify team).
live $RES/heldout-clean $PY -m experiments.run_clean --out $RES/heldout-clean --agents $TEAM \
  --split valid_unseen --games $HELD --seeds 42 --workers 6
$PY -m experiments.summarize $RES/heldout-clean --csv $RES/heldout-clean/summary.csv
live $RES/heldout-verify-clean $PY -m experiments.run_clean --out $RES/heldout-verify-clean \
  --agents $VERIFY --split valid_unseen --games $HELD --seeds 42 --workers 6
$PY -m experiments.summarize $RES/heldout-verify-clean --csv $RES/heldout-verify-clean/summary.csv

# A2: faults at the mid position, same schedule generator and seeds as Phase 1.
live $RES/heldout-faults $PY -m experiments.run_faults --clean $RES/heldout-clean \
  --out $RES/heldout-faults --agents $TEAM --positions mid --workers 6

# B2: always-verify under the identical fault schedule.
live $RES/heldout-verify-faults $PY -m experiments.run_faults --clean $RES/heldout-verify-clean \
  --out $RES/heldout-verify-faults --agents $VERIFY \
  --schedule $RES/heldout-faults/schedule.jsonl --positions mid --workers 6

# Cached recovery analyses (no API cost; a cache miss is recorded, never sent to the API).
export LLM_CACHE_ONLY=1
R="$PY -m experiments.run_recovery --no-audit --workers 10"
F="--faults $RES/heldout-faults --clean $RES/heldout-clean"
VF="--faults $RES/heldout-verify-faults --clean $RES/heldout-verify-clean --agents $VERIFY"
D="detect-first-w0 detect-first-w4 detect-persistent-w0 detect-persistent-w4"
log "cached: identity";      $R $F --out $RES/heldout-recovery-identity --identities exact early late consumer suspects --modes cutoff invalidate --worlds reset --detected end > /dev/null 2>&1
log "cached: compensation";  $R $F --out $RES/heldout-recovery-compensation --identities exact --modes cutoff invalidate --worlds compensate auto --detected before-last > /dev/null 2>&1
log "cached: misidentified"; $R $F --out $RES/heldout-recovery-misidentified --blames fault earlier later > /dev/null 2>&1
log "cached: margin";        $R $F --out $RES/heldout-recovery-margin --modes cutoff --blames fault earlier later --margins 1 2 > /dev/null 2>&1
log "cached: at-fault";      $R $F --out $RES/heldout-recovery-at-fault --modes cutoff --worlds auto --detected at-fault > /dev/null 2>&1
log "cached: verifier alarm"; $R $F --out $RES/heldout-recovery-detected --modes cutoff --worlds auto --detected verifier --detector $RES/heldout-verify-faults --margins 0 1 2 4 > /dev/null 2>&1
log "cached: detect (verify runs)"; $R $VF --out $RES/heldout-recovery-detect --identities $D --modes cutoff invalidate --worlds reset > /dev/null 2>&1
# False detections on the clean always-verify runs.
$PY - <<PY
import json, shutil
from pathlib import Path
import sys
sys.path.insert(0, '.')
from experiments.run_recovery import CARRIED
out = Path('$RES/heldout-recovery-detect-clean'); sources = out / 'sources'
items = []
for trace in sorted(Path('$RES/heldout-verify-clean').glob('*.jsonl')):
    d = sources / trace.stem; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(trace, d / trace.name)
    items.append({'episode': trace.stem, 'trace': trace.name, **{k: '' for k in CARRIED}})
out.mkdir(parents=True, exist_ok=True)
(out / 'schedule.jsonl').write_text(''.join(json.dumps(i) + '\n' for i in items))
PY
log "cached: detect (clean runs)"; $R --faults $RES/heldout-recovery-detect-clean/sources --clean $RES/heldout-verify-clean --agents $VERIFY --out $RES/heldout-recovery-detect-clean --identities $D --modes cutoff invalidate --worlds reset > /dev/null 2>&1
log "cache misses: $(grep -l CacheMiss $RES/heldout-recovery-*/*/*.log 2>/dev/null | wc -l)"
# The development analyses on the held-out games (final report, Table 6).
cd "$MAIN" && $PY -m analysis.heldout
log "done"
