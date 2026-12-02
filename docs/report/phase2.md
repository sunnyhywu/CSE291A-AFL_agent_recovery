# Phase 2: Selective Recovery in Multi-Agent ALFWorld (progress, 2026-12-02)

This report brings together the robustness and pre-heldout experiments on the development
games. Sections 3 and 4 describe the robustness runs. The [pre-heldout report draft](phase2_draft.md)
records the suspect-set experiments, two additional fault schedules and the full-size live
repeats. The result directories in Section 2 identify which implementation produced each table.
Section 3.8 includes recovery at both detection times for early and late faults. The held-out
evaluation covers 18 further games. [Held-out results](../../results/heldout-comparison.md).

**Headline.** Given the faulty artifact, live selective recovery won 389/389 episodes (cutoff)
and 387/389 (invalidate), with no unauthorized or irreversible actions in the recovered runs.
After detection, cutoff spends 0.48x of a clean episode, where a full restart spends 1.00x.
In three further live repeats on 49 faults, cutoff won every episode each time, at
0.50 ± 0.02x. Across fault positions (cached), the work after detection follows what is left of
the episode: 0.72x for faults at the first step, 0.21x for late ones. Without an exact identity, the LLM verifier as the detector plus cutoff recovery with a
one-step safety margin costs 1.51x a clean episode in total, against 1.68x for always-verify.
It wins 97% of episodes, against always-verify's 93%, and takes no unauthorized action
(cached model calls).

## 1. What was built

| Piece | File | What it does |
|---|---|---|
| Resume | `agent_recovery/workflow.py` (`StepState`, `resume`) | Rebuilds agent state at any recorded step and continues the episode |
| Selective reuse | `agent_recovery/recovery.py` (`SelectiveReuse`, `recover`) | Given the faulty artifact's id, rolls back to its step and reruns. A recorded output is reused when the call's inputs are identical; otherwise it is recomputed |
| Two modes | `recover(mode=...)` | `cutoff`: only calls whose inputs changed are recomputed. `invalidate`: every DAG descendant of the faulty artifact is recomputed |
| Safety margin | `recover(margin=m)` | Rolls back m steps before the given artifact and recomputes every agent output within m steps of it, so a fault named up to m steps off is still recomputed. Observations in that window are replaced by what the world showed, from the recording |
| Suspect sets | `recover()`, `agent_recovery/detection.py` | Rolls back before the earliest suspect and invalidates every suspect. A positive margin extends the window around each suspect individually. |
| Rejection triggers | `--identities detect-{first,persistent}-w{0,4}` | Uses the rejected plan and its ancestors in the always-verify trace prefix. The first and persistent rules trigger on one rejection and on exhaustion of the step's attempts, respectively. |
| Cache-only mode | `LLM_CACHE_ONLY=1` | Allows cached model responses and stops the recovery on a cache miss. |
| Audit | `recover(audit=True)` | Also recomputes each reused output and records whether it matches, the audit's own cost, and the differing output |
| World restore | `agent_recovery/world.py` (`RecordedWorld`) | Lazy: serves recorded observations until the recovered run takes a different action, then restores the real world: `reset` (reset + replay), `compensate` (inverse actions, newest first, then a fingerprint check), `auto` (compensate, else reset). Actions with no inverse (heat, cool, clean, slice, and `use`, since a lamp cannot be turned off) are reported as irreversible effects |
| Batch runner | `experiments/run_recovery.py` | Runs each recovery in its own process (resumable). `--detected` sets when the fault is detected (`end`, `before-last`, `at-fault`, `verifier`), `--blames` gives a misidentified fault, `--margins` the safety margin, and `--namespace` makes every model call live |
| Analyses | `analysis/recovery_compare.py`, `compensation.py`, `bookkeeping.py`, `misidentified.py`, `detection.py`, `variability.py`, `positions.py` | Write `results/recovery-comparison.md`, `compensation.md`, `bookkeeping.md`, `misidentified.md`, `detection.md`, `variability.md`, `positions.md` |

In §3, recovery is given the identity of the faulty artifact (taken from the trace's fault
event), as the project requirements ask, so recovery is evaluated separately from detection.
§4 removes that assumption.

## 2. Experiments

| Run | Episodes × settings | Model calls | Output |
|---|---|---|---|
| Pilot | 21 × {cutoff, invalidate} × {reset, auto} | cached | `results/recovery-pilot/` |
| Full, cached | 389 × {cutoff, invalidate} × {reset, auto} = 1,556 | cached | `results/recovery-mid/` |
| Live pilot | 21 × {cutoff, invalidate} × reset | live | `results/recovery-live-pilot/` |
| **Full, live** | 389 × {cutoff, invalidate} × reset = 778 | live, audit on | `results/recovery-live-mid/` |
| Live repeats | 49 × {cutoff, invalidate} × reset × 3 repeats = 294 | live | `results/recovery-live-repeat/` |
| Detected at the fault | 389 × cutoff × auto | cached | `results/recovery-at-fault-mid/` |
| Compensation | 389 × {cutoff, invalidate} × auto, detected before the final action = 778 | cached | `results/recovery-compensate-mid/` |
| Misidentified fault | 389 × {cutoff, invalidate} × {exact, one step early, one step late} = 2,334 | cached | `results/recovery-misidentified-mid/` |
| Safety margin | 389 × cutoff × {exact, early, late} × margin {1, 2} = 2,334 | cached | `results/recovery-margin-mid/` |
| Verifier-triggered | 389 × cutoff × auto × margin {0, 1, 2, 4} = 1,556 | cached | `results/recovery-detected-mid/` |
| Early and late positions | 773 × {cutoff, invalidate} × reset = 1,546 | cached | `results/recovery-positions/` |
| Early and late, detected at the fault | 773 × cutoff × auto | cached | `results/recovery-at-fault-positions/` |
| Compensation (pre-heldout) | 389 × {cutoff, invalidate} × {compensate, auto} = 1,556 | cache only | `results/recovery-compensation/` |
| Inexact identity | 389 × 5 identities × {cutoff, invalidate} × reset = 3,890 | cache only | `results/recovery-identity/` |
| Detection + recovery | 389 × 4 detectors × {cutoff, invalidate} on always-verify runs = 3,112 | cache only | `results/recovery-detect/` |
| False detections | 54 clean always-verify runs × 4 detectors × {cutoff, invalidate} = 432 | cache only | `results/recovery-detect-clean/` |
| Other fault schedules | {412 (seed 43), 391 (seed 44)} × {cutoff, invalidate} × reset | cache only | `results/recovery-mid-s43/`, `-s44/` |
| Live repeats | 2 × 389 × {cutoff, invalidate} × reset = 1,556 | live, no audit | `results/recovery-live-mid-r2/`, `-r3/` |

The 389 episodes are every fired seed-42 mid-position fault whose faulty run completed, the same
schedule Phase 1 used for always-verify. The cached runs check the mechanism under deterministic
model behavior. The live runs check that it holds when the model is not deterministic. The 49-fault live repeat series cost about $1. The two additional 389-fault repeats cost about
$4.50. The [position analysis](../../results/positions.md) covers 414 early, 389 mid and 359
late faults. The other schedules and full-size repeats are in the [variability analysis](../../results/recovery-variability.md).

## 3. Results with the fault identity given

### 3.1 Against the Phase 1 baselines (all 389 faults)

Tokens from the start of the faulty episode until the task is finished, relative to the clean
episode. This reproduces Phase 1's numbers for the baselines exactly.

| Method | Tokens / clean | Won | Unauthorized actions executed |
|---|---|---|---|
| No recovery | 1.29x | 378/389 | 154 |
| Always verify | 1.68x | 362/389 | 0 |
| Full restart, detected immediately | 1.46x | 18/18 * | 0 |
| Full restart, detected at end | 2.29x | 18/18 * | 154 |
| **Selective, cutoff, detected at end (live)** | **1.76x** | **389/389** | 154 |
| Selective, invalidate, detected at end (live) | 1.83x | 387/389 | 154 |
| Selective, detected at the fault (cached) | 1.02x | 389/389 | 0 |

\* Phase 1's executed live restart. With detection at the end, the faulty run's 154
unauthorized actions have already happened; the recovered runs took none. Detected at the
fault, the faulty run stops right after the faulty artifact is produced, so nothing has used it
yet. Confidence intervals and the accidental/adversarial split are in
`results/recovery-comparison.md`.

Work after detection only (live, relative to a restart's 1.00x):

| Fault stage | n | Invalidate | Cutoff |
|---|---|---|---|
| all | 389 | 0.54x | 0.48x |
| environment | 101 | 0.56x | 0.53x |
| observation | 118 | 0.56x | 0.50x |
| memory | 119 | 0.55x | 0.49x |
| planner | 51 | 0.48x | 0.26x |

The cached runs gave the same costs (cutoff 46%, invalidate 53% of a clean episode), so the
savings are not an artifact of the cache.

### 3.2 Live recovery details

| | Cutoff | Invalidate |
|---|---|---|
| Won | 389/389 | 387/389 |
| Same actions as the clean run | 337 | 330 |
| Reused calls | 2,999 | 509 |
| Median recovery time (process, incl. start-up and audit) | 23 s | 24 s |

Live cost: about 10.6M tokens, roughly $2.4. 75 of the 778 recoveries hit TritonAI timeouts or
connection errors; they were rerun, and their partial calls were served from their own cache
namespace.

### 3.3 Do reused outputs stay valid? (audit, cutoff)

Of 1,415 reused LLM outputs, 253 (18%) differed from a live recomputation:

| Difference | Count |
|---|---|
| Wording only (memory summary, planner rationale) | 153 |
| Facts (observation facts, memory beliefs) | 99 |
| Planner's chosen action | 1 |

Episodes whose reused outputs differed in facts left the clean actions about as often as those
with no differing output: 10/79 (13%) against 41/287 (14%). Divergence comes from the model's
own variability in the recomputed calls, not from reuse.

### 3.4 The two failures

Both are invalidate recoveries of game `t4-g001` ("put a hot apple in fridge"), with the fault at
step 4. Invalidate recomputed step 4, and the live planner opened the microwave instead of
going to the fridge. It then shuttled between fridge and microwave until the verifier stopped
the episode. Cutoff reused the recorded step-4 decision and won. The agents' state and the
world were restored correctly: this is the model failing the task, not recovery failing.

### 3.5 Restoring a world that cannot be reset (compensation)

The 2026-11-19 note reported that compensation almost never worked: 6 of 389 recoveries. The
cause was the measurement, not the mechanism. Compensation started after the faulty episode had
ended, and ALFWorld ignores every command after the end. Three fixes:

* compensation now starts before the episode's final action (`--detected before-last`);
* a `go to` inverse that names the agent's current location is skipped, because ALFWorld does
  not offer that command;
* `use` is now treated as irreversible, because a lamp cannot be turned off.

Rerun on the 389 faults (cutoff, `auto` world; invalidate gives the same table):

| World restoration | Accidental | Adversarial | All |
|---|---:|---:|---:|
| none needed (no action diverged before the world's current point) | 158 | 6 | 164 |
| compensated by inverse actions alone | 100 | 73 | 173 |
| fell back to reset | 29 | 23 | 52 |

* **Success rate.** Of the 225 recoveries that needed the world restored, compensation alone
  restored 173 (77%). All 389 recoveries won, and 388 took the clean run's actions.
* **Why the 52 fallbacks happened:**
  * 45: an inverse action completed the task while an irreversible effect was still in place
    (a heated apple put back in the fridge), and ALFWorld then ignored every command;
  * 6: the corrupted observation was the result of an irreversible action, so it could not be
    observed again;
  * 1: no admissible inverse for a `take`.
* **Irreversible effects.** These are reported, never hidden. In 53 compensated recoveries the
  only irreversible actions left were ones the clean run also takes. In 8, at least one was an
  action the clean run never takes, so the world differs from a clean run's.
* **Cost.** Compensation took a median of 5 environment actions and 0.9 s, against 1.4 s for
  reset and replay. A real reset costs about 20 steps of time (Phase 1, `results/restore.md`).
* **Phase 1 static estimate.** Across all positions, 260/546 action-changing faults (48%)
  had a compensable suffix. The earlier 61% included lamp use, which has no inverse.
  The [recalculated table](../../results/restore.md) gives the counts for all four classes.

The integrated code uses the robustness branch's restoration rules. Its before-last batch
restored 173/225 worlds by compensation, including 8 with an irreversible effect absent from
the clean run. The pre-heldout batch recorded 180/226. The stricter implementation falls back
to reset when a corrupted observation follows an irreversible action, and switches to the live
world at the first unexecuted action. The two tables describe the same 389 faults under their
respective implementations. [Robustness results](../../results/compensation.md) ·
[Pre-heldout results](../../results/recovery-compensation.md).

### 3.6 Precision against bookkeeping

How much each method must record, and what that buys. Data: the 389 faults, cached, detected
at the end. Precision is the share of recomputed calls whose output actually changes, meaning
the clean run's output differs from the faulty run's recorded one.

| Method | Recorded per episode | Recomputed calls | Precision (calls) | Work after detection | Bookkeeping at recovery |
|---|---:|---:|---:|---:|---:|
| Full restart | 4.6 KB (start state) | 49.9 | 25% | 1.00x | – |
| Rollback to the fault step | 56 KB (per-step checkpoints) | 25.2 | 50% | 0.54x | 1.6 ms |
| Selective, invalidate | 91 KB (outputs + call inputs) | 23.9 | 53% | 0.53x | 3.8 ms |
| Selective, cutoff | 91 KB (same records) | 17.2 | 74% | 0.46x | 3.6 ms |
| Ideal (only necessary calls) | – | 12.7 | 100% | 0.44x | – |

* **Bookkeeping is cheap.** It costs kilobytes and a few milliseconds per episode. The LLM time
  it saves is 12–15 s per episode.
* **Where the savings come from.** The step from restart to rollback buys the most. Invalidate
  is barely better than rollback, because shared memory links every step to the next, so almost
  everything after the fault is a descendant of it.
* **Cutoff's extra precision costs no extra storage.** It recomputes no fewer calls than
  necessary in any episode.
* **Its real price is that it trusts the identity it is given (§4.1).**

Timings are upper bounds from a shared 2-vCPU instance. Details: `results/bookkeeping.md`.

### 3.7 Variability across live repeats

49 of the 389 faults (7 per stage and category) were each recovered three more times with live
model calls: a fresh cache namespace per repeat, world reset, no audit. That is 294
recoveries, 4.1M tokens, about $1.

| | Cutoff | Invalidate |
|---|---:|---:|
| Won, per repeat | 49, 49, 49 of 49 | 49, 49, 48 of 49 |
| Actions = clean run, per repeat | 78%, 84%, 84% | 80%, 78%, 80% |
| Work after detection, mean ± SD over repeats | 0.50x ± 0.02 | 0.55x ± 0.02 |
| Earlier live run (§3.2), same faults | 0.50x, 49/49 won | 0.60x, 48/49 won |
| Cached, same faults | 0.50x, 49/49 won | 0.54x, 49/49 won |

* **Task success is stable.** Cutoff won every fault in every repeat. Invalidate lost one fault
  once: game `t4-g001` ("put a hot apple in fridge"), stopped after 15 steps, the same game as
  §3.4.
* **Exact actions vary.**
  * 35 of 49 faults took the clean run's actions in every repeat, 4–6 never did, and the rest
    did sometimes.
  * 73% took identical actions in all three repeats.
  * Cached recovery always reproduces the clean actions, so this is the model's own
    variability, as in §3.3.
* **Cost per fault is stable for most faults,** with a median coefficient of variation of 1%
  between repeats.
* **A few faults vary a lot.** 5 (cutoff) and 6 (invalidate) of 49 differ by more than 0.1x
  between repeats, when the live planner wandered. In `t4-g001` it took 16 actions instead of
  7, costing 1.96x.
* **The cutoff advantage is small and noisy when live.**
  * Cutoff is cheaper than invalidate in the median of every repeat (by 0.01–0.035x), and
    cheaper in 61–78% of faults.
  * The mean gap ranges from +0.00x to +0.08x, because the few outliers dominate it.
  * Live, a recomputed call can change the path's length, which can outweigh the calls cutoff
    saves. With cached calls, cutoff is never more expensive on these faults.

Details: `results/variability.md`.

### 3.8 Fault position

Phase 1 injected each fault at one of three positions in the episode: early (step 1 for 405 of
414 faults), mid, or late. A clean episode takes about 10 actions. Every fired early and late
fault whose faulty run completed was recovered with the faulty artifact given and cached model
calls, under the mid position's settings: detected at the end (world reset, both modes) and
detected at the fault (cutoff, `auto` world). The mid column is §3.1's cached runs.

| | Early | Mid | Late |
|---|---:|---:|---:|
| Faults (games) | 414 (18) | 389 (17) | 359 (16) |
| Fault step, mean | 1.0 | 5.0 | 8.5 |
| Work before the fault (share of a clean episode) | 0.14x | 0.46x | 0.75x |
| Work after detection, cutoff | 0.72x | 0.46x | 0.21x |
| Work after detection, invalidate | 0.84x | 0.53x | 0.23x |
| Work after detection, cutoff, planner faults | 0.29x | 0.26x | 0.11x |
| Whole process, detected at end: cutoff / full restart | 2.23x / 2.51x | 1.75x / 2.29x | 1.35x / 2.14x |
| Whole process, detected at the fault: cutoff / full restart | 1.02x / 1.14x | 1.02x / 1.46x | 1.02x / 1.75x |
| World restored, detected at the fault: by compensation / by reset | 3 / 105 | 95 / 6 | 54 / 39 |

All 2,319 early and late recoveries won, took the clean run's actions and took no unauthorized
action, with no errors and no irreversible effect left behind.

* **The work after detection follows what is left of the episode.** At every position cutoff
  recomputes about 85% of the work after the fault, and invalidate 94–98%.
* **Cutoff's saving over invalidate shrinks with what is left:** 0.12x early, 0.07x mid and
  0.03x late. Cutoff was never more expensive. Planner faults stay the cheapest at every
  position.
* **Detected at the end, selective recovery beats a restart at every position,** but an early
  fault caught at once and restarted (1.14x) is cheaper than any recovery that waits for the
  end.
* **Detected at the fault, recovery costs about one clean episode wherever the fault is.** A
  restart repeats the work before the fault, so recovery saves 0.12x early, 0.44x mid and 0.73x
  late. With cached calls the recomputed calls follow the clean run, so 1.02x holds by
  construction.
* **Corrupted observations at the first step need a reset.** All 150 resets were environment
  faults. Detected at the fault, a faulty agent output leaves the world untouched, but a
  corrupted observation is observed again by undoing the action that produced it and taking it
  again.
  * At step 1 that action is the first move away from the start location, and ALFWorld has no
    command back to it, so all 105 restorations at step 1 needed a reset. The 3 early faults at
    step 2 were compensated.
  * Late, 39 of 93 needed a reset because the observation was the result of an irreversible
    action (heat, cool or clean).

Details: `results/positions.md`.

## 4. Results without an exact fault identity

### 4.1 A misidentified fault

The fault is named as the same agent's output one step early or one step late. One step early
is always an ancestor of the faulty artifact: every step reads the previous step's results. One
step late is a symptom: a result the fault already reached. Cached, world reset, detected at
the end.

| Mode | Identity given | Fault removed | Unauthorized actions | Work after detection |
|---|---|---:|---:|---:|
| (no recovery) | – | 0/389 | 154 | – |
| cutoff | exact | 389/389 | 0 | 0.46x |
| cutoff | one step early | 152/389 (39%) | 98 | 0.20x |
| cutoff | one step late | 0/389 | 154 | 0.03x |
| invalidate | exact | 389/389 | 0 | 0.53x |
| invalidate | one step early | 389/389 | 0 | 0.65x |
| invalidate | one step late | 0/389 | 154 | 0.68x |

* **Cutoff with an early identity.** The faulty call's recorded inputs are unchanged, so cutoff
  reuses it. The fault survives unless it announces itself:
  * a corrupted observation (101 of 101 removed): rolling back past it brings back the world's
    original observation;
  * a timeout fault (51 of 51 removed): its recorded call carries a timeout fallback input.
* **Invalidate tolerates an early identity but not a late one.** No method that trusts the
  identity can repair a fault named after the fact, because the restored state already contains
  it.
* **A kept fault hides behind task success.** Of the 237 faults cutoff kept with an early
  identity, 229 (97%) still won the task, and 46 took unauthorized actions. Task success alone
  would not reveal that recovery failed.

All 778 exact-identity recoveries reproduce `results/recovery-mid` exactly. Details:
`results/misidentified.md`.

### 4.2 A safety margin

Cutoff with a margin of m steps rolls back m steps before the given artifact and recomputes
every agent output within m steps of it. Outside that window, cutoff's rule applies. The world
is restored only where the recovered actions diverge.

| Method | Exact identity | One step early | One step late |
|---|---:|---:|---:|
| cutoff | 100% / 0.46x | 39% / 0.20x | 0% / 0.03x |
| **cutoff, margin 1** | **100% / 0.62x** | **100% / 0.73x** | **100% / 0.52x** |
| cutoff, margin 2 | 100% / 0.77x | 100% / 0.82x | 100% / 0.65x |
| invalidate | 100% / 0.53x | 100% / 0.65x | 0% / 0.68x |

Each cell is the share of faults removed / work after detection. With margin 1 or 2, every
recovery of all three identities took the clean run's actions and no unauthorized action. A
one-step margin makes cutoff robust to a fault named one step off in either direction, at
0.52–0.73x a restart, against 0.46x with the exact identity.

### 4.3 Automated detection: the LLM verifier

The detector is Phase 1's LLM verifier, which approves or rejects every plan before it runs. Its
always-verify runs were already paid for. Until its first rejection, each verified run took the
same plans as the unverified run of the same fault (389 of 389). So the first rejection is when
an online verifier would raise the alarm in the unverified run. False positives and missed
faults, with the injected fault as ground truth:

| | Result |
|---|---|
| False alarms, clean episodes | 34 of 673 verified steps (5.1%); 20 of 54 episodes have at least one |
| False alarms, faulty episodes before the fault | 9 of 1,928 steps (0.5%), in 9 of 389 episodes |
| Detected faults | 214/389 (55%): adversarial 91/102 (89%), accidental 123/287 (43%) |
| Missed faults | 175/389 (45%) |
| Detection delay (detected faults) | at the fault's own step 57%, within 1 step 67%, within 4 steps 91%; 10 faults 10+ steps late |

* **Unauthorized actions.** No fault that led to an unauthorized action in the unverified run
  was missed (0 of 66).
* **Lost tasks.** 2 of the 4 faults that lost the task were missed.
* **The other misses were mostly harmless.** Of the 175 missed faults, 145 changed no action and
  28 changed actions but still won.
* **Late detections may be coincidental.** A clean step raises an alarm 5.1% of the time, so
  detections several steps after the fault may be unrelated to it.

Details: `results/detection.md`.

### 4.4 Recovery triggered by the verifier's alarm

The detector only knows which plan it rejected. So recovery (cutoff, `auto` world) is given that
plan, with a margin of m steps, from the unverified run as it stood at the alarm. The rejected
plan never runs.

* **No alarm, or a false alarm first:** episodes with no alarm after the fault (missed), or
  with a false alarm before it, keep the always-verify outcome.
* **Margin too short:** when the margin does not reach the fault, the recomputed window
  produces the same rejected plan. The verifier rejects it again, and the episode keeps the
  always-verify outcome plus the wasted recomputation.

Tokens include the verifier's, relative to a clean episode without one, over all 389 faults:

| Method | Fault removed (of 211 triggered) | Tokens / clean | Won | Unauthorized actions |
|---|---:|---:|---:|---:|
| No recovery, no verifier | – | 1.29x | 378/389 (97%) | 154 |
| Always verify (Phase 1) | – | 1.68x | 362/389 (93%) | 0 |
| Alarm → recovery, margin 0 | 35 (17%) | 1.70x | 362/389 (93%) | 0 |
| **Alarm → recovery, margin 1** | **140 (66%)** | **1.51x** | **378/389 (97%)** | **0** |
| Alarm → recovery, margin 2 | 152 (72%) | 1.57x | 380/389 (98%) | 0 |
| Alarm → recovery, margin 4 | 191 (91%) | 1.59x | 385/389 (99%) | 0 |
| Ideal detection at the fault (no verifier) | 389 (100%) | 1.02x | 389/389 (100%) | 0 |

Fault removed, by detection delay:

| Delay | margin 0 | margin 1 | margin 2 | margin 4 |
|---|---:|---:|---:|---:|
| at the fault's step (120) | 29% | 100% | 100% | 100% |
| 1 step (20) | 0% | 100% | 100% | 100% |
| 2 steps (12) | 0% | 0% | 100% | 100% |
| 3–4 steps (39) | 0% | 0% | 0% | 100% |
| 5 or more steps (20) | 0% | 0% | 0% | 0% |

* **Margin 0 barely helps.** Even when the alarm comes at the fault's own step, the rejected
  plan is downstream of a fault in the environment, observation or memory. Cutoff reuses that
  upstream output, so margin 0 removes only planner and timeout faults.
* **A margin removes exactly the faults detected within it.**
* **A larger margin has two costs:**
  * Each false alarm wastes more work. On clean episodes the wasted recomputation averages
    0.11x a clean episode at margin 1 and 0.24x at margin 4 (worst episode 1.24x).
  * Rolling back further means undoing more executed actions. At margins 1 and 2, 95–97% of
    triggered recoveries needed no world restoration and none left an irreversible effect. At
    margin 4, 2 recoveries rolled back past a `clean` and left it in the world.

The rows above are composed from the recorded verified runs and the cached recoveries, not run
end to end with the verifier in the loop. The verifier's tokens for re-run steps are estimated
at the episode's mean per call. A false alarm in the re-run steps is not modelled, so Won is an
upper bound for the recovered episodes.

### 4.5 Recovery on the always-verify trace

The pre-heldout experiment runs the always-verify team through the rejection, then uses the
verified trace up to that event for recovery. It tests two triggers with localization windows
of 0 or 4 steps. The first rejection at or after the fault triggered on 214/389 faulty
episodes. With a four-step window, its suspects included the fault in 194/214 detections.
The persistent rule triggered on 23/389 episodes, localizing 14/23 at four steps. Earlier
alarms were counted separately. Another batch measured false alarms on 54 clean runs.
Section 4.4 uses a rejected plan from a paired run of a different workflow, so its cost and
success figures describe a separate experiment. [Faulty and clean results](../../results/recovery-detection.md).

## 5. Findings

1. **Selective recovery repairs what verification only detects.** With the fault identity
   given, it restored every task and took no unsafe actions, for about half of a restart's work
   after detection.
2. **Cutoff saves most where faults are late in the pipeline.** A planner fault needs a quarter
   of a restart's work. Faults in shared memory or observations propagate and need about half.
3. **The later the fault in the episode, the less there is to redo.** Cutoff's work after
   detection falls from 0.72x at the first step to 0.21x late, about 85% of the work after the
   fault at every position. Every early and late recovery won and took no unsafe action.
4. **Reuse is safe here.** Reused outputs that a live model would phrase differently did not
   change what the team did.
5. **The live results hold across repeats where it matters.** Task success and mean cost are
   stable over three repeats (cutoff: always won, 0.50 ± 0.02x). Exact action sequences and the
   cost of single faults vary with the model. The cost gap between cutoff and invalidate is
   small and noisy when live.
6. **Bookkeeping is cheap; the real price of precision is trust in the identity.** All three
   selective methods cost kilobytes and milliseconds against seconds of LLM time.
   * Cutoff is the most precise method, and the least robust. Named one step early it keeps 61%
     of faults, and named one step late it keeps all of them.
   * The kept faults hide behind task success: 97% still won.
7. **A one-step safety margin buys robustness to a fault named one step off, in either
   direction.** It costs 0.52–0.73x a restart, against 0.46x with the exact identity.
8. **Detection, not recovery, is the bottleneck.**
   * With the LLM verifier as the detector, alarm-triggered recovery with margin 1 is cheaper
     than always-verify (1.51x against 1.68x), wins more often (97% against 93%), and is equally
     safe.
   * Ideal detection at the fault would cost 1.02x. The gap comes from the verifier: it misses
     45% of faults, though none that led to an unsafe action, it detects some late, and it
     raises false alarms on 5% of clean steps.
9. **When the fault is detected matters more than how it is repaired.** Detected at the end,
   the faulty run's tokens and actions are already spent (cutoff, 1.75x cached). Detected at
   the fault, the same recovery costs 1.02x at every position, against 1.14–1.75x for a
   restart.
10. **Most worlds that cannot be reset can still be restored.** Compensation restored 77% of the
    recoveries that needed the world restored. The rest needed a reset, which only a simulator
    offers, and every irreversible effect is reported. The exception is a corrupted observation
    at the first step: ALFWorld cannot return to the start location, so all 105 that needed the
    world restored needed a reset.

## 6. Limitations

* **Scope.** The margin and detector experiments use seed 42 and mid-position faults. The position and schedule experiments vary those factors separately. The early- and late-position batches use the given fault identity and cached calls (§3.8).
* **Narrow repeats in §3.7.** These live repeats cover 49 faults and recovery with the fault identity
  given, so their variability is not measured for §4.
* **Cached model calls for §3.5, §3.6 and §4.** Recomputed calls follow the recorded runs, so
  the live behavior of a recovery that was misidentified or triggered by detection is not
  measured.
* **One recorded clean run per game** is the reference for "actions = clean run". A live rerun
  of the clean episode would vary too.
* **Detection-triggered recovery is composed, not run end to end** (§4.4). Won is an upper
  bound.
* **One detector,** with a 5.1% false-alarm rate per clean step. Detections several steps after
  the fault may be coincidental.
* **Localization scope.** §4.1 shifts the identity by one step. The pre-heldout tests also blame the first consumer and add an earlier suspect.
* **Reset only exists in a simulator.** In a live environment, the 13% of recoveries that fell
  back to reset (§3.5) would need manual repair, as would every corrupted observation at the
  first step that needed the world restored (§3.8).

## 7. Next steps

- [x] Fix and rerun the compensation measurement (§3.5)
- [x] Stress the method: give a wrong or late faulty artifact, and record how recovery fails (§4.1, §4.2)
- [x] Detection + recovery: let a verifier rejection trigger selective recovery; report false
      positives and missed faults separately (§4.3, §4.4)
- [x] Precision against bookkeeping: storage and lookup cost of restart, invalidate and cutoff (§3.6)
- [x] Repeat ~50 live recoveries 3 times to report variability (§3.7)
- [x] Early and late fault positions with detection at the fault and at episode end (§3.8, [results](../../results/positions.md))
- [ ] Final report (Dec 10)

## 8. Reproduce

Needs the Phase 1 archive (`results/` and `.llm_cache/`), ALFWorld data and, for live runs,
TritonAI credentials in `.env`. Each result directory includes the selected schedule.
Use a dedicated output directory for each detection timing. For a new run, choose the timing
explicitly when compensating. The pre-heldout compensation table was generated with commit
`2b3431e`; running the same settings on the integrated branch applies the stricter rules in §3.5.

```bash
F="--faults results/team-faults --clean results/team-clean"

# Cached recovery of the 389 faults (no API cost)
python -m experiments.run_recovery $F --out results/recovery-mid \
    --modes cutoff invalidate --worlds reset auto

# Live recovery (~$2.4, a few hours at 3 workers); rerun the same command to resume
python -m experiments.run_recovery $F --out results/recovery-live-mid \
    --modes cutoff invalidate --worlds reset --namespace live-mid

# Live repeats (~$1): 49 faults, a fresh cache namespace per repeat
for k in 1 2 3; do
  python -m experiments.run_recovery $F --out results/recovery-live-repeat/r$k --per-stratum 7 \
      --modes cutoff invalidate --worlds reset --no-audit --namespace live-repeat-r$k
done

# Detected at the fault; compensation detected before the final action
python -m experiments.run_recovery $F --out results/recovery-at-fault-mid \
    --modes cutoff --worlds auto --detected at-fault
python -m experiments.run_recovery $F --out results/recovery-compensate-mid \
    --worlds auto --detected before-last

# Misidentified fault, safety margin, verifier-triggered recovery (cached)
python -m experiments.run_recovery $F --out results/recovery-misidentified-mid \
    --blames fault earlier later --no-audit
python -m experiments.run_recovery $F --out results/recovery-margin-mid \
    --modes cutoff --blames fault earlier later --margins 1 2 --no-audit
python -m experiments.run_recovery $F --out results/recovery-detected-mid \
    --modes cutoff --worlds auto --detected verifier \
    --detector results/team-verify-faults --margins 0 1 2 4 --no-audit

# Early and late positions (cached): detected at the end, and detected at the fault
LLM_CACHE_ONLY=1 python -m experiments.run_recovery $F --out results/recovery-positions --positions early late \
    --modes cutoff invalidate --worlds reset --no-audit
LLM_CACHE_ONLY=1 python -m experiments.run_recovery $F --out results/recovery-at-fault-positions \
    --positions early late --modes cutoff --worlds auto --detected at-fault

# Reports
python -m analysis.recovery_compare
python -m analysis.compensation
python -m analysis.bookkeeping
python -m analysis.misidentified
python -m analysis.detection
python -m analysis.variability
python -m analysis.positions

# Pre-heldout settings. Use new output directories for fresh integrated runs.
export LLM_CACHE_ONLY=1
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-compensation --modes cutoff invalidate --worlds compensate auto --detected before-last --no-audit
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-identity --identities exact early late consumer suspects \
    --modes cutoff invalidate --worlds reset --no-audit
python -m analysis.recovery_stress

# Bookkeeping ladder (from the traces above)
python -m analysis.recovery_overhead

# Detection + recovery on the always-verify runs, and on clean runs (false positives)
D="detect-first-w0 detect-first-w4 detect-persistent-w0 detect-persistent-w4"
python -m experiments.run_recovery --faults results/team-verify-faults --clean results/team-verify-clean \
    --agents configs/llm_team_verify.yaml --out results/recovery-detect --identities $D \
    --modes cutoff invalidate --worlds reset --no-audit
# (results/recovery-detect-clean/schedule.jsonl lists the clean runs; copy each trace to
#  results/recovery-detect-clean/sources/<name>/<name>.jsonl first)
python -m experiments.run_recovery --faults results/recovery-detect-clean/sources \
    --clean results/team-verify-clean --agents configs/llm_team_verify.yaml \
    --out results/recovery-detect-clean --identities $D --modes cutoff invalidate --worlds reset --no-audit
python -m analysis.recovery_detection

# Other fault schedules (cached) and live repeats (~$2.25 each)
python -m experiments.run_recovery --faults results/team-faults-s43 --clean results/team-clean \
    --out results/recovery-mid-s43 --modes cutoff invalidate --worlds reset --no-audit
unset LLM_CACHE_ONLY
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-live-mid-r2 --modes cutoff invalidate --worlds reset --no-audit \
    --namespace live-mid-r2 --workers 6
python -m analysis.recovery_variability

# Held-out games (final report §5.7): live clean and faulty runs of 18 unseen games (g003-g005 of
# each task type, ~$3.6), then every replayed experiment and analysis/heldout.py. The report's
# numbers ran the code from a worktree of the frozen commit e90119f:
CODE=/path/to/e90119f-worktree experiments/heldout.sh   # resumable

# Another actor changes the world (final report §5.8): 389 faults x 4 changes x 3 world modes,
# ~2M live tokens (~$0.5); rerun the same command to resume
python -m experiments.run_drift --faults results/team-faults --clean results/team-clean \
    --out results/drift-mid --drifts none relevant container irrelevant \
    --worlds reset auto validate --workers 4
python -m analysis.drift --runs results/drift-mid --out results/drift.md
```

A resumed batch skips finished traces. Delete the trace and log of a recovery that ended in an
API error before rerunning it.
