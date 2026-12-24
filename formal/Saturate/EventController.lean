import Init

/-! Formal model and safety/liveness proofs for `saturate/controller_v2.py` (`EventAuto`).

Mirrors the typed internal state ADTs (`_Ramp | _Steady | _Probe`, `_OverloadState`),
exact round-half-to-even upward steps (`roundHalfEven`), adaptive `rampStep` (`2.0x` vs `1.35x`),
destructive ceiling expiry (`expireCeiling`), metric-tagged baselines (`weightedTokens | rows`),
`UTIL_MIN` underuse branch, `noteInputBound`, clamped `Retry-After ≤ 60`, `paceTokens` expiry,
and `onComplete`-level draining protection (zero Mathlib, zero `sorry`, standard axioms only).

Abstraction boundary (see `formal/README.md`):
- Timestamps and rates are modeled in scaled natural numbers (`Nat`); IEEE-754 float rounding
  and `NaN`/`±inf` guards are verified separately by Hypothesis fuzzers & seam oracles.
- Half-open breaker trials (`is_trial=True` in `saturate/core.py`) intentionally bypass
  `canAcquire` to avoid recovery deadlock behind hanging pre-outage requests; `onStart` guards
  `atFull` with `inFlight < limit` so over-limit trials never increment `dispatched`.
-/
namespace Saturate.EventController

inductive Direction where
  | up
  | down
  deriving DecidableEq

inductive Metric where
  | weightedTokens
  | rows
  deriving DecidableEq

inductive Outcome where
  | success
  | rateLimited
  | serverError
  | clientError
  deriving DecidableEq

abbrev Baseline := Nat × Metric

inductive Phase where
  | ramp (baseLimit : Option Nat) (base : Option Baseline) (startup : Bool)
  | steady (baseLimit : Nat) (base : Option Baseline) (nextDir : Direction) (windowsSeen : Nat)
  | probe (dir : Direction) (baseLimit : Nat) (base : Baseline) (openedAt : Nat)
  deriving DecidableEq

structure Config where
  minLimit : Nat
  maxLimit : Nat
  initial : Nat
  errBurst : Nat := 3
  starveProbeS : Nat := 6
  pauseS : Nat := 2
  ceilHoldS : Nat := 15
  hMinPos : 1 ≤ minLimit
  hMinMax : minLimit ≤ maxLimit

structure OverloadState where
  drainPauseUntil : Nat := 0
  paceUntil : Nat := 0
  paceTokens : Nat := 0
  backoffUntil : Nat := 0
  ceiling : Option Nat := none
  ceilingUntil : Nat := 0
  ceilingFrom5xx : Bool := false
  consecFresh5xx : Nat := 0

structure State where
  limit : Nat
  inFlight : Nat := 0
  phase : Phase
  dispatched : Nat := 0
  pending : Nat := 0
  ov : OverloadState := {}
  -- Ghost accounting counters for attempt conservation
  starts : Nat := 0
  completes : Nat := 0
  cancels : Nat := 0

/-- Window evaluation evidence requires enough cohort successes and either `MIN_WINDOW_S`
of busy time or a full window of successes (`all_ok ≥ limit`) during startup ramp. -/
inductive EvalEvidence where
  | notReady
  | invalidReading
  | underused
  | ready (rate : Nat) (hRate : 1 ≤ rate) (metric : Metric)

/-- Unified public event type for `valid_state_preserved_by_step`. -/
inductive Event where
  | start (now : Nat) (atFullEligible : Bool)
  | cancel (now : Nat) (isCohort : Bool)
  | complete (now : Nat) (out : Outcome) (ra : Nat) (pauseJitter : Nat)
      (isRetry isCohort : Bool) (ev : EvalEvidence)
  | notePause (now : Nat)
  | noteInputBound (now : Nat)

/-- Exact Python `round(lim * num / den)` (round-half-to-even) for positive `den`. -/
def roundHalfEven (lim num den : Nat) : Nat :=
  let d := max 1 den
  let p := lim * num
  let q := p / d
  let r := p % d
  if 2 * r < d then q
  else if 2 * r > d then q + 1
  else if q % 2 == 0 then q else q + 1

/-- Upward step matching Python `_up(limit, factor, hi)` using round-half-to-even. -/
def stepUp (lim num den hi : Nat) : Nat :=
  min hi (max (lim + 1) (roundHalfEven lim num den))

/-- Downward step matching Python `_dn(limit, factor, lo)`. -/
def stepDn (lim num den lo : Nat) : Nat :=
  max lo (min (lim - 1) ((lim * num) / max 1 den))

/-- Adaptive ramp step matching Python `_ramp_step(prev_limit, ratio, cap)`:
uses `2.0x` when efficiency `(ratio - 1) / max(limit/prev - 1, 0.25) ≥ 0.45`, else `1.35x`. -/
def rampStep (curLim prevLim curRate baseRate cap : Nat) : Nat :=
  let prev := max 1 prevLim
  -- Cross-multiplied exact check for `(curRate/baseRate - 1) ≥ 0.45 * max(curLim/prev - 1, 0.25)`
  let gainNum := curRate - baseRate
  let limStepNum := max (4 * (curLim - prev)) prev -- `4 * prev * max(curLim/prev - 1, 1/4)`
  if 400 * prev * gainNum ≥ 45 * baseRate * limStepNum then
    stepUp curLim 2 1 cap
  else
    stepUp curLim 135 100 cap

def clampLimit (cfg : Config) (n : Nat) : Nat :=
  max cfg.minLimit (min cfg.maxLimit n)

/-- Destructive ceiling expiry matching Python `_OverloadState.active_ceiling(now)`. -/
def expireCeiling (ov : OverloadState) (now : Nat) : OverloadState :=
  match ov.ceiling with
  | some _ =>
    if now ≥ ov.ceilingUntil then
      { ov with ceiling := none, ceilingFrom5xx := false }
    else ov
  | none => ov

def effectiveCap (cfg : Config) (ov : OverloadState) (now : Nat) : Nat × OverloadState :=
  let ov' := expireCeiling ov now
  let cap := match ov'.ceiling with
    | none => cfg.maxLimit
    | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))
  (cap, ov')

/-- Non-trial wire-admission predicate matching `_LimiterWireEvents.acquire_wire` (`is_trial=False`). -/
def canAcquire (s : State) (now : Nat) : Bool :=
  decide (now ≥ s.ov.drainPauseUntil ∧ now ≥ s.ov.paceUntil ∧ s.inFlight < s.limit)

/-- Structural invariant matching `EventAuto.check_invariants()`. -/
structure ValidState (cfg : Config) (s : State) : Prop where
  limitLo : cfg.minLimit ≤ s.limit
  limitHi : s.limit ≤ cfg.maxLimit
  conservation : s.starts = s.completes + s.cancels + s.inFlight
  pendingBound : s.pending ≤ s.dispatched
  ceilingValid : match s.ov.ceiling with
    | none => True
    | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit
  phaseValid : match s.phase with
    | .ramp (some bl) (some (br, _)) _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br
    | .ramp (some bl) none _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit
    | .ramp none (some (br, _)) _ => 1 ≤ br
    | .ramp none none _ => True
    | .steady bl (some (br, _)) _ _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br
    | .steady bl none _ _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit
    | .probe _ bl (br, _) _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br

def initialState (cfg : Config) : State :=
  { limit := clampLimit cfg cfg.initial
    phase := .ramp none none true }

def enterSteady (cfg : Config) (s : State) (target : Nat) (base : Option Baseline)
    (nxt : Direction) (ws : Nat) : State :=
  let lim := clampLimit cfg target
  { s with
      limit := lim
      dispatched := 0, pending := 0
      phase := .steady lim base nxt ws }

def applyPaceOnStart (cfg : Config) (ov : OverloadState) (now : Nat) : OverloadState :=
  let ov0 :=
    if ov.paceTokens > 0 ∧ ov.backoffUntil > 0 ∧ now ≥ ov.backoffUntil + cfg.ceilHoldS then
      { ov with paceTokens := 0 }
    else ov
  if ov0.paceTokens > 0 then
    { ov0 with paceTokens := ov0.paceTokens - 1, paceUntil := max ov0.paceUntil (now + 1) }
  else ov0

private theorem applyPaceOnStart_ceiling (cfg : Config) (ov : OverloadState) (now : Nat) :
    (applyPaceOnStart cfg ov now).ceiling = ov.ceiling := by
  unfold applyPaceOnStart
  by_cases h1 : ov.paceTokens > 0 ∧ ov.backoffUntil > 0 ∧ now ≥ ov.backoffUntil + cfg.ceilHoldS
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases h2 : ov.paceTokens > 0 <;> simp [h2]

def onStart (cfg : Config) (s : State) (now : Nat) (atFullEligible : Bool) : State :=
  let ov1 := applyPaceOnStart cfg s.ov now
  -- Over-limit trials (`inFlight ≥ limit`) NEVER count as cohort dispatches (`at_full` requires `< limit`).
  let atFull := decide (s.inFlight < s.limit) && atFullEligible
  { s with
      inFlight := s.inFlight + 1
      starts := s.starts + 1
      pending := if atFull then s.pending + 1 else s.pending
      dispatched := if atFull then s.dispatched + 1 else s.dispatched
      ov := ov1 }

def onCancel (s : State) (now : Nat) (isCohort : Bool) : State :=
  let before := s.inFlight
  let s1 :=
    if s.inFlight > 0 then
      { s with inFlight := s.inFlight - 1, cancels := s.cancels + 1 }
    else s
  let phase' :=
    match s1.phase with
    | .probe dir bl b _ => if before ≥ s1.limit then .probe dir bl b now else s1.phase
    | p => p
  let retired := isCohort ∧ s1.dispatched > 0
  { s1 with phase := phase'
            dispatched := if retired then s1.dispatched - 1 else s1.dispatched
            pending := if retired then s1.pending - 1 else s1.pending }

def escapeStarvedProbe (cfg : Config) (s : State) (now : Nat)
    (inFlightRef : Nat) (reqZeroPending : Bool) : State :=
  match s.phase with
  | .probe dir bl b openedAt =>
    if inFlightRef ≥ s.limit then
      { s with phase := .probe dir bl b now }
    else if reqZeroPending ∧ s.pending > 0 then
      s
    else if now ≥ openedAt + cfg.starveProbeS then
      enterSteady cfg s bl (some b) dir 0
    else
      s
  | _ => s

def noteInputBound (cfg : Config) (s : State) (now : Nat) : State :=
  match s.phase with
  | .probe dir bl b openedAt =>
    if s.inFlight ≥ s.limit then
      { s with phase := .probe dir bl b now, dispatched := 0, pending := 0 }
    else if now ≥ openedAt + cfg.starveProbeS then
      enterSteady cfg s bl (some b) dir 0
    else
      { s with dispatched := 0, pending := 0 }
  | _ => { s with dispatched := 0, pending := 0 }

def notePause (cfg : Config) (s : State) (now : Nat) : State :=
  let clearCeil := s.ov.ceilingFrom5xx || decide (now < s.ov.backoffUntil)
  let ov : OverloadState :=
    { s.ov with
        ceiling := if clearCeil then none else s.ov.ceiling
        ceilingFrom5xx := if clearCeil then false else s.ov.ceilingFrom5xx
        drainPauseUntil := 0
        paceUntil := 0
        paceTokens := 0
        consecFresh5xx := 0 }
  let s' := { s with ov := ov }
  match s.phase with
  | .probe _ bl b _ =>
    let tgt := min s.limit bl
    enterSteady cfg s' tgt (if tgt = bl then some b else none) .up 0
  | .ramp (some bl) (some b) _ =>
    let tgt := min s.limit bl
    enterSteady cfg s' tgt (if tgt = bl then some b else none) .up 0
  | _ => { s' with dispatched := 0, pending := 0 }

def applyDrainPause (cfg : Config) (ov : OverloadState) (limit now rawRa pauseJitter : Nat)
    (is429 : Bool) : OverloadState :=
  let ra := min 60 rawRa
  if is429 ∧ now ≥ ov.drainPauseUntil then
    let basePause := if ra > 0 then ra else cfg.pauseS
    let pause := basePause + pauseJitter
    let newDrain := max ov.drainPauseUntil (now + pause)
    { ov with
        drainPauseUntil := newDrain
        backoffUntil := max ov.backoffUntil newDrain
        paceTokens := if ov.paceTokens = 0 then limit else ov.paceTokens }
  else ov

private theorem applyDrainPause_ceiling (cfg : Config) (ov : OverloadState)
    (limit now rawRa jitter : Nat) (is429 : Bool) :
    (applyDrainPause cfg ov limit now rawRa jitter is429).ceiling = ov.ceiling := by
  unfold applyDrainPause
  by_cases h : is429 ∧ now ≥ ov.drainPauseUntil <;> simp [h]

private theorem applyDrainPause_backoff_ge (cfg : Config) (ov : OverloadState)
    (limit now rawRa jitter : Nat) (is429 : Bool) :
    ov.backoffUntil ≤ (applyDrainPause cfg ov limit now rawRa jitter is429).backoffUntil := by
  unfold applyDrainPause
  by_cases h : is429 ∧ now ≥ ov.drainPauseUntil
  · simp only [h]; exact Nat.le_max_left _ _
  · simp only [h, ↓reduceIte]; exact Nat.le_refl _

def onOverload (cfg : Config) (s : State) (now rawRa pauseJitter : Nat) (is429 : Bool) : State :=
  let ra := min 60 rawRa
  let inBackoff := now < s.ov.backoffUntil
  let ov1 := applyDrainPause cfg s.ov s.limit now rawRa pauseJitter is429
  if inBackoff then
    { s with ov := ov1, dispatched := 0, pending := 0 }
  else
    let ovExp := expireCeiling ov1 now
    let obsConc := s.inFlight + 1
    let refWall := if obsConc ≥ max 1 (s.limit / 2) then obsConc else s.limit
    let wall := min cfg.maxLimit (max (cfg.minLimit + 1) (min s.limit refWall))
    let (newCeilOpt, from5xx) :=
      if cfg.maxLimit > cfg.minLimit then
        let c := match ovExp.ceiling with | none => wall | some oldC => min oldC wall
        (some c, (!is429) && decide (c = wall))
      else
        (none, false)
    let baseCut := stepDn wall 7 10 cfg.minLimit
    let rampCapped :=
      match s.phase with
      | .ramp (some bl) _ _ => min baseCut bl
      | _ => baseCut
    let newLim := clampLimit cfg rampCapped
    let boRaw := now + max cfg.pauseS ra
    let boFinal := if is429 then max boRaw ovExp.drainPauseUntil else boRaw
    let ov2 : OverloadState :=
      { ovExp with
          ceiling := newCeilOpt
          ceilingUntil := now + cfg.ceilHoldS
          ceilingFrom5xx := from5xx
          paceTokens := if is429 then newLim else ovExp.paceTokens
          backoffUntil := boFinal
          consecFresh5xx := 0 }
    enterSteady cfg { s with ov := ov2 } newLim none .up 0

/-- Evaluates a completed epoch, including underuse (`UTIL_MIN`), invalid reading, metric-switch,
destructive ceiling expiry, and adaptive `rampStep`. -/
def evaluateEpoch (cfg : Config) (s : State) (now : Nat) (ev : EvalEvidence) : State :=
  match ev with
  | .notReady => s
  | .invalidReading => { s with dispatched := 0, pending := 0 }
  | .underused =>
    match s.phase with
    | .probe dir bl b _ => enterSteady cfg s bl (some b) dir 0
    | _ => { s with dispatched := 0, pending := 0 }
  | .ready curRate _ curMetric =>
    let cur : Baseline := (curRate, curMetric)
    let curBase := match s.phase with
      | .ramp _ ob _ => ob
      | .steady _ ob _ _ => ob
      | .probe _ _ b _ => some b
    match curBase with
    | some (_, bm) =>
      if bm ≠ curMetric then
        enterSteady cfg s s.limit (some cur) .up 0
      else
        let (cap, ov') := effectiveCap cfg s.ov now
        let s' := { s with ov := ov' }
        match s'.phase with
        | .ramp none _ startup =>
          if s'.limit ≥ cap then enterSteady cfg s' s'.limit (some cur) .down 0
          else { s' with limit := clampLimit cfg (stepUp s'.limit 2 1 cap), dispatched := 0, pending := 0,
                         phase := .ramp (some s'.limit) (some cur) startup }
        | .ramp (some _) none startup =>
          if s'.limit ≥ cap then enterSteady cfg s' s'.limit (some cur) .down 0
          else { s' with limit := clampLimit cfg (stepUp s'.limit 2 1 cap), dispatched := 0, pending := 0,
                         phase := .ramp (some s'.limit) (some cur) startup }
        | .ramp (some bl) (some (br, _)) startup =>
          if 100 * curRate ≥ 108 * br then
            if s'.limit ≥ cap then enterSteady cfg s' s'.limit (some cur) .down 0
            else { s' with limit := clampLimit cfg (rampStep s'.limit bl curRate br cap), dispatched := 0, pending := 0,
                           phase := .ramp (some s'.limit) (some cur) startup }
          else
            enterSteady cfg s' bl none .down 0
        | .steady bl ob nxt ws =>
          let newRate := match ob with | none => curRate | some (b, _) => max 1 ((curRate + b) / 2)
          let newBase : Baseline := (newRate, curMetric)
          if ws + 1 < 2 then
            { s' with dispatched := 0, pending := 0, phase := .steady bl (some newBase) nxt (ws + 1) }
          else
            let canUp := decide (bl < cap ∧ now ≥ ov'.backoffUntil)
            let canDn := decide (bl > cfg.minLimit)
            if nxt = .up ∧ canUp then
              { s' with limit := clampLimit cfg (stepUp bl 5 4 cap), dispatched := 0, pending := 0,
                        phase := .probe .up bl newBase now }
            else if canDn then
              { s' with limit := clampLimit cfg (stepDn bl 4 5 cfg.minLimit), dispatched := 0, pending := 0,
                        phase := .probe .down bl newBase now }
            else if canUp then
              { s' with limit := clampLimit cfg (stepUp bl 5 4 cap), dispatched := 0, pending := 0,
                        phase := .probe .up bl newBase now }
            else
              { s' with dispatched := 0, pending := 0, phase := .steady bl (some newBase) nxt 0 }
        | .probe .up bl (br, bm') _ =>
          if 100 * curRate ≥ 108 * br then
            if 100 * curRate ≥ 116 * br ∧ s'.limit < cap ∧ ov'.ceiling.isNone then
              { s' with limit := clampLimit cfg (rampStep s'.limit bl curRate br cap), dispatched := 0, pending := 0,
                        phase := .ramp (some s'.limit) (some cur) false }
            else
              enterSteady cfg s' s'.limit (some cur) .up 1
          else
            enterSteady cfg s' bl (some (br, bm')) .down 0
        | .probe .down bl (br, bm') _ =>
          if 100 * curRate ≥ 94 * br then
            let anchor : Baseline := (max curRate br, curMetric)
            if s'.limit > cfg.minLimit then
              { s' with limit := clampLimit cfg (stepDn s'.limit 4 5 cfg.minLimit), dispatched := 0, pending := 0,
                        phase := .probe .down s'.limit anchor now }
            else
              enterSteady cfg s' s'.limit (some anchor) .up 0
          else
            enterSteady cfg s' bl (some (br, bm')) .up 0
    | none =>
      let (cap, ov') := effectiveCap cfg s.ov now
      let s' := { s with ov := ov' }
      match s'.phase with
      | .ramp _ _ startup =>
        if s'.limit ≥ cap then enterSteady cfg s' s'.limit (some cur) .down 0
        else { s' with limit := clampLimit cfg (stepUp s'.limit 2 1 cap), dispatched := 0, pending := 0,
                       phase := .ramp (some s'.limit) (some cur) startup }
      | .steady bl _ nxt ws =>
        if ws + 1 < 2 then
          { s' with dispatched := 0, pending := 0, phase := .steady bl (some cur) nxt (ws + 1) }
        else
          let canUp := decide (bl < cap ∧ now ≥ ov'.backoffUntil)
          let canDn := decide (bl > cfg.minLimit)
          if nxt = .up ∧ canUp then
            { s' with limit := clampLimit cfg (stepUp bl 5 4 cap), dispatched := 0, pending := 0,
                      phase := .probe .up bl cur now }
          else if canDn then
            { s' with limit := clampLimit cfg (stepDn bl 4 5 cfg.minLimit), dispatched := 0, pending := 0,
                      phase := .probe .down bl cur now }
          else if canUp then
            { s' with limit := clampLimit cfg (stepUp bl 5 4 cap), dispatched := 0, pending := 0,
                      phase := .probe .up bl cur now }
          else
            { s' with dispatched := 0, pending := 0, phase := .steady bl (some cur) nxt 0 }
      | .probe _ bl b _ => enterSteady cfg s' bl (some b) .up 0

def onComplete (cfg : Config) (s : State) (now : Nat) (out : Outcome)
    (ra pauseJitter : Nat) (isRetry isCohort : Bool) (ev : EvalEvidence) : State :=
  if s.inFlight = 0 then
    s
  else
    let before := s.inFlight
    let phaseRefreshed :=
      match s.phase with
      | .probe dir bl b _ => if before ≥ s.limit then .probe dir bl b now else s.phase
      | p => p
    let s0 := { s with inFlight := s.inFlight - 1, completes := s.completes + 1,
                       pending := if isCohort then s.pending - 1 else s.pending,
                       phase := phaseRefreshed }
    match out with
    | .clientError => escapeStarvedProbe cfg s0 now before true
    | .rateLimited => onOverload cfg s0 now ra pauseJitter true
    | .serverError =>
      if !isRetry then
        let ov' := { s0.ov with consecFresh5xx := s0.ov.consecFresh5xx + 1 }
        let s1 := { s0 with ov := ov' }
        if ov'.consecFresh5xx ≥ cfg.errBurst ∧ now ≥ ov'.backoffUntil then
          onOverload cfg s1 now 0 0 false
        else
          escapeStarvedProbe cfg s1 now before true
      else
        escapeStarvedProbe cfg s0 now before true
    | .success =>
      let s1 := { s0 with ov := { s0.ov with consecFresh5xx := 0 } }
      if s1.dispatched = 0 then
        escapeStarvedProbe cfg s1 now before true
      else if before > s1.limit then
        s1
      else
        let evaluated := evaluateEpoch cfg s1 now ev
        if isCohort then evaluated else escapeStarvedProbe cfg evaluated now before true

def step (cfg : Config) (s : State) (e : Event) : State :=
  match e with
  | .start now atFull => onStart cfg s now atFull
  | .cancel now isCohort => onCancel s now isCohort
  | .complete now out ra jitter isRetry isCohort ev => onComplete cfg s now out ra jitter isRetry isCohort ev
  | .notePause now => notePause cfg s now
  | .noteInputBound now => noteInputBound cfg s now

-- ============================================================================
-- Theorems (zero `sorry`, standard axioms only)
-- ============================================================================

theorem clampLimit_bounds (cfg : Config) (n : Nat) :
    cfg.minLimit ≤ clampLimit cfg n ∧ clampLimit cfg n ≤ cfg.maxLimit := by
  unfold clampLimit
  have h := cfg.hMinMax
  omega

theorem roundHalfEven_examples :
    roundHalfEven 6 5 4 = 8 ∧
      roundHalfEven 10 135 100 = 14 ∧
      roundHalfEven 16 135 100 = 22 ∧
      stepUp 2 5 4 64 = 3 := by
  decide

theorem up_bounds_and_progress (lim num den hi : Nat) (hle : lim ≤ hi) :
    lim ≤ stepUp lim num den hi ∧ stepUp lim num den hi ≤ hi ∧
      (lim < hi → lim < stepUp lim num den hi) := by
  unfold stepUp
  omega

theorem dn_bounds_and_progress (lim num den lo : Nat) (hle : lo ≤ lim) :
    lo ≤ stepDn lim num den lo ∧ stepDn lim num den lo ≤ lim ∧
      (lo < lim → stepDn lim num den lo < lim) := by
  unfold stepDn
  omega

theorem initial_state_valid (cfg : Config) : ValidState cfg (initialState cfg) := by
  have hb := clampLimit_bounds cfg cfg.initial
  exact ⟨hb.1, hb.2, rfl, Nat.le_refl 0, trivial, trivial⟩

theorem dispatch_gate_respects_shrunk_limit (s : State) (now : Nat)
    (h : canAcquire s now = true) :
    s.inFlight < s.limit ∧ now ≥ s.ov.drainPauseUntil ∧ now ≥ s.ov.paceUntil := by
  unfold canAcquire at h
  simp only [decide_eq_true_eq] at h
  exact ⟨h.2.2, h.1, h.2.1⟩

private theorem expireCeiling_valid (cfg : Config) (ov : OverloadState) (now : Nat)
    (hc : match ov.ceiling with | none => True | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit) :
    match (expireCeiling ov now).ceiling with
    | none => True
    | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit := by
  unfold expireCeiling
  cases h : ov.ceiling with
  | none => trivial
  | some c =>
    rw [h] at hc
    by_cases hge : now ≥ ov.ceilingUntil
    · simp [hge]
    · simp [hge, h, hc]

private theorem enterSteady_valid (cfg : Config) (s : State) (target : Nat) (base : Option Baseline)
    (nxt : Direction) (ws : Nat)
    (hCons : s.starts = s.completes + s.cancels + s.inFlight)
    (hCeil : match s.ov.ceiling with | none => True | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit)
    (hBase : match base with | none => True | some (r, _) => 1 ≤ r) :
    ValidState cfg (enterSteady cfg s target base nxt ws) := by
  unfold enterSteady
  have hb := clampLimit_bounds cfg target
  refine ⟨hb.1, hb.2, hCons, Nat.le_refl 0, hCeil, ?_⟩
  cases base with
  | none => exact hb
  | some p => exact ⟨hb.1, hb.2, hBase⟩

theorem valid_preserved_onStart (cfg : Config) (s : State) (now : Nat) (atFull : Bool)
    (hv : ValidState cfg s) : ValidState cfg (onStart cfg s now atFull) := by
  unfold onStart
  refine ⟨hv.limitLo, hv.limitHi, ?_, ?_, ?_, hv.phaseValid⟩
  · dsimp only
    have hc := hv.conservation
    omega
  · dsimp only
    have hb := hv.pendingBound
    split <;> omega
  · dsimp only
    rw [applyPaceOnStart_ceiling]
    exact hv.ceilingValid

theorem valid_preserved_onCancel (cfg : Config) (s : State) (now : Nat) (isCohort : Bool)
    (hv : ValidState cfg s) : ValidState cfg (onCancel s now isCohort) := by
  unfold onCancel
  by_cases hpos : s.inFlight > 0
  · simp only [hpos, ↓reduceIte]
    refine ⟨hv.limitLo, hv.limitHi, ?_, ?_, hv.ceilingValid, ?_⟩
    · dsimp only; have hc := hv.conservation; omega
    · dsimp only; have hb := hv.pendingBound; split <;> omega
    · have hpv := hv.phaseValid
      cases hp : s.phase with
      | ramp _ _ _ => simpa [hp] using hpv
      | steady _ _ _ _ => simpa [hp] using hpv
      | probe dir bl b t =>
        rw [hp] at hpv
        by_cases hge : s.inFlight ≥ s.limit <;> simpa [hge] using hpv
  · simp only [hpos, ↓reduceIte]
    refine ⟨hv.limitLo, hv.limitHi, hv.conservation, ?_, hv.ceilingValid, ?_⟩
    · dsimp only; have hb := hv.pendingBound; split <;> omega
    have hpv := hv.phaseValid
    cases hp : s.phase with
    | ramp _ _ _ => simpa [hp] using hpv
    | steady _ _ _ _ => simpa [hp] using hpv
    | probe dir bl b t =>
      rw [hp] at hpv
      by_cases hge : s.inFlight ≥ s.limit <;> simpa [hge] using hpv

theorem valid_preserved_escapeStarvedProbe (cfg : Config) (s : State) (now inFlightRef : Nat)
    (req : Bool) (hv : ValidState cfg s) :
    ValidState cfg (escapeStarvedProbe cfg s now inFlightRef req) := by
  unfold escapeStarvedProbe
  cases hp : s.phase with
  | ramp _ _ _ => exact hv
  | steady _ _ _ _ => exact hv
  | probe dir bl b openedAt =>
    dsimp only
    have hpv := hv.phaseValid; rw [hp] at hpv
    split
    · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, hv.pendingBound, hv.ceilingValid, hpv⟩
    · split
      · exact hv
      · split
        · exact enterSteady_valid cfg s bl (some b) dir 0 hv.conservation hv.ceilingValid hpv.2.2
        · exact hv

theorem valid_preserved_noteInputBound (cfg : Config) (s : State) (now : Nat)
    (hv : ValidState cfg s) : ValidState cfg (noteInputBound cfg s now) := by
  unfold noteInputBound
  cases hp : s.phase with
  | ramp _ _ _ => exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, by simpa [hp] using hv.phaseValid⟩
  | steady _ _ _ _ => exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, by simpa [hp] using hv.phaseValid⟩
  | probe dir bl b openedAt =>
    dsimp only
    have hpv := hv.phaseValid; rw [hp] at hpv
    split
    · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, hpv⟩
    · split
      · exact enterSteady_valid cfg s bl (some b) dir 0 hv.conservation hv.ceilingValid hpv.2.2
      · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, by simpa [hp] using hv.phaseValid⟩

theorem valid_preserved_notePause (cfg : Config) (s : State) (now : Nat) (hv : ValidState cfg s) :
    ValidState cfg (notePause cfg s now) := by
  unfold notePause
  have hceil : match (if (s.ov.ceilingFrom5xx || decide (now < s.ov.backoffUntil)) = true then none else s.ov.ceiling) with
      | none => True | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit := by
    by_cases hcl : (s.ov.ceilingFrom5xx || decide (now < s.ov.backoffUntil)) = true
    · simp [hcl]
    · simp only [hcl]; exact hv.ceilingValid
  cases hp : s.phase with
  | probe dir bl b openedAt =>
    dsimp only
    have hpv := hv.phaseValid; rw [hp] at hpv
    refine enterSteady_valid cfg _ (min s.limit bl) _ .up 0 hv.conservation hceil ?_
    by_cases hEq : min s.limit bl = bl <;> simp [hEq, hpv.2.2]
  | ramp obl ob st =>
    cases obl with
    | none =>
      exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hceil, by simpa [hp] using hv.phaseValid⟩
    | some bl =>
      cases ob with
      | none =>
        exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hceil, by simpa [hp] using hv.phaseValid⟩
      | some b =>
        dsimp only
        have hpv := hv.phaseValid; rw [hp] at hpv
        refine enterSteady_valid cfg _ (min s.limit bl) _ .up 0 hv.conservation hceil ?_
        by_cases hEq : min s.limit bl = bl <;> simp [hEq, hpv.2.2]
  | steady _ _ _ _ =>
    exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hceil, by simpa [hp] using hv.phaseValid⟩

theorem valid_preserved_onOverload (cfg : Config) (s : State) (now rawRa jitter : Nat) (is429 : Bool)
    (hv : ValidState cfg s) : ValidState cfg (onOverload cfg s now rawRa jitter is429) := by
  unfold onOverload
  have hce := applyDrainPause_ceiling cfg s.ov s.limit now rawRa jitter is429
  have hov1_ceil :
      match (applyDrainPause cfg s.ov s.limit now rawRa jitter is429).ceiling with
      | none => True | some c => cfg.minLimit < c ∧ c ≤ cfg.maxLimit := by
    rw [hce]; exact hv.ceilingValid
  by_cases hbo : now < s.ov.backoffUntil
  · simp only [hbo, ↓reduceIte]
    exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hov1_ceil, hv.phaseValid⟩
  · simp only [hbo, ↓reduceIte]
    have hexp_ceil := expireCeiling_valid cfg (applyDrainPause cfg s.ov s.limit now rawRa jitter is429) now hov1_ceil
    by_cases hgt : cfg.maxLimit > cfg.minLimit
    · simp only [hgt, ↓reduceIte]
      refine enterSteady_valid cfg _ _ none .up 0 hv.conservation ?_ trivial
      dsimp only
      cases hce2 : (expireCeiling (applyDrainPause cfg s.ov s.limit now rawRa jitter is429) now).ceiling with
      | none =>
        dsimp only; omega
      | some oldC =>
        rw [hce2] at hexp_ceil
        dsimp only; omega
    · simp only [hgt, ↓reduceIte]
      exact enterSteady_valid cfg _ _ none .up 0 hv.conservation trivial trivial

theorem valid_preserved_evaluateEpoch (cfg : Config) (s : State) (now : Nat) (ev : EvalEvidence)
    (hv : ValidState cfg s) : ValidState cfg (evaluateEpoch cfg s now ev) := by
  unfold evaluateEpoch
  cases ev with
  | notReady => exact hv
  | invalidReading => exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, hv.phaseValid⟩
  | underused =>
    cases hp : s.phase with
    | probe dir bl b _ =>
      have hpv := hv.phaseValid; rw [hp] at hpv
      exact enterSteady_valid cfg s bl (some b) dir 0 hv.conservation hv.ceilingValid hpv.2.2
    | ramp _ _ _ => exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, by simpa [hp] using hv.phaseValid⟩
    | steady _ _ _ _ => exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hv.ceilingValid, by simpa [hp] using hv.phaseValid⟩
  | ready curRate hRate curMetric =>
    dsimp only
    have hce' := expireCeiling_valid cfg s.ov now hv.ceilingValid
    cases hp : s.phase with
    | ramp obl ob st =>
      cases ob with
      | none =>
        dsimp only [effectiveCap]
        by_cases hcap : s.limit ≥ match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))
        · simp only [hcap, ↓reduceIte]
          exact enterSteady_valid cfg _ s.limit (some (curRate, curMetric)) .down 0 hv.conservation hce' hRate
        · simp only [hcap, ↓reduceIte]
          have hb := clampLimit_bounds cfg (stepUp s.limit 2 1 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
          exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
      | some p =>
        rcases p with ⟨br, bm⟩
        dsimp only
        split
        · exact enterSteady_valid cfg s s.limit (some (curRate, curMetric)) .up 0 hv.conservation hv.ceilingValid hRate
        · dsimp only [effectiveCap]
          cases obl with
          | none =>
            dsimp only
            by_cases hcap : s.limit ≥ match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))
            · simp only [hcap, ↓reduceIte]
              exact enterSteady_valid cfg _ s.limit (some (curRate, curMetric)) .down 0 hv.conservation hce' hRate
            · simp only [hcap, ↓reduceIte]
              have hb := clampLimit_bounds cfg (stepUp s.limit 2 1 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
              exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
          | some bl =>
            dsimp only
            split
            · by_cases hcap : s.limit ≥ match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))
              · simp only [hcap, ↓reduceIte]
                exact enterSteady_valid cfg _ s.limit (some (curRate, curMetric)) .down 0 hv.conservation hce' hRate
              · simp only [hcap, ↓reduceIte]
                have hb := clampLimit_bounds cfg (rampStep s.limit bl curRate br (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
                exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
            · exact enterSteady_valid cfg _ bl none .down 0 hv.conservation hce' trivial
    | steady bl ob nxt ws =>
      have hpv := hv.phaseValid; rw [hp] at hpv
      cases ob with
      | none =>
        dsimp only [effectiveCap]
        split
        · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2, hRate⟩⟩
        · split
          · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
            exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2, hRate⟩⟩
          · split
            · have hb := clampLimit_bounds cfg (stepDn bl 4 5 cfg.minLimit)
              exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2, hRate⟩⟩
            · split
              · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
                exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2, hRate⟩⟩
              · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2, hRate⟩⟩
      | some p =>
        rcases p with ⟨b, bm⟩
        dsimp only
        split
        · exact enterSteady_valid cfg s s.limit (some (curRate, curMetric)) .up 0 hv.conservation hv.ceilingValid hRate
        · dsimp only [effectiveCap]
          have hnb : 1 ≤ max 1 ((curRate + b) / 2) := Nat.le_max_left 1 _
          split
          · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2.1, hnb⟩⟩
          · split
            · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
              exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2.1, hnb⟩⟩
            · split
              · have hb := clampLimit_bounds cfg (stepDn bl 4 5 cfg.minLimit)
                exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2.1, hnb⟩⟩
              · split
                · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
                  exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2.1, hnb⟩⟩
                · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, Nat.le_refl 0, hce', ⟨hpv.1, hpv.2.1, hnb⟩⟩
    | probe dir bl p openedAt =>
      rcases p with ⟨br, bm⟩
      have hpv := hv.phaseValid; rw [hp] at hpv
      dsimp only
      split
      · exact enterSteady_valid cfg s s.limit (some (curRate, curMetric)) .up 0 hv.conservation hv.ceilingValid hRate
      · dsimp only [effectiveCap]
        cases dir with
        | up =>
          dsimp only
          split
          · by_cases hre : 100 * curRate ≥ 116 * br ∧ (s.limit < match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))) ∧ (expireCeiling s.ov now).ceiling.isNone = true
            · simp only [hre]
              have hb := clampLimit_bounds cfg (rampStep s.limit bl curRate br (match (expireCeiling s.ov now).ceiling with | none => cfg.maxLimit | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))))
              exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
            · simp only [hre]
              exact enterSteady_valid cfg _ s.limit (some (curRate, curMetric)) .up 1 hv.conservation hce' hRate
          · exact enterSteady_valid cfg _ bl (some (br, bm)) .down 0 hv.conservation hce' hpv.2.2
        | down =>
          dsimp only
          split
          · have hanc : 1 ≤ max curRate br := Nat.le_trans hRate (Nat.le_max_left _ _)
            split
            · have hb := clampLimit_bounds cfg (stepDn s.limit 4 5 cfg.minLimit)
              exact ⟨hb.1, hb.2, hv.conservation, Nat.le_refl 0, hce', ⟨hv.limitLo, hv.limitHi, hanc⟩⟩
            · exact enterSteady_valid cfg _ s.limit (some (max curRate br, curMetric)) .up 0 hv.conservation hce' hanc
          · exact enterSteady_valid cfg _ bl (some (br, bm)) .up 0 hv.conservation hce' hpv.2.2

theorem valid_preserved_onComplete (cfg : Config) (s : State) (now : Nat) (out : Outcome)
    (ra jitter : Nat) (isRetry isCohort : Bool) (ev : EvalEvidence) (hv : ValidState cfg s) :
    ValidState cfg (onComplete cfg s now out ra jitter isRetry isCohort ev) := by
  unfold onComplete
  split
  · exact hv
  · rename_i hne
    have hv0 : ValidState cfg
        { s with
            inFlight := s.inFlight - 1
            completes := s.completes + 1
            pending := if isCohort then s.pending - 1 else s.pending
            phase := match s.phase with
              | .probe dir bl b _ => if s.inFlight ≥ s.limit then .probe dir bl b now else s.phase
              | p => p } := by
      refine ⟨hv.limitLo, hv.limitHi, ?_, ?_, hv.ceilingValid, ?_⟩
      · dsimp only; have hc := hv.conservation; omega
      · dsimp only; have hb := hv.pendingBound; split <;> omega
      · have hpv := hv.phaseValid
        cases hp : s.phase with
        | ramp _ _ _ => simpa [hp] using hpv
        | steady _ _ _ _ => simpa [hp] using hpv
        | probe dir bl b t =>
          rw [hp] at hpv
          by_cases hge : s.inFlight ≥ s.limit <;> simpa [hge] using hpv
    cases out with
    | clientError => exact valid_preserved_escapeStarvedProbe cfg _ now s.inFlight true hv0
    | rateLimited => exact valid_preserved_onOverload cfg _ now ra jitter true hv0
    | serverError =>
      dsimp only
      split
      · split
        · exact valid_preserved_onOverload cfg _ now 0 0 false ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.pendingBound, hv0.ceilingValid, hv0.phaseValid⟩
        · exact valid_preserved_escapeStarvedProbe cfg _ now s.inFlight true ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.pendingBound, hv0.ceilingValid, hv0.phaseValid⟩
      · exact valid_preserved_escapeStarvedProbe cfg _ now s.inFlight true hv0
    | success =>
      dsimp only
      let s1 : State :=
        { s with
            inFlight := s.inFlight - 1
            completes := s.completes + 1
            pending := if isCohort then s.pending - 1 else s.pending
            phase := match s.phase with
              | .probe dir bl b _ => if s.inFlight ≥ s.limit then .probe dir bl b now else s.phase
              | p => p
            ov := { s.ov with consecFresh5xx := 0 } }
      have hv1 : ValidState cfg s1 := ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.pendingBound, hv0.ceilingValid, hv0.phaseValid⟩
      split
      · exact valid_preserved_escapeStarvedProbe cfg s1 now s.inFlight true hv1
      · split
        · exact hv1
        · have he := valid_preserved_evaluateEpoch cfg s1 now ev hv1
          cases isCohort
          · exact valid_preserved_escapeStarvedProbe cfg _ now s.inFlight true he
          · exact he

/-- Combined inductive invariant: EVERY public event (`start`, `cancel`, `complete`, `notePause`,
`noteInputBound`) preserves `ValidState` (limit bounds, exclusive ceiling, `pending ≤ dispatched`, phase validity, and
attempt conservation `starts = completes + cancels + inFlight`). -/
theorem valid_state_preserved_by_step (cfg : Config) (s : State) (e : Event)
    (hv : ValidState cfg s) : ValidState cfg (step cfg s e) := by
  cases e with
  | start now atFull => exact valid_preserved_onStart cfg s now atFull hv
  | cancel now isCohort => exact valid_preserved_onCancel cfg s now isCohort hv
  | complete now out ra jitter isRetry isCohort ev =>
    exact valid_preserved_onComplete cfg s now out ra jitter isRetry isCohort ev hv
  | notePause now => exact valid_preserved_notePause cfg s now hv
  | noteInputBound now => exact valid_preserved_noteInputBound cfg s now hv

/-- Breaker outage `notePause` NEVER raises concurrency, clears drain/pace pauses, pacing tokens,
and consecutive 5xx, and clears ceiling whenever `ceilingFrom5xx = true` or `now < backoffUntil`. -/
theorem note_pause_monotone_and_clears (cfg : Config) (s : State) (now : Nat)
    (hv : ValidState cfg s) :
    (notePause cfg s now).limit ≤ s.limit ∧
      (notePause cfg s now).ov.drainPauseUntil = 0 ∧
      (notePause cfg s now).ov.paceUntil = 0 ∧
      (notePause cfg s now).ov.paceTokens = 0 ∧
      (notePause cfg s now).ov.consecFresh5xx = 0 ∧
      ((s.ov.ceilingFrom5xx = true ∨ now < s.ov.backoffUntil) →
        (notePause cfg s now).ov.ceiling = none ∧ (notePause cfg s now).ov.ceilingFrom5xx = false) := by
  have hlo := hv.limitLo
  have hhi := hv.limitHi
  have hclear : (s.ov.ceilingFrom5xx = true ∨ now < s.ov.backoffUntil) →
      (s.ov.ceilingFrom5xx || decide (now < s.ov.backoffUntil)) = true := by
    intro h
    rcases h with h5 | hbo
    · simp [h5]
    · simp [hbo]
  unfold notePause
  cases hp : s.phase with
  | probe dir bl b openedAt =>
    have hpv := hv.phaseValid; rw [hp] at hpv
    simp only [enterSteady, clampLimit]
    exact ⟨by omega, trivial, trivial, trivial, trivial, fun h => by simp [hclear h]⟩
  | ramp obl ob st =>
    cases obl with
    | none =>
      exact ⟨Nat.le_refl _, rfl, rfl, rfl, rfl, fun h => by simp [hclear h]⟩
    | some bl =>
      cases ob with
      | none =>
        exact ⟨Nat.le_refl _, rfl, rfl, rfl, rfl, fun h => by simp [hclear h]⟩
      | some b =>
        have hpv := hv.phaseValid; rw [hp] at hpv
        simp only [enterSteady, clampLimit]
        exact ⟨by omega, trivial, trivial, trivial, trivial, fun h => by simp [hclear h]⟩
  | steady _ _ _ _ =>
    exact ⟨Nat.le_refl _, rfl, rfl, rfl, rfl, fun h => by simp [hclear h]⟩

/-- Unconditional (all phases, including probes!): retried `serverError` completions NEVER
increment `consecFresh5xx` and NEVER set a ceiling or pause. -/
theorem fresh_error_cut_only_unconditional (cfg : Config) (s : State) (now ra jitter : Nat) (isCohort : Bool) :
    (onComplete cfg s now .serverError ra jitter true isCohort .notReady).ov = s.ov := by
  unfold onComplete
  split
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, escapeStarvedProbe]
    cases hp : s.phase with
    | ramp _ _ _ => rfl
    | steady _ _ _ _ => rfl
    | probe dir bl b openedAt =>
      by_cases hge : s.inFlight ≥ s.limit
      · simp [hge]
      · cases isCohort <;> simp [hge] <;> split <;> first | rfl | split <;> rfl

/-- Unconditional 429 drain-pause invariant: on BOTH the cut branch AND the coalesced early-return
branch, `backoffUntil` ALWAYS covers `drainPauseUntil`, closing the 5xx->429 double-cut window. -/
theorem overload_backoff_covers_drain_pause (cfg : Config) (s : State) (now rawRa jitter : Nat)
    (hPrior : s.ov.drainPauseUntil ≤ s.ov.backoffUntil) :
    (onOverload cfg s now rawRa jitter true).ov.drainPauseUntil ≤
      (onOverload cfg s now rawRa jitter true).ov.backoffUntil := by
  unfold onOverload
  have hcov : (applyDrainPause cfg s.ov s.limit now rawRa jitter true).drainPauseUntil ≤
      (applyDrainPause cfg s.ov s.limit now rawRa jitter true).backoffUntil := by
    unfold applyDrainPause
    by_cases h : now ≥ s.ov.drainPauseUntil
    · simp only [h, true_and, ↓reduceIte]; exact Nat.le_max_right _ _
    · simp only [h, and_false, ↓reduceIte]; exact hPrior
  by_cases hbo : now < s.ov.backoffUntil
  · simp only [hbo, ↓reduceIte]; exact hcov
  · simp only [hbo, ↓reduceIte, enterSteady]
    unfold expireCeiling
    cases hce : (applyDrainPause cfg s.ov s.limit now rawRa jitter true).ceiling with
    | none => exact Nat.le_max_right _ _
    | some _ =>
      by_cases hexp : now ≥ (applyDrainPause cfg s.ov s.limit now rawRa jitter true).ceilingUntil <;>
        simp only [hexp, ↓reduceIte] <;> exact Nat.le_max_right _ _

/-- Coalesced overload: a second overload inside `backoffUntil` NEVER double-cuts `limit`,
and preserves `phase` and `ceiling` (while monotonically maintaining `backoffUntil`). -/
theorem coalesced_overload_preserves_state (cfg : Config) (s : State) (now rawRa jitter : Nat)
    (is429 : Bool) (hBackoff : now < s.ov.backoffUntil) :
    (onOverload cfg s now rawRa jitter is429).limit = s.limit ∧
      (onOverload cfg s now rawRa jitter is429).phase = s.phase ∧
      (onOverload cfg s now rawRa jitter is429).ov.ceiling = s.ov.ceiling ∧
      s.ov.backoffUntil ≤ (onOverload cfg s now rawRa jitter is429).ov.backoffUntil := by
  unfold onOverload
  have hge := applyDrainPause_backoff_ge cfg s.ov s.limit now rawRa jitter is429
  have hce := applyDrainPause_ceiling cfg s.ov s.limit now rawRa jitter is429
  simp only [hBackoff, ↓reduceIte]
  exact ⟨trivial, trivial, hce, hge⟩

/-- End-to-end draining `probe_down` safety stated directly on `onComplete`: when a completion
arrives while `s.inFlight ≥ s.limit` (including the exact boundary `s.inFlight = s.limit` that
frees the first slot!), `onComplete` NEVER falsely aborts the active probe back to `steady`. -/
theorem draining_probe_never_falsely_aborts_onComplete (cfg : Config) (s : State) (now : Nat) (isCohort : Bool)
    (dir : Direction) (bl : Nat) (b : Baseline) (openedAt : Nat)
    (hPhase : s.phase = .probe dir bl b openedAt)
    (hDraining : s.inFlight ≥ s.limit)
    (hPos : s.limit ≥ 1) :
    (onComplete cfg s now .success 0 0 false isCohort .notReady).phase = .probe dir bl b now ∧
      (onComplete cfg s now .success 0 0 false isCohort .notReady).limit = s.limit := by
  unfold onComplete
  have hne : s.inFlight ≠ 0 := by omega
  simp only [hne, ↓reduceIte, hPhase, hDraining, escapeStarvedProbe, evaluateEpoch]
  split
  · exact ⟨rfl, rfl⟩
  · split
    · exact ⟨rfl, rfl⟩
    · cases isCohort <;> exact ⟨rfl, rfl⟩

/-- Starved-probe escape: once strictly below limit (`inFlight < limit`) with zero outstanding cohort
dispatches for `≥ starveProbeS`, `escapeStarvedProbe` exits cleanly back to `steady(baseLimit)`. -/
theorem starved_probe_escapes_cleanly (cfg : Config) (s : State) (now : Nat)
    (dir : Direction) (bl : Nat) (b : Baseline) (openedAt : Nat)
    (hPhase : s.phase = .probe dir bl b openedAt)
    (hBelow : s.inFlight < s.limit)
    (hZero : s.pending = 0)
    (hElapsed : now ≥ openedAt + cfg.starveProbeS) :
    (escapeStarvedProbe cfg s now s.inFlight true).phase =
      .steady (clampLimit cfg bl) (some b) dir 0 := by
  unfold escapeStarvedProbe
  have hNotGe : ¬ s.inFlight ≥ s.limit := by omega
  simp [hPhase, hNotGe, hZero, hElapsed, enterSteady]

/-- L6 formal guarantee: reverting from `ramp` on a flat same-metric reading ALWAYS clears
the ramp-era baseline (`none`) and resets `windowsSeen := 0`. -/
theorem ramp_revert_clears_baseline (cfg : Config) (s : State) (now curRate : Nat)
    (hRate : 1 ≤ curRate) (bl br : Nat) (m : Metric) (st : Bool)
    (hPhase : s.phase = .ramp (some bl) (some (br, m)) st)
    (hFlat : ¬ (100 * curRate ≥ 108 * br)) :
    (evaluateEpoch cfg s now (.ready curRate hRate m)).phase =
      .steady (clampLimit cfg bl) none .down 0 := by
  unfold evaluateEpoch
  simp [hPhase, hFlat, enterSteady, effectiveCap]

end Saturate.EventController
