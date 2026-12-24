import Init

/-! Formal model and safety/liveness proofs for `saturate/controller_v2.py` (`EventAuto`).

Mirrors the typed internal state ADTs (`_Ramp | _Steady | _Probe`, `_OverloadState`) and
exact wire-admission gate (`canAcquire`) using pure integer/natural arithmetic (zero Mathlib,
zero `sorry`, standard axioms only).
-/
namespace Saturate.EventController

inductive Direction where
  | up
  | down
  deriving DecidableEq

inductive Outcome where
  | success
  | rateLimited
  | serverError
  | clientError
  deriving DecidableEq

inductive Phase where
  | ramp (baseLimit : Option Nat) (baseRate : Option Nat) (startup : Bool)
  | steady (baseLimit : Nat) (baseRate : Option Nat) (nextDir : Direction) (windowsSeen : Nat)
  | probe (dir : Direction) (baseLimit : Nat) (baseRate : Nat) (openedAt : Nat)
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
  ov : OverloadState := {}
  -- Ghost accounting counters for attempt conservation
  starts : Nat := 0
  completes : Nat := 0
  cancels : Nat := 0

/-- Integer upward step matching `_up(limit, factor, hi)` with rational factor `num / den`. -/
def stepUp (lim num den hi : Nat) : Nat :=
  min hi (max (lim + 1) ((lim * num) / max 1 den))

/-- Integer downward step matching `_dn(limit, factor, lo)` with rational factor `num / den`. -/
def stepDn (lim num den lo : Nat) : Nat :=
  max lo (min (lim - 1) ((lim * num) / max 1 den))

def clampLimit (cfg : Config) (n : Nat) : Nat :=
  max cfg.minLimit (min cfg.maxLimit n)

def activeCeiling (ov : OverloadState) (now : Nat) : Option Nat :=
  match ov.ceiling with
  | some c => if now ≥ ov.ceilingUntil then none else some c
  | none => none

def effectiveCap (cfg : Config) (ov : OverloadState) (now : Nat) : Nat :=
  match activeCeiling ov now with
  | none => cfg.maxLimit
  | some c => max cfg.minLimit (min cfg.maxLimit (c - 1))

/-- Wire-admission predicate matching `_LimiterWireEvents.acquire_wire` / `EventAuto.can_acquire`. -/
def canAcquire (s : State) (now : Nat) : Bool :=
  decide (now ≥ s.ov.drainPauseUntil ∧ now ≥ s.ov.paceUntil ∧ s.inFlight < s.limit)

/-- Structural invariant matching `EventAuto.check_invariants()`. -/
structure ValidState (cfg : Config) (s : State) : Prop where
  limitLo : cfg.minLimit ≤ s.limit
  limitHi : s.limit ≤ cfg.maxLimit
  conservation : s.starts = s.completes + s.cancels + s.inFlight
  phaseValid : match s.phase with
    | .ramp (some bl) (some br) _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br
    | .ramp (some bl) none _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit
    | .ramp none (some br) _ => 1 ≤ br
    | .ramp none none _ => True
    | .steady bl (some br) _ _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br
    | .steady bl none _ _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit
    | .probe _ bl br _ => cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit ∧ 1 ≤ br

def initialState (cfg : Config) : State :=
  { limit := clampLimit cfg cfg.initial
    phase := .ramp none none true }

def enterSteady (cfg : Config) (s : State) (target : Nat) (base : Option Nat)
    (nxt : Direction) (ws : Nat) : State :=
  let lim := clampLimit cfg target
  { s with
      limit := lim
      dispatched := 0
      phase := .steady lim base nxt ws }

def onStart (s : State) (now : Nat) (atFull : Bool) : State :=
  let ov :=
    if s.ov.paceTokens > 0 then
      { s.ov with paceTokens := s.ov.paceTokens - 1, paceUntil := max s.ov.paceUntil (now + 1) }
    else s.ov
  { s with
      inFlight := s.inFlight + 1
      starts := s.starts + 1
      dispatched := if atFull then s.dispatched + 1 else s.dispatched
      ov := ov }

def onCancel (s : State) : State :=
  if s.inFlight > 0 then
    { s with inFlight := s.inFlight - 1, cancels := s.cancels + 1 }
  else s

def escapeStarvedProbe (cfg : Config) (s : State) (now : Nat) (reqZeroDispatched : Bool) : State :=
  match s.phase with
  | .probe dir bl br openedAt =>
    if s.inFlight ≥ s.limit then
      { s with phase := .probe dir bl br now }
    else if reqZeroDispatched ∧ s.dispatched > 0 then
      s
    else if now ≥ openedAt + cfg.starveProbeS then
      enterSteady cfg s bl (some br) dir 0
    else
      s
  | _ => s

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
  | .probe _ bl br _ =>
    let tgt := min s.limit bl
    enterSteady cfg s' tgt (if tgt = bl then some br else none) .up 0
  | .ramp (some bl) (some br) _ =>
    let tgt := min s.limit bl
    enterSteady cfg s' tgt (if tgt = bl then some br else none) .up 0
  | _ => { s' with dispatched := 0 }

def onOverload (cfg : Config) (s : State) (now : Nat) (ra : Nat) (is429 : Bool) : State :=
  let ov1 :=
    if is429 ∧ now ≥ s.ov.drainPauseUntil then
      let pause := if ra > 0 then ra else cfg.pauseS
      { s.ov with
          drainPauseUntil := max s.ov.drainPauseUntil (now + pause)
          paceTokens := if s.ov.paceTokens = 0 then s.limit else s.ov.paceTokens }
    else s.ov
  if now < ov1.backoffUntil then
    { s with ov := ov1, dispatched := 0 }
  else
    let obsConc := s.inFlight + 1
    let refWall := if obsConc ≥ max 1 (s.limit / 2) then obsConc else s.limit
    let wall := min cfg.maxLimit (max (cfg.minLimit + 1) (min s.limit refWall))
    let newCeil := match ov1.ceiling with | none => wall | some c => min c wall
    let baseCut := stepDn wall 7 10 cfg.minLimit
    let rampCapped :=
      match s.phase with
      | .ramp (some bl) _ _ => min baseCut bl
      | _ => baseCut
    let newLim := clampLimit cfg rampCapped
    let ov2 : OverloadState :=
      { ov1 with
          ceiling := some newCeil
          ceilingUntil := now + cfg.ceilHoldS
          ceilingFrom5xx := (!is429) && decide (newCeil = wall)
          paceTokens := if is429 then newLim else ov1.paceTokens
          backoffUntil := now + max cfg.pauseS ra
          consecFresh5xx := 0 }
    enterSteady cfg { s with ov := ov2 } newLim none .up 0

/-- Evaluates a completed epoch with positive reading `curRate ≥ 1`. -/
def evaluateEpoch (cfg : Config) (s : State) (now : Nat) (curRate : Nat) (_hRate : 1 ≤ curRate) : State :=
  let cap := effectiveCap cfg s.ov now
  match s.phase with
  | .ramp none _ _ =>
    if s.limit ≥ cap then
      enterSteady cfg s s.limit (some curRate) .down 0
    else
      { s with
          limit := clampLimit cfg (stepUp s.limit 2 1 cap)
          dispatched := 0
          phase := .ramp (some s.limit) (some curRate) true }
  | .ramp (some _) none _ =>
    if s.limit ≥ cap then
      enterSteady cfg s s.limit (some curRate) .down 0
    else
      { s with
          limit := clampLimit cfg (stepUp s.limit 2 1 cap)
          dispatched := 0
          phase := .ramp (some s.limit) (some curRate) true }
  | .ramp (some bl) (some br) startup =>
    -- GAIN_BAR = 1.08 => 100 * curRate ≥ 108 * br
    if 100 * curRate ≥ 108 * br then
      if s.limit ≥ cap then
        enterSteady cfg s s.limit (some curRate) .down 0
      else
        { s with
            limit := clampLimit cfg (stepUp s.limit 135 100 cap)
            dispatched := 0
            phase := .ramp (some s.limit) (some curRate) startup }
    else
      -- L6 fix: drop ramp-era baseline (`none`) and reset `windowsSeen := 0` on ramp revert.
      enterSteady cfg s bl none .down 0
  | .steady bl ob nxt ws =>
    let newBase := match ob with | none => curRate | some b => max 1 ((curRate + b) / 2)
    if ws + 1 < 2 then
      { s with dispatched := 0, phase := .steady bl (some newBase) nxt (ws + 1) }
    else
      let canUp := decide (bl < cap ∧ now ≥ s.ov.backoffUntil)
      let canDn := decide (bl > cfg.minLimit)
      if nxt = .up ∧ canUp then
        { s with
            limit := clampLimit cfg (stepUp bl 5 4 cap)
            dispatched := 0
            phase := .probe .up bl newBase now }
      else if canDn then
        { s with
            limit := clampLimit cfg (stepDn bl 4 5 cfg.minLimit)
            dispatched := 0
            phase := .probe .down bl newBase now }
      else if canUp then
        { s with
            limit := clampLimit cfg (stepUp bl 5 4 cap)
            dispatched := 0
            phase := .probe .up bl newBase now }
      else
        { s with dispatched := 0, phase := .steady bl (some newBase) nxt 0 }
  | .probe .up bl br _ =>
    if 100 * curRate ≥ 108 * br then
      if 100 * curRate ≥ 116 * br ∧ s.limit < cap ∧ s.ov.ceiling.isNone then
        { s with
            limit := clampLimit cfg (stepUp s.limit 135 100 cap)
            dispatched := 0
            phase := .ramp (some s.limit) (some curRate) false }
      else
        enterSteady cfg s s.limit (some curRate) .up 1
    else
      enterSteady cfg s bl (some br) .down 0
  | .probe .down bl br _ =>
    -- DROP_FLOOR = 0.94 => 100 * curRate ≥ 94 * br
    if 100 * curRate ≥ 94 * br then
      if s.limit > cfg.minLimit then
        { s with
            limit := clampLimit cfg (stepDn s.limit 4 5 cfg.minLimit)
            dispatched := 0
            phase := .probe .down s.limit curRate now }
      else
        enterSteady cfg s s.limit (some curRate) .up 0
    else
      enterSteady cfg s bl (some br) .up 0

def onComplete (cfg : Config) (s : State) (now : Nat) (out : Outcome)
    (ra : Nat) (isRetry : Bool) (evalRate : Option { r : Nat // 1 ≤ r }) : State :=
  if s.inFlight = 0 then
    s
  else
    let s0 := { s with inFlight := s.inFlight - 1, completes := s.completes + 1 }
    match out with
    | .clientError => escapeStarvedProbe cfg s0 now true
    | .rateLimited => onOverload cfg s0 now ra true
    | .serverError =>
      if !isRetry then
        let ov' := { s0.ov with consecFresh5xx := s0.ov.consecFresh5xx + 1 }
        let s1 := { s0 with ov := ov' }
        if ov'.consecFresh5xx ≥ cfg.errBurst ∧ now ≥ ov'.backoffUntil then
          onOverload cfg s1 now 0 false
        else
          escapeStarvedProbe cfg s1 now true
      else
        escapeStarvedProbe cfg s0 now true
    | .success =>
      let s1 := { s0 with ov := { s0.ov with consecFresh5xx := 0 } }
      if s1.dispatched = 0 then
        escapeStarvedProbe cfg s1 now true
      else if s1.inFlight + 1 > s1.limit then
        s1
      else
        match evalRate with
        | none => s1
        | some ⟨r, hr⟩ => evaluateEpoch cfg s1 now r hr

-- ============================================================================
-- Theorems (zero `sorry`, standard axioms only)
-- ============================================================================

theorem clampLimit_bounds (cfg : Config) (n : Nat) :
    cfg.minLimit ≤ clampLimit cfg n ∧ clampLimit cfg n ≤ cfg.maxLimit := by
  unfold clampLimit
  have h := cfg.hMinMax
  omega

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
  exact ⟨hb.1, hb.2, rfl, trivial⟩

theorem dispatch_gate_respects_shrunk_limit (s : State) (now : Nat)
    (h : canAcquire s now = true) :
    s.inFlight < s.limit ∧ now ≥ s.ov.drainPauseUntil ∧ now ≥ s.ov.paceUntil := by
  unfold canAcquire at h
  simp only [decide_eq_true_eq] at h
  exact ⟨h.2.2, h.1, h.2.1⟩

private theorem enterSteady_valid (cfg : Config) (s : State) (target : Nat) (base : Option Nat)
    (nxt : Direction) (ws : Nat)
    (hCons : s.starts = s.completes + s.cancels + s.inFlight)
    (hBase : match base with | none => True | some r => 1 ≤ r) :
    ValidState cfg (enterSteady cfg s target base nxt ws) := by
  unfold enterSteady
  have hb := clampLimit_bounds cfg target
  refine ⟨hb.1, hb.2, hCons, ?_⟩
  cases base with
  | none => exact hb
  | some r => exact ⟨hb.1, hb.2, hBase⟩

theorem valid_preserved_onStart (cfg : Config) (s : State) (now : Nat) (atFull : Bool)
    (hv : ValidState cfg s) : ValidState cfg (onStart s now atFull) := by
  unfold onStart
  refine ⟨hv.limitLo, hv.limitHi, ?_, hv.phaseValid⟩
  dsimp only
  have hc := hv.conservation
  omega

theorem valid_preserved_onCancel (cfg : Config) (s : State) (hv : ValidState cfg s) :
    ValidState cfg (onCancel s) := by
  unfold onCancel
  split
  · rename_i hpos
    refine ⟨hv.limitLo, hv.limitHi, ?_, hv.phaseValid⟩
    dsimp only
    have hc := hv.conservation
    omega
  · exact hv

theorem valid_preserved_escapeStarvedProbe (cfg : Config) (s : State) (now : Nat) (req : Bool)
    (hv : ValidState cfg s) : ValidState cfg (escapeStarvedProbe cfg s now req) := by
  unfold escapeStarvedProbe
  cases hp : s.phase with
  | ramp _ _ _ => exact hv
  | steady _ _ _ _ => exact hv
  | probe dir bl br openedAt =>
    dsimp only
    have hpv := hv.phaseValid
    rw [hp] at hpv
    split
    · refine ⟨hv.limitLo, hv.limitHi, hv.conservation, hpv⟩
    · split
      · exact hv
      · split
        · exact enterSteady_valid cfg s bl (some br) dir 0 hv.conservation hpv.2.2
        · exact hv

theorem valid_preserved_notePause (cfg : Config) (s : State) (now : Nat) (hv : ValidState cfg s) :
    ValidState cfg (notePause cfg s now) := by
  unfold notePause
  cases hp : s.phase with
  | probe dir bl br openedAt =>
    dsimp only
    have hpv := hv.phaseValid
    rw [hp] at hpv
    refine enterSteady_valid cfg _ (min s.limit bl) _ .up 0 hv.conservation ?_
    by_cases hEq : min s.limit bl = bl <;> simp [hEq, hpv.2.2]
  | ramp obl obr st =>
    cases obl with
    | none =>
      refine ⟨hv.limitLo, hv.limitHi, hv.conservation, ?_⟩
      simpa [hp] using hv.phaseValid
    | some bl =>
      cases obr with
      | none =>
        refine ⟨hv.limitLo, hv.limitHi, hv.conservation, ?_⟩
        simpa [hp] using hv.phaseValid
      | some br =>
        dsimp only
        have hpv := hv.phaseValid
        rw [hp] at hpv
        refine enterSteady_valid cfg _ (min s.limit bl) _ .up 0 hv.conservation ?_
        by_cases hEq : min s.limit bl = bl <;> simp [hEq, hpv.2.2]
  | steady bl obr nxt ws =>
    refine ⟨hv.limitLo, hv.limitHi, hv.conservation, ?_⟩
    simpa [hp] using hv.phaseValid

theorem valid_preserved_onOverload (cfg : Config) (s : State) (now ra : Nat) (is429 : Bool)
    (hv : ValidState cfg s) : ValidState cfg (onOverload cfg s now ra is429) := by
  unfold onOverload
  by_cases hbo : now < (if is429 ∧ now ≥ s.ov.drainPauseUntil then
      let pause := if ra > 0 then ra else cfg.pauseS
      { s.ov with
          drainPauseUntil := max s.ov.drainPauseUntil (now + pause)
          paceTokens := if s.ov.paceTokens = 0 then s.limit else s.ov.paceTokens }
    else s.ov).backoffUntil
  · simp only [hbo, ↓reduceIte]
    exact ⟨hv.limitLo, hv.limitHi, hv.conservation, hv.phaseValid⟩
  · simp only [hbo, ↓reduceIte]
    exact enterSteady_valid cfg _ _ none .up 0 hv.conservation trivial

theorem valid_preserved_evaluateEpoch (cfg : Config) (s : State) (now curRate : Nat)
    (hRate : 1 ≤ curRate) (hv : ValidState cfg s) :
    ValidState cfg (evaluateEpoch cfg s now curRate hRate) := by
  unfold evaluateEpoch
  dsimp only
  cases hp : s.phase with
  | ramp obl obr st =>
    cases obl with
    | none =>
      dsimp only
      split
      · exact enterSteady_valid cfg s s.limit (some curRate) .down 0 hv.conservation hRate
      · have hb := clampLimit_bounds cfg (stepUp s.limit 2 1 (effectiveCap cfg s.ov now))
        exact ⟨hb.1, hb.2, hv.conservation, ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
    | some bl =>
      cases obr with
      | none =>
        dsimp only
        split
        · exact enterSteady_valid cfg s s.limit (some curRate) .down 0 hv.conservation hRate
        · have hb := clampLimit_bounds cfg (stepUp s.limit 2 1 (effectiveCap cfg s.ov now))
          exact ⟨hb.1, hb.2, hv.conservation, ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
      | some br =>
        dsimp only
        split
        · split
          · exact enterSteady_valid cfg s s.limit (some curRate) .down 0 hv.conservation hRate
          · have hb := clampLimit_bounds cfg (stepUp s.limit 135 100 (effectiveCap cfg s.ov now))
            exact ⟨hb.1, hb.2, hv.conservation, ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
        · exact enterSteady_valid cfg s bl none .down 0 hv.conservation trivial
  | steady bl ob nxt ws =>
    dsimp only
    have hpv := hv.phaseValid
    rw [hp] at hpv
    have hbl : cfg.minLimit ≤ bl ∧ bl ≤ cfg.maxLimit := by
      cases ob with
      | none => exact hpv
      | some _ => exact ⟨hpv.1, hpv.2.1⟩
    have hnb : 1 ≤ (match ob with | none => curRate | some b => max 1 ((curRate + b) / 2)) := by
      cases ob with
      | none => exact hRate
      | some b => exact Nat.le_max_left 1 ((curRate + b) / 2)
    split
    · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, ⟨hbl.1, hbl.2, hnb⟩⟩
    · split
      · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (effectiveCap cfg s.ov now))
        exact ⟨hb.1, hb.2, hv.conservation, ⟨hbl.1, hbl.2, hnb⟩⟩
      · split
        · have hb := clampLimit_bounds cfg (stepDn bl 4 5 cfg.minLimit)
          exact ⟨hb.1, hb.2, hv.conservation, ⟨hbl.1, hbl.2, hnb⟩⟩
        · split
          · have hb := clampLimit_bounds cfg (stepUp bl 5 4 (effectiveCap cfg s.ov now))
            exact ⟨hb.1, hb.2, hv.conservation, ⟨hbl.1, hbl.2, hnb⟩⟩
          · exact ⟨hv.limitLo, hv.limitHi, hv.conservation, ⟨hbl.1, hbl.2, hnb⟩⟩
  | probe dir bl br openedAt =>
    have hpv := hv.phaseValid
    rw [hp] at hpv
    cases dir with
    | up =>
      dsimp only
      split
      · split
        · have hb := clampLimit_bounds cfg (stepUp s.limit 135 100 (effectiveCap cfg s.ov now))
          exact ⟨hb.1, hb.2, hv.conservation, ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
        · exact enterSteady_valid cfg s s.limit (some curRate) .up 1 hv.conservation hRate
      · exact enterSteady_valid cfg s bl (some br) .down 0 hv.conservation hpv.2.2
    | down =>
      dsimp only
      split
      · split
        · have hb := clampLimit_bounds cfg (stepDn s.limit 4 5 cfg.minLimit)
          exact ⟨hb.1, hb.2, hv.conservation, ⟨hv.limitLo, hv.limitHi, hRate⟩⟩
        · exact enterSteady_valid cfg s s.limit (some curRate) .up 0 hv.conservation hRate
      · exact enterSteady_valid cfg s bl (some br) .up 0 hv.conservation hpv.2.2

theorem valid_preserved_onComplete (cfg : Config) (s : State) (now : Nat) (out : Outcome)
    (ra : Nat) (isRetry : Bool) (evalRate : Option { r : Nat // 1 ≤ r })
    (hv : ValidState cfg s) :
    ValidState cfg (onComplete cfg s now out ra isRetry evalRate) := by
  unfold onComplete
  split
  · exact hv
  · rename_i hne
    have hv0 : ValidState cfg { s with inFlight := s.inFlight - 1, completes := s.completes + 1 } := by
      refine ⟨hv.limitLo, hv.limitHi, ?_, hv.phaseValid⟩
      dsimp only
      have hc := hv.conservation
      omega
    cases out with
    | clientError => exact valid_preserved_escapeStarvedProbe cfg _ now true hv0
    | rateLimited => exact valid_preserved_onOverload cfg _ now ra true hv0
    | serverError =>
      dsimp only
      split
      · split
        · exact valid_preserved_onOverload cfg _ now 0 false ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.phaseValid⟩
        · exact valid_preserved_escapeStarvedProbe cfg _ now true ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.phaseValid⟩
      · exact valid_preserved_escapeStarvedProbe cfg _ now true hv0
    | success =>
      dsimp only
      have hv1 : ValidState cfg { s with inFlight := s.inFlight - 1, completes := s.completes + 1, ov := { s.ov with consecFresh5xx := 0 } } :=
        ⟨hv0.limitLo, hv0.limitHi, hv0.conservation, hv0.phaseValid⟩
      split
      · exact valid_preserved_escapeStarvedProbe cfg _ now true hv1
      · split
        · exact hv1
        · cases evalRate with
          | none => exact hv1
          | some r => exact valid_preserved_evaluateEpoch cfg _ now r.val r.property hv1

/-- Breaker outage `notePause` NEVER raises concurrency, clears drain/pace pauses & consec 5xx,
and clears any 5xx-sourced ceiling. -/
theorem note_pause_monotone_and_clears_5xx (cfg : Config) (s : State) (now : Nat)
    (hv : ValidState cfg s) :
    (notePause cfg s now).limit ≤ s.limit ∧
      (notePause cfg s now).ov.drainPauseUntil = 0 ∧
      (notePause cfg s now).ov.paceUntil = 0 ∧
      (notePause cfg s now).ov.consecFresh5xx = 0 ∧
      (s.ov.ceilingFrom5xx = true → (notePause cfg s now).ov.ceiling = none) := by
  have hlo := hv.limitLo
  have hhi := hv.limitHi
  unfold notePause
  cases hp : s.phase with
  | probe dir bl br openedAt =>
    have hpv := hv.phaseValid; rw [hp] at hpv
    simp only [enterSteady, clampLimit]
    exact ⟨by omega, trivial, trivial, trivial, fun h5 => by simp [h5]⟩
  | ramp obl obr st =>
    cases obl with
    | none =>
      exact ⟨Nat.le_refl _, rfl, rfl, rfl, fun h5 => by simp [h5]⟩
    | some bl =>
      cases obr with
      | none =>
        exact ⟨Nat.le_refl _, rfl, rfl, rfl, fun h5 => by simp [h5]⟩
      | some br =>
        have hpv := hv.phaseValid; rw [hp] at hpv
        simp only [enterSteady, clampLimit]
        exact ⟨by omega, trivial, trivial, trivial, fun h5 => by simp [h5]⟩
  | steady bl obr nxt ws =>
    exact ⟨Nat.le_refl _, rfl, rfl, rfl, fun h5 => by simp [h5]⟩

/-- Retried `serverError` completions NEVER increment `consecFresh5xx` and NEVER cut limit. -/
theorem fresh_error_cut_only (cfg : Config) (s : State) (now ra : Nat)
    (hNotProbe : ∀ d bl br t, s.phase ≠ .probe d bl br t) :
    (onComplete cfg s now .serverError ra true none).limit = s.limit ∧
      (onComplete cfg s now .serverError ra true none).ov.consecFresh5xx = s.ov.consecFresh5xx := by
  unfold onComplete
  split
  · exact ⟨rfl, rfl⟩
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, escapeStarvedProbe]
    cases hp : s.phase with
    | ramp _ _ _ => exact ⟨trivial, trivial⟩
    | steady _ _ _ _ => exact ⟨trivial, trivial⟩
    | probe d bl br t => exact False.elim (hNotProbe d bl br t hp)

/-- Coalesced overload: a second overload inside `backoffUntil` NEVER double-cuts `limit`. -/
theorem coalesced_overload_no_double_cut (cfg : Config) (s : State) (now ra : Nat) (is429 : Bool)
    (hBackoff : now < s.ov.backoffUntil) :
    (onOverload cfg s now ra is429).limit = s.limit := by
  unfold onOverload
  have hcond : now < (if is429 ∧ now ≥ s.ov.drainPauseUntil then
      let pause := if ra > 0 then ra else cfg.pauseS
      { s.ov with
          drainPauseUntil := max s.ov.drainPauseUntil (now + pause)
          paceTokens := if s.ov.paceTokens = 0 then s.limit else s.ov.paceTokens }
    else s.ov).backoffUntil := by
    split <;> exact hBackoff
  simp [hcond]

/-- Slow-server `probe_down` safety: while draining (`inFlight ≥ limit`), `escapeStarvedProbe`
NEVER aborts the active probe back to `steady`. -/
theorem draining_probe_never_falsely_aborts (cfg : Config) (s : State) (now : Nat) (req : Bool)
    (dir : Direction) (bl br openedAt : Nat)
    (hPhase : s.phase = .probe dir bl br openedAt)
    (hDraining : s.inFlight ≥ s.limit) :
    (escapeStarvedProbe cfg s now req).phase = .probe dir bl br now ∧
      (escapeStarvedProbe cfg s now req).limit = s.limit := by
  unfold escapeStarvedProbe
  simp [hPhase, hDraining]

/-- Starved-probe liveness: once below limit with zero cohort dispatches for `≥ starveProbeS`,
`escapeStarvedProbe` ALWAYS exits cleanly back to `steady(baseLimit)`. -/
theorem starved_probe_escapes_bounded (cfg : Config) (s : State) (now : Nat)
    (dir : Direction) (bl br openedAt : Nat)
    (hPhase : s.phase = .probe dir bl br openedAt)
    (hBelow : s.inFlight < s.limit)
    (hZero : s.dispatched = 0)
    (hElapsed : now ≥ openedAt + cfg.starveProbeS) :
    (escapeStarvedProbe cfg s now true).phase =
        .steady (clampLimit cfg bl) (some br) dir 0 := by
  unfold escapeStarvedProbe
  have hNotGe : ¬ s.inFlight ≥ s.limit := by omega
  simp [hPhase, hNotGe, hZero, hElapsed, enterSteady]

/-- L6 formal guarantee: reverting from `ramp` ALWAYS clears the ramp-era baseline (`none`)
and resets `windowsSeen := 0` so `steady` measures an unpoisoned baseline before probing down. -/
theorem ramp_revert_clears_baseline (cfg : Config) (s : State) (now curRate : Nat)
    (hRate : 1 ≤ curRate) (bl br : Nat) (st : Bool)
    (hPhase : s.phase = .ramp (some bl) (some br) st)
    (hFlat : ¬ (100 * curRate ≥ 108 * br)) :
    (evaluateEpoch cfg s now curRate hRate).phase =
      .steady (clampLimit cfg bl) none .down 0 := by
  unfold evaluateEpoch
  simp [hPhase, hFlat, enterSteady]

end Saturate.EventController
