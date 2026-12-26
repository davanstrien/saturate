/-
  Lean 4 formalization of the pure state machines in `saturate/controller.py`.

  controller.py: Obs (48-67), State and phases (96-208), occupancy and parking
  (211-237), below/above (240-245), MOVES (269), note_pause and clamp (328-351),
  patience, settle, cut, evidence (353-411), keepSamples and observe (417-530),
  cutForBackpressure (533-545), trialInconclusive and judgeTrial (548-599),
  openTrial (602-670), step (673-714).

  Numeric abstraction: Python uses IEEE-754 floats for ticks, latencies, and throughput
  ratios. Here clocks/ticks/latencies are non-negative integer seconds (`Nat`) and ratios
  are compared by exact cross-multiplication over `Nat`; `round` in `_open_trial` is
  modeled by `applyMove` (nearest integer, ties to even). The random jitter draw in
  `_open_trial` is an explicit pure input `roll : Nat` (the value `Auto.rng.randint(0, 4)`);
  all safety invariants hold for every `roll`.
-/
import Init

namespace Saturate.Controller

def MAX_SAMPLES : Nat := 16
def MAX_EVIDENCE_TICKS : Nat := 1024
def MAX_BACKOFF : Nat := 32
def JITTER_TICKS : Nat := 4
def BP_CEILING_RELEASE_S : Nat := 300
def TICK_S : Nat := 2

inductive TokenMetric where
  | completion
  | prompt
  | rows
  deriving DecidableEq, Repr

inductive Reason where
  | hold
  | holdAck
  | holdBreaker
  | holdCooldown
  | holdInputBound
  | holdKept
  | holdParked
  | holdPlateau
  | holdJitter
  | holdCeiling
  | holdFloor
  | holdUnderused
  | cutBp
  | cutStall
  | revert
  | trialUp
  | trialDown
  | trialInconclusive
  deriving DecidableEq, Repr

/-- Scaled moves `MOVES = (2.0, 4.0, 0.5, 1.5, 0.75, 1.25, 0.875)` represented as
numerators over 8.  `moveNum m / 8` is the exact factor. -/
def moveNum (move : Nat) : Nat :=
  match move % 7 with
  | 0 => 16   -- 2.0
  | 1 => 32   -- 4.0
  | 2 => 4    -- 0.5
  | 3 => 12   -- 1.5
  | 4 => 6    -- 0.75
  | 5 => 10   -- 1.25
  | _ => 7    -- 0.875

def moveUp (move : Nat) : Bool := decide (8 < moveNum move)
def moveDown (move : Nat) : Bool := decide (moveNum move < 8)

theorem moveNum_ne_eight (m : Nat) : moveNum m ≠ 8 := by
  unfold moveNum
  split <;> decide

theorem moveUp_or_down (m : Nat) : moveUp m = true ∨ moveDown m = true := by
  have hn := moveNum_ne_eight m
  by_cases h : 8 < moveNum m
  · left; simp [moveUp, h]
  · right
    have h2 : moveNum m < 8 := by omega
    simp [moveDown, h2]

theorem moveUp_not_down (m : Nat) : moveUp m = true → moveDown m = false := by
  unfold moveUp moveDown moveNum
  split <;> decide

theorem moveDown_not_up (m : Nat) : moveDown m = true → moveUp m = false := by
  unfold moveUp moveDown moveNum
  split <;> decide

structure Config where
  minLimit : Nat
  maxLimit : Nat
  stallTicks : Nat := 3
  improveNum : Nat := 105
  improveDen : Nat := 100
  bpFracNum : Nat := 5
  bpFracDen : Nat := 100
  efficiencyImproveNum : Nat := 110
  efficiencyImproveDen : Nat := 100
  deriving DecidableEq, Repr

def Config.WellFormed (cfg : Config) : Prop :=
  1 ≤ cfg.minLimit ∧ cfg.minLimit ≤ cfg.maxLimit

structure Obs where
  inflight : Nat := 0
  backpressure : Nat := 0
  successes : Nat := 0
  cleanSuccesses : Option Nat := none
  inputBound : Bool := false
  tokS : Option Nat := none
  tokMetric : Option TokenMetric := none
  latency : Option Nat := none
  latencyP90 : Option Nat := none
  oldest : Option Nat := none
  tick : Nat := TICK_S -- result of _tick, after the fallback for None or zero
  active : Option Nat := none
  peakActive : Option Nat := none
  oldestActive : Option Nat := none
  activeRetries : Nat := 0
  deriving DecidableEq, Repr

structure Sample where
  clock : Nat
  tokS : Option Nat
  completions : Nat
  dt : Nat := TICK_S
  metric : TokenMetric := .rows
  cleanCompletions : Nat := 0
  deriving DecidableEq, Repr

/-- Abstract form of `Reading`: we retain the metric identity, weighted token sum, and the exact
completion/time totals so `ratio` comparisons are exact rational comparisons. -/
structure Reading where
  tokDt : Option Nat
  completions : Nat
  dt : Nat
  metric : TokenMetric := .rows
  deriving DecidableEq, Repr

def Reading.nothing (r : Reading) : Bool := r.completions == 0

inductive Ratio where
  | finite (num den : Nat)
  | inf
  deriving DecidableEq, Repr

def ratioGeThreshold (r : Ratio) (num den : Nat) : Bool :=
  match r with
  | .inf => true
  | .finite n d => if d == 0 then num == 0 else decide (n * den ≥ num * d)

def rowsRatio (a b : Reading) : Ratio :=
  if b.completions == 0 then .inf else .finite (a.completions * b.dt) (b.completions * a.dt)

def Reading.ratio (a b : Reading) : Ratio :=
  if a.metric != .rows && a.metric == b.metric then
    match a.tokDt, b.tokDt with
    | some x, some y => if x > 0 && y > 0 then .finite (x * b.dt) (y * a.dt) else rowsRatio a b
    | _, _ => rowsRatio a b
  else rowsRatio a b

structure Steady where
  waits : Nat := 0
  backoff : Nat := 1
  move : Nat := 0
  anchor : Option Reading := none
  jitter : Option Nat := none
  deriving DecidableEq, Repr

def Steady.default : Steady := {}

structure Trial where
  origin : Nat
  ref : Reading
  opened : Nat
  widenNum : Nat
  widenDen : Nat
  move : Nat
  backoff : Nat
  latency : Nat := 0
  inconclusiveLatency : Nat := 0
  ticks : Nat := 0
  underused : Nat := 0
  deriving DecidableEq, Repr

structure Settling where
  since : Nat
  drainUntil : Nat
  continuation : Steady
  deriving DecidableEq, Repr

inductive Phase where
  | steady (s : Steady)
  | trial (t : Trial)
  | settling (s : Settling)
  deriving DecidableEq, Repr

structure Ceiling where
  limit : Nat
  met : Nat
  stepped : Bool := false
  deriving DecidableEq, Repr

structure State where
  clock : Nat := 0
  phase : Phase := .steady Steady.default
  ceiling : Option Ceiling := none
  seenCeiling : Option Ceiling := none
  samples : List Sample := []
  latency : Option Nat := none
  latencyP90 : Option Nat := none
  silent : Nat := 0
  stallArmed : Bool := false
  deriving DecidableEq, Repr

abbrev Decision := Nat × Reason × State

/-! ### Move arithmetic and clamping -/

def below (ceiling : Nat) : Nat :=
  ceiling - max 1 (ceiling / 8)

def above (ceiling : Nat) : Nat :=
  max (ceiling + 1) (ceiling * 9 / 8)

def applyMove (limit move : Nat) : Nat :=
  let num := moveNum move
  let x := limit * num
  let rounded := if x % 16 == 4 then x / 8 else (x + 4) / 8
  if 8 < num then max (limit + 1) rounded
  else min (limit - 1) rounded

def clampTop (cfg : Config) (st : State) : Nat :=
  match st.ceiling with
  | none => cfg.maxLimit
  | some c => min cfg.maxLimit (below c.limit)

/-- `clamp` in `saturate/controller.py`: keep within `[min_limit, max_limit]` and below any
active backpressure ceiling; `min_limit` wins. -/
def clamp (cfg : Config) (st : State) (n : Nat) : Nat :=
  max cfg.minLimit (min (clampTop cfg st) n)

theorem clamp_ge_min (cfg : Config) (st : State) (n : Nat) :
    cfg.minLimit ≤ clamp cfg st n := by
  unfold clamp
  exact Nat.le_max_left _ _

theorem clampTop_le_max (cfg : Config) (st : State) : clampTop cfg st ≤ cfg.maxLimit := by
  unfold clampTop
  cases st.ceiling with
  | none => exact Nat.le_refl _
  | some c => exact Nat.min_le_left _ _

theorem clamp_le_max (cfg : Config) (hcfg : cfg.WellFormed) (st : State) (n : Nat) :
    clamp cfg st n ≤ cfg.maxLimit := by
  obtain ⟨hmin, hmax⟩ := hcfg
  unfold clamp
  apply Nat.max_le.mpr
  constructor
  · exact hmax
  · exact Nat.le_trans (Nat.min_le_left _ _) (clampTop_le_max cfg st)

theorem clamp_ceiling (cfg : Config) (st : State) (c : Ceiling)
    (hc : st.ceiling = some c) (n : Nat) :
    clamp cfg st n ≤ max cfg.minLimit (below c.limit) := by
  unfold clamp clampTop
  rw [hc]
  apply Nat.max_le.mpr
  constructor
  · exact Nat.le_max_left _ _
  · exact Nat.le_trans
      (Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _))
      (Nat.le_max_right _ _)

theorem clamp_eq_of_none_ceiling (cfg : Config) (st : State)
    (h : st.ceiling = none) (n : Nat) :
    clamp cfg st n = max cfg.minLimit (min cfg.maxLimit n) := by
  unfold clamp clampTop
  rw [h]

/-! ### Valid-state invariant -/

def SteadyValid (s : Steady) : Prop :=
  1 ≤ s.backoff ∧ s.backoff ≤ MAX_BACKOFF ∧
  (s.backoff = 1 → s.jitter = none) ∧
  (∀ j, s.jitter = some j → s.backoff > 1 ∧ s.waits + 1 ≥ s.backoff) ∧
  (∀ r, s.anchor = some r → moveDown s.move = true)

def TrialValid (cfg : Config) (t : Trial) (limit : Nat) : Prop :=
  t.origin ≠ limit ∧
  1 ≤ t.backoff ∧ t.backoff ≤ MAX_BACKOFF ∧
  cfg.minLimit ≤ t.origin ∧ t.origin ≤ cfg.maxLimit ∧
  ((limit > t.origin) ↔ moveUp t.move = true) ∧
  ((limit < t.origin) ↔ moveDown t.move = true)

def SettlingValid (s : Settling) : Prop :=
  1 ≤ s.continuation.backoff ∧ s.continuation.backoff ≤ MAX_BACKOFF ∧
  s.continuation.waits < s.continuation.backoff ∧
  s.continuation.jitter = none ∧
  s.continuation.anchor = none

def ActiveCeilingValid (cfg : Config) (st : State) (limit : Nat) : Prop :=
  match st.ceiling with
  | none => True
  | some c => cfg.minLimit ≤ c.limit ∧ limit ≤ max cfg.minLimit (below c.limit)

/-- Inductive safety invariant for an `Auto` state at admission window `limit`.

The final conjunct `samples_stall_armed` is an auxiliary reachability strengthening needed
because `_open_trial` may open a `Trial` from evidence accumulated on an earlier tick; a
positive-completion sample always set `stall_armed = true` on that tick.  Without it, the
listed Trial `stall_armed = true` clause is not inductive over arbitrary states satisfying
only the other clauses. -/
def ValidState (cfg : Config) (st : State) (limit : Nat) : Prop :=
  cfg.WellFormed ∧
  cfg.minLimit ≤ limit ∧ limit ≤ cfg.maxLimit ∧
  ActiveCeilingValid cfg st limit ∧
  st.samples.length ≤ MAX_EVIDENCE_TICKS ∧
  (∀ s ∈ st.samples, s.completions > 0 → st.stallArmed = true) ∧
  (match st.phase with
   | .steady s => SteadyValid s
   | .trial t => TrialValid cfg t limit ∧ st.stallArmed = true
   | .settling s => SettlingValid s ∧ st.samples = [])

theorem ValidState.wf (h : ValidState cfg st limit) : cfg.WellFormed := h.1
theorem ValidState.limit_low (h : ValidState cfg st limit) : cfg.minLimit ≤ limit := h.2.1
theorem ValidState.limit_high (h : ValidState cfg st limit) : limit ≤ cfg.maxLimit := h.2.2.1
theorem ValidState.ceiling (h : ValidState cfg st limit) : ActiveCeilingValid cfg st limit := h.2.2.2.1
theorem ValidState.samples_len (h : ValidState cfg st limit) : st.samples.length ≤ MAX_EVIDENCE_TICKS := h.2.2.2.2.1
theorem ValidState.samples_stall (h : ValidState cfg st limit) :
    ∀ s ∈ st.samples, s.completions > 0 → st.stallArmed = true := h.2.2.2.2.2.1
theorem ValidState.phase_valid (h : ValidState cfg st limit) :
    match st.phase with
    | .steady s => SteadyValid s
    | .trial t => TrialValid cfg t limit ∧ st.stallArmed = true
    | .settling s => SettlingValid s ∧ st.samples = [] := h.2.2.2.2.2.2
theorem ValidState.settling_samples_empty (h : ValidState cfg st limit)
    (hph : st.phase = .settling s) : st.samples = [] := by
  have hp := h.phase_valid
  rw [hph] at hp
  exact hp.2

/-! ### Observations, samples, and evidence -/

def orOpt {α : Type} : Option α → Option α → Option α
  | some x, _ => some x
  | none, b => b

def isParked (obs : Obs) : Bool :=
  match obs.active with
  | none => false
  | some a =>
    if obs.successes > 0 then false
    else if a == 0 then true
    else
      decide (obs.activeRetries ≥ a) &&
        (match obs.oldestActive with
         | some o => decide (o < obs.tick)
         | none => false)

def wireOccupancy (obs : Obs) : Nat :=
  match obs.active with
  | none => obs.inflight
  | some a =>
    max a (match obs.peakActive with
           | some p => p
           | none => 0)

def patienceS (cfg : Config) (obs : Obs) (latencyP90 : Option Nat) : Nat :=
  let floor := cfg.stallTicks * obs.tick
  let p90 := orOpt obs.latencyP90 obs.latency
  let lat := orOpt p90 latencyP90
  match lat with
  | none => floor
  | some l => max floor (3 * l)

def obsMetric (obs : Obs) : TokenMetric :=
  match obs.tokMetric with
  | some m => if obs.tokS.isSome then m else .rows
  | none => if obs.tokS.isSome then .completion else .rows

def sumCompletions : List Sample → Nat
  | [] => 0
  | s :: rest => s.completions + sumCompletions rest

def sumClean : List Sample → Nat
  | [] => 0
  | s :: rest => s.cleanCompletions + sumClean rest

def sumDt : List Sample → Nat
  | [] => 0
  | s :: rest => s.dt + sumDt rest

def sumTokDt : List Sample → Nat
  | [] => 0
  | s :: rest => s.tokS.getD 0 * s.dt + sumTokDt rest

def isTrialPhase : Phase → Bool
  | .trial _ => true
  | _ => false

def evidenceSliceList (inTrial : Bool) (xs : List Sample) : List Sample :=
  match xs with
  | s :: rest => if inTrial && decide (s.completions > 0) then rest else xs
  | [] => []

def evidenceSlice (st : State) : List Sample :=
  evidenceSliceList (isTrialPhase st.phase) st.samples

def dropThroughFirstPos : List Sample → Option (List Sample)
  | [] => none
  | s :: rest => if s.completions > 0 then some rest else dropThroughFirstPos rest

theorem dropThroughFirstPos_lt {xs ys : List Sample} (h : dropThroughFirstPos xs = some ys) :
    ys.length < xs.length := by
  induction xs with
  | nil => simp [dropThroughFirstPos] at h
  | cons x rest ih =>
    unfold dropThroughFirstPos at h
    split at h
    · injection h with hy; subst hy; simp
    · exact Nat.lt_trans (ih h) (Nat.lt_succ_self _)

theorem dropThroughFirstPos_drop {xs ys : List Sample} (h : dropThroughFirstPos xs = some ys) :
    ∃ k, 0 < k ∧ k ≤ xs.length ∧ ys = xs.drop k := by
  induction xs with
  | nil => simp [dropThroughFirstPos] at h
  | cons x rest ih =>
    unfold dropThroughFirstPos at h
    split at h
    · injection h with hy; subst hy; exact ⟨1, by omega, by simp, rfl⟩
    · obtain ⟨k, hk0, hkle, hy⟩ := ih h
      exact ⟨k + 1, by omega, by simp; omega, by simpa [List.drop_succ_cons] using hy⟩

theorem evidenceSliceList_mem {inTrial : Bool} {xs : List Sample} {x : Sample}
    (hx : x ∈ evidenceSliceList inTrial xs) : x ∈ xs := by
  cases xs with
  | nil => simp [evidenceSliceList] at hx
  | cons s rest =>
    simp only [evidenceSliceList] at hx
    split at hx
    · exact List.mem_cons_of_mem s hx
    · exact hx

def trimSamples (xs : List Sample) (limit : Nat) (inTrial : Bool) : List Sample :=
  if xs.length > MAX_SAMPLES then
    match h : dropThroughFirstPos xs with
    | some rest =>
      let rem := evidenceSliceList inTrial rest
      if rem.length ≥ MAX_SAMPLES ∧ sumCompletions rem ≥ limit then
        have : rest.length < xs.length := dropThroughFirstPos_lt h
        trimSamples rest limit inTrial
      else xs
    | none => xs
  else xs
termination_by xs.length

/-- `_keep_samples` in `saturate/controller.py`: keep evidence down to at most
`MAX_EVIDENCE_TICKS` ticks, trimming only atomic prefixes ending at a positive-completion tick
so leading silent buildup ticks of slow synchronized waves are never stripped away. -/
def keepSamples (samples : List Sample) (limit : Nat) (inTrial : Bool) : List Sample :=
  let start := if samples.length > MAX_EVIDENCE_TICKS then samples.length - MAX_EVIDENCE_TICKS else 0
  trimSamples (samples.drop start) limit inTrial

def recentSamples (samples : List Sample) : List Sample :=
  samples.drop (samples.length - MAX_SAMPLES)

/-- `Auto.evidence` in `saturate/controller.py`, returning an abstract `Reading` whose
`completions`/`dt` are the exact dt-weighted totals over `_evidence_slice(state)`. -/
def evidence (st : State) (limit : Nat) : Option Reading :=
  if st.samples.length < 2 then none
  else
    let used := evidenceSlice st
    if used.isEmpty || sumCompletions used < limit then none
    else if !(recentSamples used).any (fun s => decide (s.completions > 0)) then none
    else
      let totalDt := sumDt used
      if totalDt == 0 then none
      else
        let completions := sumCompletions used
        let firstMetric := (used.head?).map (fun s => s.metric) |>.getD .rows
        let sameTok := firstMetric != .rows && used.all (fun x => x.tokS.isSome && x.metric == firstMetric)
        let tok := if sameTok then some (sumTokDt used) else none
        some { tokDt := tok, completions := completions, dt := totalDt, metric := if sameTok then firstMetric else .rows }

theorem exists_positive_of_sumCompletions_pos (xs : List Sample)
    (h : sumCompletions xs > 0) : ∃ s ∈ xs, s.completions > 0 := by
  induction xs with
  | nil => simp [sumCompletions] at h
  | cons x rest ih =>
    rw [sumCompletions] at h
    by_cases hx : x.completions > 0
    · exact ⟨x, by simp, hx⟩
    · have hxs : sumCompletions rest > 0 := by omega
      obtain ⟨s, hs, hspos⟩ := ih hxs
      exact ⟨s, List.mem_cons_of_mem x hs, hspos⟩

theorem evidence_some_eq_completions (st : State) (limit : Nat) (r : Reading)
    (hev : evidence st limit = some r) :
    r.completions = sumCompletions (evidenceSlice st) := by
  unfold evidence at hev
  split at hev
  · contradiction
  · try dsimp only at hev
    split at hev
    · contradiction
    · try dsimp only at hev
      split at hev
      · contradiction
      · try dsimp only at hev
        split at hev
        · contradiction
        · injection hev with hr
          subst hr
          rfl

theorem evidence_some_nothing_false (st : State) (limit : Nat) (r : Reading)
    (hev : evidence st limit = some r) (hnothing : r.nothing = false) :
    ∃ s ∈ st.samples, s.completions > 0 := by
  have hcomp := evidence_some_eq_completions st limit r hev
  unfold Reading.nothing at hnothing
  have hpos : sumCompletions (evidenceSlice st) > 0 := by
    rw [← hcomp]
    have : r.completions ≠ 0 := by simpa using hnothing
    omega
  obtain ⟨s, hs, hspos⟩ := exists_positive_of_sumCompletions_pos _ hpos
  exact ⟨s, evidenceSliceList_mem hs, hspos⟩

theorem trimSamples_length_le (xs : List Sample) (limit : Nat) (inTrial : Bool) :
    (trimSamples xs limit inTrial).length ≤ xs.length := by
  unfold trimSamples
  split
  · split
    next rest h =>
      dsimp only
      split
      · have hlt : rest.length < xs.length := dropThroughFirstPos_lt h
        exact Nat.le_trans (trimSamples_length_le rest limit inTrial) (Nat.le_of_lt hlt)
      · exact Nat.le_refl _
    · exact Nat.le_refl _
  · exact Nat.le_refl _
termination_by xs.length

theorem keepSamples_length_le (samples : List Sample) (limit : Nat) (inTrial : Bool) :
    (keepSamples samples limit inTrial).length ≤ MAX_EVIDENCE_TICKS := by
  unfold keepSamples
  let start := if samples.length > MAX_EVIDENCE_TICKS then samples.length - MAX_EVIDENCE_TICKS else 0
  have hdropLen : (samples.drop start).length ≤ MAX_EVIDENCE_TICKS := by
    simp [start, List.length_drop]
    by_cases h : samples.length > MAX_EVIDENCE_TICKS
    · simp [h]; omega
    · simp [h]; omega
  exact Nat.le_trans (trimSamples_length_le _ _ _) hdropLen

/-! ### `_observe` -/

def adjustSteadyRelease (s : Steady) : Steady :=
  let newBo := min s.backoff 2
  match s.jitter with
  | some _ => { s with move := 0, backoff := newBo, waits := newBo - 1, anchor := none }
  | none => { s with move := 0, backoff := newBo, waits := 0, anchor := none }

def adjustSettlingRelease (s : Settling) : Settling :=
  let newBo := min s.continuation.backoff 2
  { s with continuation := { s.continuation with move := 0, backoff := newBo, waits := 0, anchor := none } }

def sampleOf (obs : Obs) (clock : Nat) : Sample :=
  let clean := match obs.cleanSuccesses with | some c => c | none => obs.successes
  { clock := clock
    tokS := obs.tokS
    completions := obs.successes
    dt := obs.tick
    metric := obsMetric obs
    cleanCompletions := clean }

def stallArmedAfter (st : State) (obs : Obs) : Bool :=
  st.stallArmed || decide (obs.successes > 0)

def silentAfter (st : State) (obs : Obs) (limit : Nat) (parked : Bool) : Nat :=
  let silent : Bool :=
    (match obs.active with | some _ => !parked | none => true) &&
    decide (obs.inflight ≥ limit) && (obs.successes == 0)
  if silent then st.silent + obs.tick else 0

def finishObserve (obs : Obs) (limit : Nat) (st : State)
    (parked rowFull : Bool) : State :=
  let st1 : State := { st with stallArmed := stallArmedAfter st obs, silent := silentAfter st obs limit parked }
  if (!obs.inputBound) && (!parked) && rowFull then
    { st1 with samples := keepSamples (st1.samples ++ [sampleOf obs st1.clock]) limit (isTrialPhase st1.phase) }
  else st1

def observeBase (st : State) (obs : Obs) : State :=
  let p50 := orOpt obs.latency st.latency
  let obsP90 := orOpt obs.latencyP90 obs.latency
  let p90 := orOpt obsP90 st.latencyP90
  { st with clock := st.clock + obs.tick, latency := p50, latencyP90 := p90 }

def releaseCeiling (_cfg : Config) (limit : Nat) (st : State) : State :=
  match st.ceiling with
  | some c =>
    if st.clock - c.met ≥ BP_CEILING_RELEASE_S then
      let phase : Phase :=
        if limit ≥ below (below c.limit) then
          match st.phase with
          | .steady s => Phase.steady (adjustSteadyRelease s)
          | .settling s => Phase.settling (adjustSettlingRelease s)
          | .trial t => Phase.trial t
        else st.phase
      { st with phase := phase, ceiling := none, seenCeiling := some { c with stepped := false } }
    else st
  | none => st

def trialNext (obs : Obs) (t : Trial) (parked rowFull : Bool) : Trial :=
  let tick := obs.tick
  let obsP90 := orOpt obs.latencyP90 obs.latency
  let lat50 := if t.latency ≠ 0 then t.latency else obs.latency.getD 0
  let lat90 := if t.inconclusiveLatency ≠ 0 then t.inconclusiveLatency else obsP90.getD 0
  if parked then
    { t with opened := t.opened + tick, latency := lat50, inconclusiveLatency := lat90 }
  else
    let usable := rowFull && !obs.inputBound
    if usable then
      { t with ticks := t.ticks + 1, latency := lat50, inconclusiveLatency := lat90, underused := 0 }
    else
      { t with opened := t.opened + tick, latency := lat50, inconclusiveLatency := lat90, underused := t.underused + tick }

def updateTrialPhase (obs : Obs) (st : State) (parked rowFull : Bool) : State :=
  match st.phase with
  | .trial t => { st with phase := .trial (trialNext obs t parked rowFull) }
  | p => { st with phase := p }

def rowFullAt (obs : Obs) (limit : Nat) : Bool :=
  let occ := if obs.successes > 0 then max obs.inflight (wireOccupancy obs) else obs.inflight
  decide (5 * occ ≥ 4 * limit)

def observePre (cfg : Config) (st : State) (obs : Obs) (limit : Nat) :
    State × Bool × Bool × Bool :=
  let parked := isParked obs
  let st1 := observeBase st obs
  let st2 := releaseCeiling cfg limit st1
  let wireOcc := wireOccupancy obs
  let rowFull := rowFullAt obs limit
  let wireFull : Bool := decide (5 * wireOcc ≥ 4 * limit)
  let st3 := updateTrialPhase obs st2 parked rowFull
  (st3, parked, rowFull, wireFull)

def settlingDrainCondition (cfg : Config) (obs : Obs) (st3 : State) (s : Settling) : Bool :=
  decide (st3.clock ≤ s.drainUntil) ||
    (let age := st3.clock - s.since
     let oldestWork := match obs.active with
       | some _ => obs.oldestActive
       | none => obs.oldest
     match oldestWork with
     | some o => decide (o > age) && decide (age ≤ patienceS cfg obs st3.latencyP90)
     | none => false)

/-- `_observe` in `saturate/controller.py`: advance clock, release an expired backpressure
ceiling, update phase timers, stall timer, and evidence sample buffer.  Returns
`(state, parked_tick, row_full, wire_full)`. -/
def observe (cfg : Config) (st : State) (obs : Obs) (limit : Nat) :
    State × Bool × Bool × Bool :=
  let pre := observePre cfg st obs limit
  let st3 := pre.1
  let parked := pre.2.1
  let rowFull := pre.2.2.1
  let wireFull := pre.2.2.2
  match st3.phase with
  | .settling s =>
    if settlingDrainCondition cfg obs st3 s then
      ({ st3 with silent := 0, samples := [] }, parked, rowFull, wireFull)
    else
      let st4 := { st3 with phase := .steady s.continuation }
      (finishObserve obs limit st4 parked rowFull, parked, rowFull, wireFull)
  | _ => (finishObserve obs limit st3 parked rowFull, parked, rowFull, wireFull)

/-! ### Pure controller transitions -/

def settle (_cfg : Config) (st : State) (obs : Obs) (next : Steady) (disarm : Bool) : State :=
  let tick := obs.tick
  let latency := orOpt obs.latency st.latency
  let hold := match latency with
    | none => 3 * tick
    | some l => max (2 * tick) l
  { st with
    phase := .settling { since := st.clock, drainUntil := st.clock + hold, continuation := next }
    samples := []
    silent := 0
    stallArmed := if disarm then false else st.stallArmed }

def fallbackSteadyForTrial (t : Trial) : Steady where
  waits := 0
  backoff := min MAX_BACKOFF (t.backoff * 2)
  move := t.move + 1
  anchor := none
  jitter := none

/-- `Auto.cut` in `saturate/controller.py`. -/
def cut (cfg : Config) (st : State) (obs : Obs) (limit new : Nat) (reason : Reason) : Decision :=
  match st.phase with
  | .trial t =>
    let new1 := min new t.origin
    let next := fallbackSteadyForTrial t
    let new2 := clamp cfg st new1
    if new2 ≥ limit then
      (limit, .holdFloor, { st with phase := .steady next, silent := 0 })
    else
      (new2, reason, settle cfg st obs next true)
  | _ =>
    let new2 := clamp cfg st new
    if new2 ≥ limit then
      (limit, .holdFloor, { st with silent := 0 })
    else
      (new2, reason, settle cfg st obs Steady.default true)

def settledBy (t : Trial) : Nat :=
  let f := max t.widenDen t.widenNum
  t.opened + (2 * t.latency * f + t.widenDen - 1) / t.widenDen

def inconcHorizon (obs : Obs) (t : Trial) : Nat :=
  max (3 * obs.tick) (2 * (if t.inconclusiveLatency ≠ 0 then t.inconclusiveLatency else t.latency))

/-- `_trial_inconclusive` in `saturate/controller.py`. -/
def trialInconclusive (cfg : Config) (st : State) (obs : Obs) (_limit : Nat)
    (rowFull : Bool) : Option Decision :=
  match st.phase with
  | .trial t =>
    let horizon := inconcHorizon obs t
    if ((!rowFull) || obs.inputBound) && (t.underused ≥ horizon) then
      let next := fallbackSteadyForTrial t
      some (clamp cfg st t.origin, .trialInconclusive, settle cfg st obs next false)
    else none
  | _ => none

def judgeUp (limit : Nat) (t : Trial) : Bool := decide (limit > t.origin)

def judgeSlopeHit (obs : Obs) (t : Trial) : Bool :=
  match obs.latency with
  | some l => decide (100 * l * t.widenDen ≥ t.latency * (100 * t.widenDen + 85 * (t.widenNum - t.widenDen)))
  | none => false

def judgeNeed (cfg : Config) (obs : Obs) (limit : Nat) (t : Trial) : Nat × Nat :=
  if judgeUp limit t && decide (t.latency > 0) && judgeSlopeHit obs t then
    if cfg.efficiencyImproveNum * cfg.improveDen ≥ cfg.improveNum * cfg.efficiencyImproveDen then
      (cfg.efficiencyImproveNum, cfg.efficiencyImproveDen)
    else (cfg.improveNum, cfg.improveDen)
  else (cfg.improveNum, cfg.improveDen)

def judgeHasClean (st : State) : Bool := decide (sumClean (evidenceSlice st) > 0)

def judgeSettled (st : State) (t : Trial) : Bool :=
  decide (t.ticks ≥ 3) && decide (st.clock ≥ settledBy t)

def judgeGain (cfg : Config) (st : State) (obs : Obs) (limit : Nat) (t : Trial)
    (reading : Reading) : Bool :=
  let need := judgeNeed cfg obs limit t
  let rat := reading.ratio t.ref
  judgeUp limit t && judgeHasClean st && ratioGeThreshold rat need.1 need.2 &&
    ratioGeThreshold rat cfg.efficiencyImproveNum cfg.efficiencyImproveDen

def judgeEarlyExit (cfg : Config) (st : State) (obs : Obs) (limit : Nat) (t : Trial)
    (reading : Reading) : Bool :=
  !(judgeSettled st t || judgeGain cfg st obs limit t reading)

def judgeKept (cfg : Config) (st : State) (obs : Obs) (limit : Nat) (t : Trial)
    (reading : Reading) : Bool :=
  let need := judgeNeed cfg obs limit t
  let rat := reading.ratio t.ref
  if judgeUp limit t then
    judgeHasClean st && ratioGeThreshold rat need.1 need.2
  else
    let l2 := 4 * t.widenDen - (t.widenDen - t.widenNum)
    ratioGeThreshold rat cfg.improveDen cfg.improveNum && ratioGeThreshold rat l2 (4 * t.widenDen)

def judgeWithReading (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (t : Trial) (reading : Reading) : Decision :=
  if judgeEarlyExit cfg st obs limit t reading then
    (limit, .holdAck, st)
  else if judgeKept cfg st obs limit t reading then
    let steady :=
      if judgeUp limit t then Steady.default
      else { Steady.default with move := t.move, anchor := some t.ref }
    (limit, .holdKept, { st with phase := .steady steady, samples := [] })
  else
    let next := fallbackSteadyForTrial t
    (clamp cfg st t.origin, .revert, settle cfg st obs next false)

/-- `_judge_trial` in `saturate/controller.py` (the `_trial_inconclusive` early-exit is checked
first, then evidence/settled and kept/revert). -/
def judgeTrial (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (rowFull : Bool) : Decision :=
  match st.phase with
  | .trial t =>
    match trialInconclusive cfg st obs limit rowFull with
    | some d => d
    | none =>
      match evidence st limit with
      | none => (limit, .holdAck, st)
      | some reading => judgeWithReading cfg st obs limit t reading
  | _ => (limit, .holdAck, st)

def advanceToUpAux (move fuel : Nat) : Nat :=
  match fuel with
  | 0 => move
  | fuel + 1 => if moveUp move then move else advanceToUpAux (move + 1) fuel

def advanceToUp (move : Nat) : Nat := advanceToUpAux move 7

def advanceToDownAux (move fuel : Nat) : Nat :=
  match fuel with
  | 0 => move
  | fuel + 1 => if moveDown move then move else advanceToDownAux (move + 1) fuel

def advanceToDown (move : Nat) : Nat := advanceToDownAux move 7

def trialHoldGuard (reading : Reading) (st : State) : Bool :=
  reading.nothing || decide (st.silent > 0)

def openTrialUnderusedGuard (cfg : Config) (st : State) (limit : Nat) (canWiden : Bool) : Bool :=
  (!canWiden) && (st.ceiling.isSome || decide (limit ≤ cfg.minLimit))

def openTrialSkipGuard (st : State) (limit new : Nat) (move : Nat) : Bool :=
  (new == limit) || (moveDown move && st.ceiling.isSome)

def capNearestSeenCeiling (st : State) (limit new0 : Nat) : Nat :=
  match st.ceiling, st.seenCeiling with
  | none, some sc =>
    if (decide (limit ≤ sc.limit) && decide (sc.limit < new0)) then
      min new0 (above sc.limit)
    else new0
  | _, _ => new0

def jitterValue (phase : Steady) (roll : Nat) : Nat :=
  match phase.jitter with
  | some j => j
  | none => if phase.backoff > 1 then roll else 0

def openMove (st : State) (limit : Nat) (phase : Steady) (canWiden : Bool) : Nat :=
  let move0 := phase.move
  let move1 :=
    match st.ceiling with
    | some c => if limit < below c.limit then advanceToUp move0 else move0
    | none => move0
  if !canWiden then advanceToDown move1 else move1

def openAfterJitter (cfg : Config) (st : State) (_obs : Obs) (limit : Nat)
    (phase : Steady) (reading : Reading) (canWiden : Bool) : Decision :=
  let move := openMove st limit phase canWiden
  let raw := applyMove limit move
  let new0 := clamp cfg st raw
  let new := capNearestSeenCeiling st limit new0
  if openTrialSkipGuard st limit new move then
    let skipped := { phase with waits := 0, move := move + 1, anchor := none, jitter := none }
    let reason := if moveDown move && st.ceiling.isNone then .holdFloor else .holdCeiling
    (limit, reason, { st with phase := .steady skipped, samples := [] })
  else
    let ref :=
      if new < limit then
        match phase.anchor with | some a => a | none => reading
      else reading
    let trial : Trial := {
      origin := limit
      ref := ref
      opened := st.clock
      widenNum := new
      widenDen := limit
      move := move
      backoff := phase.backoff
      latency := st.latency.getD 0
      inconclusiveLatency := if st.latencyP90.getD 0 = 0 then st.latency.getD 0 else st.latencyP90.getD 0
      ticks := 0
      underused := 0
    }
    let reason := if new > limit then .trialUp else .trialDown
    (new, reason, { st with phase := .trial trial, samples := [] })

/-- `_open_trial` in `saturate/controller.py`; `roll` is the pure abstraction of
`Auto.rng.randint(0, JITTER_TICKS)` when a jitter draw is needed. -/
def openTrial (cfg : Config) (roll : Nat) (st : State) (obs : Obs) (limit : Nat)
    (wireFull : Bool) : Decision :=
  match evidence st limit with
  | none => (limit, .holdAck, st)
  | some reading =>
    if trialHoldGuard reading st then (limit, .holdAck, st)
    else
      match st.phase with
      | .steady phase =>
        if phase.waits + 1 < phase.backoff then
          let waiting := { phase with waits := phase.waits + 1 }
          (limit, .holdPlateau, { st with phase := .steady waiting, samples := [] })
        else
          let cleanTotal := sumClean (evidenceSlice st)
          let canWiden := wireFull && decide (cleanTotal > 0)
          if openTrialUnderusedGuard cfg st limit canWiden then
            (limit, .holdUnderused, st)
          else
            let jitter := jitterValue phase roll
            if jitter > 0 then
              let phase' := { phase with jitter := some (jitter - 1) }
              (limit, .holdJitter, { st with phase := .steady phase' })
            else
              openAfterJitter cfg st obs limit phase reading canWiden
      | _ => (limit, .holdAck, st)

def backpressureTriggered (cfg : Config) (obs : Obs) : Bool :=
  obs.backpressure > 0 &&
    decide (obs.backpressure * cfg.bpFracDen ≥ cfg.bpFracNum * (obs.backpressure + obs.successes))

def stallTriggered (cfg : Config) (st : State) (obs : Obs) : Bool :=
  let patience := patienceS cfg obs st.latencyP90
  st.stallArmed && decide (st.silent ≥ patience) &&
    (match obs.active with
     | none => true
     | some _ =>
       match obs.oldestActive with
       | none => true
       | some o => decide (o ≥ patience))

/-- `_cut_for_backpressure` in `saturate/controller.py`. -/
def bpPlan (st : State) (limit : Nat) : Ceiling × Nat :=
  let known := orOpt st.ceiling st.seenCeiling
  let probingUp :=
    match st.phase with
    | .trial t => decide (limit > t.origin)
    | _ => false
  let atKnown :=
    match known with
    | none => false
    | some k =>
      decide (below k.limit ≤ limit) && decide (limit ≤ above k.limit) &&
        (probingUp || decide (limit ≥ k.limit) || !k.stepped)
  let stepped := atKnown && !probingUp &&
    (match known with | some k => decide (limit < k.limit) | none => false)
  let lowest :=
    match st.ceiling with
    | some c => min limit c.limit
    | none => limit
  (⟨lowest, st.clock, stepped⟩, if atKnown then below limit else limit / 2)

def cutForBackpressure (cfg : Config) (st : State) (obs : Obs) (limit : Nat) : Decision :=
  let plan := bpPlan st limit
  cut cfg { st with ceiling := some plan.1 } obs limit plan.2 .cutBp

/-- `Auto.step` in `saturate/controller.py` — pure single-tick transition, flat priority
order, top to bottom.  `roll` abstracts the jitter RNG draw used only in `_open_trial`. -/
def dispatch (cfg : Config) (roll : Nat) (st1 : State) (obs : Obs) (limit : Nat)
    (parked rowFull wireFull : Bool) : Decision :=
  match st1.phase with
  | .settling _ => (limit, .holdCooldown, st1)
  | _ =>
    if backpressureTriggered cfg obs then
      cutForBackpressure cfg st1 obs limit
    else if stallTriggered cfg st1 obs then
      cut cfg st1 obs limit (limit / 2) .cutStall
    else
      match trialInconclusive cfg st1 obs limit rowFull with
      | some d => d
      | none =>
        if obs.inputBound then
          (limit, .holdInputBound, st1)
        else if parked then
          (limit, .holdParked, st1)
        else
          match st1.phase with
          | .trial _ =>
            if !rowFull then (limit, .holdAck, st1)
            else judgeTrial cfg st1 obs limit rowFull
          | .steady _ =>
            if !rowFull then (limit, .holdUnderused, st1)
            else openTrial cfg roll st1 obs limit wireFull
          | .settling _ => (limit, .holdCooldown, st1)

def step (cfg : Config) (roll : Nat) (st : State) (obs : Obs) (limit : Nat) : Decision :=
  let (st1, parked, rowFull, wireFull) := observe cfg st obs limit
  dispatch cfg roll st1 obs limit parked rowFull wireFull

/-! ### Invariant-preservation lemmas -/

theorem steadyDefault_valid : SteadyValid Steady.default := by
  unfold SteadyValid Steady.default MAX_BACKOFF
  simp

theorem initial_state_valid (cfg : Config) (h : cfg.WellFormed) (initial : Nat) :
    ValidState cfg {} (clamp cfg {} initial) :=
  ⟨h, clamp_ge_min _ _ _, clamp_le_max _ h _ _, trivial, Nat.zero_le _, by simp, steadyDefault_valid⟩

theorem fallbackSteadyForTrial_steadyValid (t : Trial) (hbo : 1 ≤ t.backoff) :
    SteadyValid (fallbackSteadyForTrial t) := by
  unfold SteadyValid fallbackSteadyForTrial
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · apply Nat.le_min.mpr
    refine ⟨by decide, ?_⟩
    omega
  · exact Nat.min_le_left _ _
  · intro _; rfl
  · intro j hj; simp at hj
  · intro r hr; simp at hr

theorem fallbackSteadyForTrial_settlingValid (t : Trial) (hbo : 1 ≤ t.backoff) :
    SettlingValid ⟨0, 0, fallbackSteadyForTrial t⟩ := by
  unfold SettlingValid fallbackSteadyForTrial
  have hmin1 : 1 ≤ min MAX_BACKOFF (t.backoff * 2) := by
    apply Nat.le_min.mpr
    refine ⟨by decide, ?_⟩
    omega
  refine ⟨hmin1, Nat.min_le_left _ _, ?_, rfl, rfl⟩
  exact Nat.lt_of_lt_of_le Nat.zero_lt_one hmin1

theorem adjustSteadyRelease_valid (s : Steady) (h : SteadyValid s) :
    SteadyValid (adjustSteadyRelease s) := by
  have hb1 : 1 ≤ s.backoff := h.1
  have hb2 : s.backoff ≤ MAX_BACKOFF := h.2.1
  have hnb1 : 1 ≤ min s.backoff 2 := Nat.le_min.mpr ⟨hb1, by omega⟩
  have hnb2 : min s.backoff 2 ≤ MAX_BACKOFF :=
    Nat.le_trans (Nat.min_le_left _ _) hb2
  unfold adjustSteadyRelease
  cases hjit : s.jitter with
  | none =>
    dsimp only
    unfold SteadyValid
    refine ⟨hnb1, hnb2, ?_, ?_, ?_⟩
    · intro _; rfl
    · intro j hj; simp at hj
    · intro r hr; simp at hr
  | some j =>
    dsimp only
    have hjb := h.2.2.2.1 j hjit
    have hbo : s.backoff > 1 := hjb.1
    have hnb_eq : min s.backoff 2 = 2 := by
      apply Nat.min_eq_right; omega
    rw [hnb_eq]
    unfold SteadyValid
    dsimp only
    refine ⟨by decide, by decide, ?_, ?_, ?_⟩
    · intro h; simp at h
    · intro j' hj'
      injection hj' with hj'eq
      subst hj'eq
      exact ⟨by decide, by decide⟩
    · intro r hr; simp at hr

theorem adjustSettlingRelease_valid (s : Settling) (h : SettlingValid s) :
    SettlingValid (adjustSettlingRelease s) := by
  unfold SettlingValid at h
  rcases h with ⟨hb1, hb2, hwait, hjit, hanch⟩
  have hnb1 : 1 ≤ min s.continuation.backoff 2 := Nat.le_min.mpr ⟨hb1, by omega⟩
  have hnb2 : min s.continuation.backoff 2 ≤ MAX_BACKOFF :=
    Nat.le_trans (Nat.min_le_left _ _) hb2
  unfold SettlingValid adjustSettlingRelease
  refine ⟨hnb1, hnb2, ?_, ?_, ?_⟩
  · apply Nat.lt_of_lt_of_le Nat.zero_lt_one
    exact hnb1
  · exact hjit
  · rfl

theorem SettlingValid.continuation_steadyValid (s : Settling) (h : SettlingValid s) :
    SteadyValid s.continuation := by
  unfold SettlingValid at h
  rcases h with ⟨hb1, hb2, hwait, hjit, hanch⟩
  unfold SteadyValid
  refine ⟨hb1, hb2, ?_, ?_, ?_⟩
  · intro _; exact hjit
  · intro j hj; rw [hjit] at hj; simp at hj
  · intro r hr; rw [hanch] at hr; simp at hr

theorem observeBase_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) : ValidState cfg (observeBase st obs) limit := by
  unfold ValidState at h ⊢
  unfold observeBase
  simp only
  exact h

theorem releaseCeiling_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) :
    ValidState cfg (releaseCeiling cfg limit (observeBase st obs)) limit := by
  let ob := observeBase st obs
  have hb : ValidState cfg ob limit := observeBase_valid cfg st obs limit h
  change ValidState cfg (releaseCeiling cfg limit ob) limit
  unfold releaseCeiling
  cases hc : ob.ceiling with
  | none => exact hb
  | some c =>
    dsimp only
    by_cases hrel : ob.clock - c.met ≥ BP_CEILING_RELEASE_S
    · rw [ite_eq_left hrel]
      unfold ValidState at hb ⊢
      rcases hb with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hphase⟩
      refine ⟨hwf, hlow, hhigh, ?_, hlen, hstall, ?_⟩
      · unfold ActiveCeilingValid; simp
      by_cases hge : limit ≥ below (below c.limit)
      · rw [ite_eq_left hge]
        dsimp only
        cases hp : ob.phase with
        | steady s =>
          simp only [hp] at hphase ⊢
          exact adjustSteadyRelease_valid s hphase
        | trial t =>
          simp only [hp] at hphase ⊢
          exact hphase
        | settling s =>
          simp only [hp] at hphase ⊢
          exact ⟨adjustSettlingRelease_valid s hphase.1, hphase.2⟩
      · rw [ite_eq_right hge]
        dsimp only
        cases hp : ob.phase with
        | steady s => simpa [hp] using hphase
        | trial t => simpa [hp] using hphase
        | settling s => simpa [hp] using hphase
    · rw [ite_eq_right hrel]
      exact hb

theorem trimSamples_mem (xs : List Sample) (limit : Nat) (inTrial : Bool) (x : Sample)
    (hx : x ∈ trimSamples xs limit inTrial) : x ∈ xs := by
  unfold trimSamples at hx
  split at hx
  · split at hx
    next rest h =>
      dsimp only at hx
      split at hx
      · have hlt : rest.length < xs.length := dropThroughFirstPos_lt h
        have hmem := trimSamples_mem rest limit inTrial x hx
        obtain ⟨k, _, _, hdrop⟩ := dropThroughFirstPos_drop h
        rw [hdrop] at hmem
        exact List.mem_of_mem_drop hmem
      · exact hx
    · exact hx
  · exact hx
termination_by xs.length

theorem keepSamples_mem (samples : List Sample) (limit : Nat) (inTrial : Bool) (x : Sample)
    (hx : x ∈ keepSamples samples limit inTrial) : x ∈ samples := by
  unfold keepSamples at hx
  exact List.mem_of_mem_drop (trimSamples_mem _ _ _ _ hx)

theorem bool_or_left_true (a b : Bool) (h : a = true) : (a || b) = true := by simp [h]
theorem bool_or_right_true (a b : Bool) (h : b = true) : (a || b) = true := by simp [h]

theorem state_with_phase_eq_self (st : State) (p : Phase) (h : st.phase = p) :
    { st with phase := p } = st := by
  cases st
  simp_all

theorem trialNext_trialValid (cfg : Config) (t : Trial) (limit : Nat)
    (obs : Obs) (parked rowFull : Bool) (h : TrialValid cfg t limit) :
    TrialValid cfg (trialNext obs t parked rowFull) limit := by
  unfold TrialValid at h ⊢
  unfold trialNext
  cases parked
  · dsimp only
    by_cases hu : (rowFull && !obs.inputBound) = true
    · rw [ite_eq_left hu]; exact h
    · rw [ite_eq_right hu]; exact h
  · dsimp only; exact h

theorem updateTrialPhase_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (parked rowFull : Bool) (h : ValidState cfg st limit) :
    ValidState cfg (updateTrialPhase obs st parked rowFull) limit := by
  unfold updateTrialPhase
  cases hp : st.phase with
  | steady s =>
    simp only
    rw [state_with_phase_eq_self st (.steady s) hp]
    exact h
  | settling s =>
    simp only
    rw [state_with_phase_eq_self st (.settling s) hp]
    exact h
  | trial t =>
    simp only
    unfold ValidState at h ⊢
    rcases h with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hphase⟩
    simp only [hp] at hphase
    rcases hphase with ⟨htrial, harm⟩
    refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_, harm⟩
    · unfold ActiveCeilingValid at hceil ⊢
      exact hceil
    · simpa using hlen
    · simpa using hstall
    · exact trialNext_trialValid cfg t limit obs parked rowFull htrial

theorem finishObserve_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (parked rowFull : Bool) (h : ValidState cfg st limit)
    (hns : ∀ s, st.phase ≠ .settling s) :
    ValidState cfg (finishObserve obs limit st parked rowFull) limit := by
  unfold finishObserve
  dsimp only
  by_cases hcond : ((!obs.inputBound) && (!parked) && rowFull) = true
  · rw [ite_eq_left hcond]
    unfold ValidState at h ⊢
    rcases h with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hphase⟩
    have hstall_new : ∀ (s : Sample), s ∈ keepSamples (st.samples ++ [sampleOf obs st.clock]) limit (isTrialPhase st.phase) →
        s.completions > 0 → (st.stallArmed || decide (obs.successes > 0)) = true := by
      intro s hs hpos
      have hmem := keepSamples_mem _ _ _ _ hs
      rw [List.mem_append] at hmem
      rcases hmem with hmem_old | hmem_new
      · have hst := hstall s hmem_old hpos
        exact bool_or_left_true _ _ hst
      · simp only [List.mem_singleton] at hmem_new
        subst hmem_new
        have hsuc : obs.successes > 0 := by simpa [sampleOf] using hpos
        exact bool_or_right_true _ _ (decide_eq_true hsuc)
    refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
    · unfold ActiveCeilingValid at hceil ⊢
      exact hceil
    · exact keepSamples_length_le _ _ _
    · exact hstall_new
    · cases hp : st.phase with
      | steady s =>
        simp only [hp] at hphase ⊢
        exact hphase
      | trial t =>
        simp only [hp] at hphase ⊢
        exact ⟨hphase.1, bool_or_left_true _ _ hphase.2⟩
      | settling s =>
        exact absurd hp (hns s)
  · rw [ite_eq_right hcond]
    unfold ValidState at h ⊢
    rcases h with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hphase⟩
    have hstall_new : ∀ (s : Sample), s ∈ st.samples →
        s.completions > 0 → (st.stallArmed || decide (obs.successes > 0)) = true := by
      intro s hs hpos
      exact bool_or_left_true _ _ (hstall s hs hpos)
    refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
    · unfold ActiveCeilingValid at hceil ⊢
      exact hceil
    · simpa using hlen
    · exact hstall_new
    · cases hp : st.phase with
      | steady s =>
        simp only [hp] at hphase ⊢
        exact hphase
      | trial t =>
        simp only [hp] at hphase ⊢
        exact ⟨hphase.1, bool_or_left_true _ _ hphase.2⟩
      | settling s =>
        exact absurd hp (hns s)

theorem observePre_fst_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) :
    ValidState cfg (observePre cfg st obs limit).1 limit := by
  unfold observePre
  dsimp only
  apply updateTrialPhase_valid
  apply releaseCeiling_valid
  exact h

theorem observe_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) :
    ValidState cfg (observe cfg st obs limit).1 limit := by
  unfold observe
  dsimp only
  generalize hst3 : (observePre cfg st obs limit).fst = st3
  generalize hparked : (observePre cfg st obs limit).snd.fst = parked
  generalize hrowFull : (observePre cfg st obs limit).snd.snd.fst = rowFull
  generalize hwireFull : (observePre cfg st obs limit).snd.snd.snd = wireFull
  have hv3 : ValidState cfg st3 limit := by
    rw [← hst3]
    exact observePre_fst_valid cfg st obs limit h
  cases hp : st3.phase with
  | steady s =>
    dsimp only
    have hns : ∀ x, st3.phase ≠ .settling x := by
      intro x hx; rw [hp] at hx; cases hx
    simpa using finishObserve_valid cfg st3 obs limit parked rowFull hv3 hns
  | trial t =>
    dsimp only
    have hns : ∀ x, st3.phase ≠ .settling x := by
      intro x hx; rw [hp] at hx; cases hx
    simpa using finishObserve_valid cfg st3 obs limit parked rowFull hv3 hns
  | settling s =>
    dsimp only
    have hphase := hv3.phase_valid
    simp only [hp] at hphase
    have hsamples : st3.samples = [] := hphase.2
    by_cases hstay : settlingDrainCondition cfg obs st3 s = true
    · rw [ite_eq_left hstay]
      unfold ValidState at hv3 ⊢
      rcases hv3 with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hpv⟩
      refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
      · unfold ActiveCeilingValid at hceil ⊢; exact hceil
      · simp
      · intro s' hs hpos; simp at hs
      · simp only
        exact ⟨hphase.1, trivial⟩
    · rw [ite_eq_right hstay]
      have hcont := SettlingValid.continuation_steadyValid s hphase.1
      have hv4 : ValidState cfg { st3 with phase := .steady s.continuation } limit := by
        unfold ValidState at hv3 ⊢
        rcases hv3 with ⟨hwf, hlow, hhigh, hceil, hlen, hstall, hpv⟩
        refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
        · unfold ActiveCeilingValid at hceil ⊢; exact hceil
        · simpa using hlen
        · simpa using hstall
        · exact hcont
      have hns : ∀ x, ({ st3 with phase := .steady s.continuation } : State).phase ≠ .settling x := by
        intro x hx; simp at hx
      simpa using finishObserve_valid cfg { st3 with phase := .steady s.continuation }
        obs limit parked rowFull hv4 hns


theorem settlingValid_default : SettlingValid ⟨0, 0, Steady.default⟩ := by
  unfold SettlingValid Steady.default MAX_BACKOFF
  simp

theorem activeCeiling_clamp (cfg : Config) (st : State) (limit n : Nat)
    (hceil : ActiveCeilingValid cfg st limit) :
    ActiveCeilingValid cfg st (clamp cfg st n) := by
  unfold ActiveCeilingValid at hceil ⊢
  cases hc : st.ceiling with
  | none => simp [hc] at hceil ⊢
  | some c =>
    simp only [hc] at hceil ⊢
    exact ⟨hceil.1, clamp_ceiling cfg st c hc n⟩

/-- `settle` result is valid whenever its ceiling/limit bounds and next `Steady` payload are
valid; no old phase constraints are needed because settle clears `samples`. -/
theorem settle_valid (cfg : Config) (st : State) (obs : Obs) (next : Steady) (limit : Nat)
    (disarm : Bool) (hwf : cfg.WellFormed) (hlow : cfg.minLimit ≤ limit)
    (hhigh : limit ≤ cfg.maxLimit) (hceil : ActiveCeilingValid cfg st limit)
    (hnext : SettlingValid ⟨0, 0, next⟩) :
    ValidState cfg (settle cfg st obs next disarm) limit := by
  unfold ValidState
  refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
  · unfold ActiveCeilingValid at hceil ⊢
    unfold settle
    simpa using hceil
  · unfold settle
    simp
  · unfold settle
    intro s hs; simp at hs
  · unfold settle
    refine ⟨?_, rfl⟩
    simpa [SettlingValid] using hnext

theorem cut_valid (cfg : Config) (st : State) (obs : Obs) (limit new : Nat)
    (reason : Reason) (old : Option Ceiling)
    (h : ValidState cfg { st with ceiling := old } limit)
    (hceil : ActiveCeilingValid cfg st cfg.minLimit) :
    ValidState cfg (cut cfg st obs limit new reason).2.2 (cut cfg st obs limit new reason).1 := by
  have hwf := h.wf
  have hlow := h.limit_low
  have hhigh := h.limit_high
  have floorBound (n : Nat) (hn : clamp cfg st n ≥ limit) : ActiveCeilingValid cfg st limit := by
    unfold ActiveCeilingValid at hceil ⊢
    cases hc : st.ceiling with
    | none => trivial
    | some c =>
      rw [hc] at hceil
      exact ⟨hceil.1, Nat.le_trans hn (clamp_ceiling cfg st c hc n)⟩
  unfold cut
  unfold Decision at *
  cases hp : st.phase with
  | trial t =>
    simp only
    have hph := h.phase_valid
    simp only [hp] at hph
    rcases hph with ⟨htrial, harm⟩
    have hbo1 : 1 ≤ t.backoff := htrial.2.1
    have hbo2 : t.backoff ≤ MAX_BACKOFF := htrial.2.2.1
    generalize hnew2 : clamp cfg st (min new t.origin) = new2
    by_cases hfloor : new2 ≥ limit
    · rw [ite_eq_left hfloor]
      dsimp only
      unfold ValidState
      refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
      · exact floorBound (min new t.origin) (hnew2.symm ▸ hfloor)
      · simpa using h.samples_len
      · simpa using h.samples_stall
      · simp [fallbackSteadyForTrial_steadyValid t hbo1]
    · rw [ite_eq_right hfloor]
      dsimp only
      have hnewlow : cfg.minLimit ≤ new2 := by
        rw [← hnew2]; exact clamp_ge_min cfg st (min new t.origin)
      have hnewhigh : new2 ≤ cfg.maxLimit := by
        rw [← hnew2]; exact clamp_le_max cfg hwf st (min new t.origin)
      have hceil2 : ActiveCeilingValid cfg st new2 := by
        rw [← hnew2]; exact activeCeiling_clamp cfg st cfg.minLimit (min new t.origin) hceil
      have hnext : SettlingValid ⟨0, 0, fallbackSteadyForTrial t⟩ :=
        fallbackSteadyForTrial_settlingValid t hbo1
      exact settle_valid cfg st obs (fallbackSteadyForTrial t) new2 true
        hwf hnewlow hnewhigh hceil2 hnext
  | steady s =>
    simp only
    generalize hnew2 : clamp cfg st new = new2
    by_cases hfloor : new2 ≥ limit
    · rw [ite_eq_left hfloor]
      dsimp only
      unfold ValidState
      refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
      · exact floorBound new (hnew2.symm ▸ hfloor)
      · simpa using h.samples_len
      · simpa using h.samples_stall
      · have hph := h.phase_valid
        simp only [hp] at hph
        simpa using hph
    · rw [ite_eq_right hfloor]
      dsimp only
      have hnewlow : cfg.minLimit ≤ new2 := by
        rw [← hnew2]; exact clamp_ge_min cfg st new
      have hnewhigh : new2 ≤ cfg.maxLimit := by
        rw [← hnew2]; exact clamp_le_max cfg hwf st new
      have hceil2 : ActiveCeilingValid cfg st new2 := by
        rw [← hnew2]; exact activeCeiling_clamp cfg st cfg.minLimit new hceil
      exact settle_valid cfg st obs Steady.default new2 true hwf hnewlow hnewhigh hceil2 settlingValid_default
  | settling s =>
    simp only
    generalize hnew2 : clamp cfg st new = new2
    by_cases hfloor : new2 ≥ limit
    · rw [ite_eq_left hfloor]
      dsimp only
      unfold ValidState
      refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
      · exact floorBound new (hnew2.symm ▸ hfloor)
      · simpa using h.samples_len
      · simpa using h.samples_stall
      · have hph := h.phase_valid
        simp only [hp] at hph
        exact ⟨hph.1, by simpa using hph.2⟩
    · rw [ite_eq_right hfloor]
      dsimp only
      have hnewlow : cfg.minLimit ≤ new2 := by
        rw [← hnew2]; exact clamp_ge_min cfg st new
      have hnewhigh : new2 ≤ cfg.maxLimit := by
        rw [← hnew2]; exact clamp_le_max cfg hwf st new
      have hceil2 : ActiveCeilingValid cfg st new2 := by
        rw [← hnew2]; exact activeCeiling_clamp cfg st cfg.minLimit new hceil
      exact settle_valid cfg st obs Steady.default new2 true hwf hnewlow hnewhigh hceil2 settlingValid_default

theorem clamp_le_of_le (cfg : Config) (st : State) (limit n : Nat)
    (hmin : cfg.minLimit ≤ limit) (hn : n ≤ limit) : clamp cfg st n ≤ limit := by
  unfold clamp
  apply Nat.max_le.mpr
  exact ⟨hmin, Nat.le_trans (Nat.min_le_right _ _) hn⟩

theorem clamp_ge_of_ge (cfg : Config) (st : State) (limit n : Nat)
    (h : ValidState cfg st limit) (hn : limit ≤ n) : limit ≤ clamp cfg st n := by
  have hlow := h.limit_low
  have hhigh := h.limit_high
  unfold clamp
  by_cases hmin_eq : limit = cfg.minLimit
  · rw [hmin_eq]
    exact Nat.le_max_left _ _
  · have hgt : cfg.minLimit < limit := Nat.lt_of_le_of_ne hlow (by omega)
    have htop : limit ≤ clampTop cfg st := by
      unfold clampTop
      cases hc : st.ceiling with
      | none =>
        simp only
        exact hhigh
      | some c =>
        simp only
        have hceil := h.ceiling
        unfold ActiveCeilingValid at hceil
        simp only [hc] at hceil
        have hbel : limit ≤ below c.limit := by
          by_cases hb : below c.limit ≤ cfg.minLimit
          · have hm : max cfg.minLimit (below c.limit) = cfg.minLimit := Nat.max_eq_left hb
            omega
          · have hm : max cfg.minLimit (below c.limit) = below c.limit := Nat.max_eq_right (by omega)
            omega
        exact Nat.le_min.mpr ⟨hhigh, hbel⟩
    have hinner : limit ≤ min (clampTop cfg st) n := Nat.le_min.mpr ⟨htop, hn⟩
    exact Nat.le_trans hinner (Nat.le_max_right _ _)

theorem applyMove_gt_of_moveUp (limit move : Nat) (h : moveUp move = true) :
    applyMove limit move > limit := by
  unfold applyMove
  have hnum : 8 < moveNum move := of_decide_eq_true h
  rw [ite_eq_left hnum]
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_self limit) (Nat.le_max_left _ _)

theorem applyMove_lt_of_moveDown (limit move : Nat) (h1 : 1 ≤ limit)
    (h : moveDown move = true) : applyMove limit move < limit := by
  unfold applyMove
  have hnum : moveNum move < 8 := of_decide_eq_true h
  have hnot : ¬ (8 < moveNum move) := by omega
  rw [ite_eq_right hnot]
  exact Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (by omega)

theorem capNearestSeenCeiling_le (st : State) (limit new0 : Nat) :
    capNearestSeenCeiling st limit new0 ≤ new0 := by
  unfold capNearestSeenCeiling
  cases hc : st.ceiling with
  | some c => simp
  | none =>
    cases hs : st.seenCeiling with
    | none => simp
    | some sc =>
      simp only
      by_cases hcond : (decide (limit ≤ sc.limit) && decide (sc.limit < new0)) = true
      · rw [ite_eq_left hcond]
        exact Nat.min_le_left _ _
      · rw [ite_eq_right hcond]
        exact Nat.le_refl _

theorem capNearestSeenCeiling_ge_min (cfg : Config) (st : State) (limit new0 : Nat)
    (hmin : cfg.minLimit ≤ limit) (hnew0 : cfg.minLimit ≤ new0) :
    cfg.minLimit ≤ capNearestSeenCeiling st limit new0 := by
  unfold capNearestSeenCeiling
  cases hc : st.ceiling with
  | some c => simp [hnew0]
  | none =>
    cases hs : st.seenCeiling with
    | none => simp [hnew0]
    | some sc =>
      simp only
      by_cases hcond : (decide (limit ≤ sc.limit) && decide (sc.limit < new0)) = true
      · rw [ite_eq_left hcond]
        have hle : limit ≤ sc.limit := by
          rw [Bool.and_eq_true] at hcond
          exact of_decide_eq_true hcond.1
        have habove : cfg.minLimit ≤ above sc.limit := by
          have : sc.limit + 1 ≤ above sc.limit := Nat.le_max_left _ _
          omega
        exact Nat.le_min.mpr ⟨hnew0, habove⟩
      · rw [ite_eq_right hcond]
        exact hnew0

theorem capNearestSeenCeiling_ge_limit_of_new0_ge (cfg : Config) (st : State) (limit new0 : Nat)
    (_hmin : cfg.minLimit ≤ limit) (hnew0 : limit ≤ new0) :
    limit ≤ capNearestSeenCeiling st limit new0 := by
  unfold capNearestSeenCeiling
  cases hc : st.ceiling with
  | some c => simp [hnew0]
  | none =>
    cases hs : st.seenCeiling with
    | none => simp [hnew0]
    | some sc =>
      simp only
      by_cases hcond : (decide (limit ≤ sc.limit) && decide (sc.limit < new0)) = true
      · rw [ite_eq_left hcond]
        have hle : limit ≤ sc.limit := by
          rw [Bool.and_eq_true] at hcond
          exact of_decide_eq_true hcond.1
        have habove : limit ≤ above sc.limit := by
          have : sc.limit + 1 ≤ above sc.limit := Nat.le_max_left _ _
          omega
        exact Nat.le_min.mpr ⟨hnew0, habove⟩
      · rw [ite_eq_right hcond]
        exact hnew0

theorem capNearestSeenCeiling_eq_new0_of_le (cfg : Config) (st : State) (limit new0 : Nat)
    (_hmin : cfg.minLimit ≤ limit) (hnew0le : new0 ≤ limit) :
    capNearestSeenCeiling st limit new0 = new0 := by
  unfold capNearestSeenCeiling
  cases hc : st.ceiling with
  | some c => simp
  | none =>
    cases hs : st.seenCeiling with
    | none => simp
    | some sc =>
      simp only
      have hnot : (decide (limit ≤ sc.limit) && decide (sc.limit < new0)) = false := by
        apply Bool.eq_false_iff.mpr
        intro hc'
        rw [Bool.and_eq_true] at hc'
        have h1 : limit ≤ sc.limit := of_decide_eq_true hc'.1
        have h2 : sc.limit < new0 := of_decide_eq_true hc'.2
        omega
      rw [ite_eq_right (by simp [hnot])]

theorem trialExit_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (t : Trial) (h : ValidState cfg st limit) (hph : st.phase = .trial t) :
    ValidState cfg (settle cfg st obs (fallbackSteadyForTrial t) false)
      (clamp cfg st t.origin) := by
  have hwf := h.wf
  have hceil := h.ceiling
  have hpv := h.phase_valid
  rw [hph] at hpv
  rcases hpv with ⟨htrial, harm⟩
  have hbo1 : 1 ≤ t.backoff := htrial.2.1
  have hnewlow : cfg.minLimit ≤ clamp cfg st t.origin := clamp_ge_min cfg st t.origin
  have hnewhigh : clamp cfg st t.origin ≤ cfg.maxLimit := clamp_le_max cfg hwf st t.origin
  have hceil2 : ActiveCeilingValid cfg st (clamp cfg st t.origin) :=
    activeCeiling_clamp cfg st limit t.origin hceil
  exact settle_valid cfg st obs (fallbackSteadyForTrial t) (clamp cfg st t.origin) false
    hwf hnewlow hnewhigh hceil2 (fallbackSteadyForTrial_settlingValid t hbo1)

theorem trialInconclusive_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (rowFull : Bool) (h : ValidState cfg st limit) (d : Decision)
    (hd : trialInconclusive cfg st obs limit rowFull = some d) :
    ValidState cfg d.2.2 d.1 := by
  unfold trialInconclusive at hd
  cases hp : st.phase with
  | steady s =>
    simp only [hp] at hd
    cases hd
  | settling s =>
    simp only [hp] at hd
    cases hd
  | trial t =>
    simp only [hp] at hd
    by_cases htrue :
        (((!rowFull) || obs.inputBound) && decide (t.underused ≥ inconcHorizon obs t)) = true
    · rw [ite_eq_left htrue] at hd
      injection hd with hd2
      rw [← hd2]
      dsimp only
      exact trialExit_valid cfg st obs limit t h hp
    · rw [ite_eq_right htrue] at hd
      cases hd

theorem steadyAnchorDown_valid (r : Reading) (move : Nat) (hdown : moveDown move = true) :
    SteadyValid { Steady.default with move := move, anchor := some r } := by
  unfold SteadyValid Steady.default
  dsimp only
  refine ⟨by decide, by decide, ?_, ?_, ?_⟩
  · intro _; rfl
  · intro j hj; simp at hj
  · intro r' hr
    simp at hr
    subst hr
    exact hdown

theorem judgeWithReading_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (t : Trial) (reading : Reading) (h : ValidState cfg st limit)
    (hph : st.phase = .trial t) :
    ValidState cfg (judgeWithReading cfg st obs limit t reading).2.2
      (judgeWithReading cfg st obs limit t reading).1 := by
  have hwf := h.wf
  have hlow := h.limit_low
  have hhigh := h.limit_high
  have hceil := h.ceiling
  have hpv := h.phase_valid
  rw [hph] at hpv
  rcases hpv with ⟨htrial, harm⟩
  unfold judgeWithReading
  unfold Decision at *
  by_cases hearly : judgeEarlyExit cfg st obs limit t reading = true
  · rw [ite_eq_left hearly]
    dsimp only
    exact h
  · rw [ite_eq_right hearly]
    dsimp only
    by_cases hkept : judgeKept cfg st obs limit t reading = true
    · rw [ite_eq_left hkept]
      dsimp only
      by_cases hup : judgeUp limit t = true
      · rw [ite_eq_left hup]
        unfold ValidState
        refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
        · unfold ActiveCeilingValid at hceil ⊢; exact hceil
        · simp
        · intro s hs; simp at hs
        · exact steadyDefault_valid
      · rw [ite_eq_right hup]
        have hdown : moveDown t.move = true := by
          have hnotup : ¬ (limit > t.origin) := by
            intro hgt
            apply hup
            unfold judgeUp
            exact decide_eq_true hgt
          have hlt : limit < t.origin := by
            have hne := htrial.1
            omega
          exact (htrial.2.2.2.2.2.2).mp hlt
        have hsvalid : SteadyValid { Steady.default with move := t.move, anchor := some t.ref } :=
          steadyAnchorDown_valid t.ref t.move hdown
        unfold ValidState
        refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
        · unfold ActiveCeilingValid at hceil ⊢; exact hceil
        · simp
        · intro s hs; simp at hs
        · exact hsvalid
    · rw [ite_eq_right hkept]
      dsimp only
      exact trialExit_valid cfg st obs limit t h hph

theorem judgeTrial_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (rowFull : Bool) (h : ValidState cfg st limit) :
    ValidState cfg (judgeTrial cfg st obs limit rowFull).2.2
      (judgeTrial cfg st obs limit rowFull).1 := by
  unfold judgeTrial
  cases hp : st.phase with
  | steady s =>
    simp only
    exact h
  | settling s =>
    simp only
    exact h
  | trial t =>
    simp only
    cases hinc : trialInconclusive cfg st obs limit rowFull with
    | some d =>
      simp only
      exact trialInconclusive_valid cfg st obs limit rowFull h d hinc
    | none =>
      simp only
      cases hev : evidence st limit with
      | none =>
        simp only
        exact h
      | some reading =>
        simp only
        exact judgeWithReading_valid cfg st obs limit t reading h hp

theorem steadyWaitingValid (s : Steady) (h : SteadyValid s) :
    SteadyValid { s with waits := s.waits + 1 } := by
  unfold SteadyValid at h ⊢
  dsimp only
  rcases h with ⟨hb1, hb2, hbj, hjit, hanch⟩
  refine ⟨hb1, hb2, hbj, ?_, hanch⟩
  intro j hj
  have hh := hjit j hj
  exact ⟨hh.1, by omega⟩

theorem steadyJitterSetValid (s : Steady) (h : SteadyValid s) (j : Nat)
    (hbo : s.backoff > 1) (hwait : s.waits + 1 ≥ s.backoff) :
    SteadyValid { s with jitter := some j } := by
  unfold SteadyValid at h ⊢
  dsimp only
  rcases h with ⟨hb1, hb2, hbj, hjit, hanch⟩
  refine ⟨hb1, hb2, ?_, ?_, hanch⟩
  · intro h1; omega
  · intro j' hj'
    injection hj' with hjeq
    subst hjeq
    exact ⟨hbo, hwait⟩

theorem steadySkippedValid (s : Steady) (h : SteadyValid s) (move : Nat) :
    SteadyValid { s with waits := 0, move := move, anchor := none, jitter := none } := by
  unfold SteadyValid at h ⊢
  rcases h with ⟨hb1, hb2, hbj, hjit, hanch⟩
  refine ⟨hb1, hb2, ?_, ?_, ?_⟩
  · intro _; rfl
  · intro j hj; simp at hj
  · intro r hr; simp at hr

theorem openTrial_direction (cfg : Config) (st : State) (limit move : Nat)
    (h : ValidState cfg st limit)
    (hne : capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) ≠ limit) :
    ((capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) > limit) ↔
        moveUp move = true) ∧
    ((capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) < limit) ↔
        moveDown move = true) := by
  have hlow := h.limit_low
  have hwf := h.wf
  have h1le : 1 ≤ limit := by
    have := hwf.1; omega
  have hup_imp : moveUp move = true →
      capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) > limit := by
    intro hup
    have hraw : limit < applyMove limit move := applyMove_gt_of_moveUp limit move hup
    have hnew0ge : limit ≤ clamp cfg st (applyMove limit move) :=
      clamp_ge_of_ge cfg st limit (applyMove limit move) h (by omega)
    have hnewge : limit ≤ capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) :=
      capNearestSeenCeiling_ge_limit_of_new0_ge cfg st limit (clamp cfg st (applyMove limit move)) hlow hnew0ge
    omega
  have hdown_imp : moveDown move = true →
      capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) < limit := by
    intro hdown
    have hraw : applyMove limit move < limit := applyMove_lt_of_moveDown limit move h1le hdown
    have hnew0le : clamp cfg st (applyMove limit move) ≤ limit :=
      clamp_le_of_le cfg st limit (applyMove limit move) hlow (by omega)
    have hnew_eq : capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) =
        clamp cfg st (applyMove limit move) :=
      capNearestSeenCeiling_eq_new0_of_le cfg st limit (clamp cfg st (applyMove limit move)) hlow hnew0le
    omega
  constructor
  · constructor
    · intro hgt
      rcases moveUp_or_down move with hup | hdn
      · exact hup
      · have := hdown_imp hdn; omega
    · exact hup_imp
  · constructor
    · intro hlt
      rcases moveUp_or_down move with hup | hdn
      · have := hup_imp hup; omega
      · exact hdn
    · exact hdown_imp

theorem openAfterJitter_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (phase : Steady) (reading : Reading) (canWiden : Bool) (h : ValidState cfg st limit)
    (hph : st.phase = .steady phase) (hstall : st.stallArmed = true) :
    ValidState cfg (openAfterJitter cfg st obs limit phase reading canWiden).2.2
      (openAfterJitter cfg st obs limit phase reading canWiden).1 := by
  have hwf := h.wf
  have hlow := h.limit_low
  have hhigh := h.limit_high
  have hceil := h.ceiling
  have hlen := h.samples_len
  have hstalls := h.samples_stall
  have hpv := h.phase_valid
  rw [hph] at hpv
  unfold openAfterJitter
  unfold Decision at *
  dsimp only
  generalize hmove : openMove st limit phase canWiden = move
  generalize hnew : capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) = new
  by_cases hskip : openTrialSkipGuard st limit new move = true
  · rw [ite_eq_left hskip]
    dsimp only
    unfold ValidState
    refine ⟨hwf, hlow, hhigh, ?_, ?_, ?_, ?_⟩
    · unfold ActiveCeilingValid at hceil ⊢
      simpa using hceil
    · simp
    · intro s hs; simp at hs
    · show SteadyValid _
      exact steadySkippedValid phase hpv (move + 1)
  · rw [ite_eq_right hskip]
    dsimp only
    have hne_new : new ≠ limit := by
      intro heq
      apply hskip
      unfold openTrialSkipGuard
      simp [heq]
    have hne_expr : capNearestSeenCeiling st limit (clamp cfg st (applyMove limit move)) ≠ limit := by
      intro heq
      apply hne_new
      rw [← hnew, heq]
    have hdir := openTrial_direction cfg st limit move h hne_expr
    have hnew0_bounds : cfg.minLimit ≤ clamp cfg st (applyMove limit move) ∧
        clamp cfg st (applyMove limit move) ≤ cfg.maxLimit := by
      constructor
      · exact clamp_ge_min cfg st _
      · exact clamp_le_max cfg hwf st _
    have hnew_low : cfg.minLimit ≤ new := by
      rw [← hnew]
      exact capNearestSeenCeiling_ge_min cfg st limit _ hlow hnew0_bounds.1
    have hnew_high : new ≤ cfg.maxLimit := by
      rw [← hnew]
      exact Nat.le_trans (capNearestSeenCeiling_le st limit _) hnew0_bounds.2
    have hceil_new : ActiveCeilingValid cfg st new := by
      unfold ActiveCeilingValid at hceil ⊢
      cases hc : st.ceiling with
      | none => trivial
      | some c =>
        simp only [hc] at hceil ⊢
        refine ⟨hceil.1, ?_⟩
        have hb := clamp_ceiling cfg st c hc (applyMove limit move)
        have hle := capNearestSeenCeiling_le st limit (clamp cfg st (applyMove limit move))
        rw [hnew] at hle
        omega
    rw [hnew] at hdir
    exact ⟨hwf, hnew_low, hnew_high, hceil_new, Nat.zero_le _, by simp,
      ⟨hne_new.symm, hpv.1, hpv.2.1, hlow, hhigh, hdir⟩, hstall⟩

theorem openTrial_valid (cfg : Config) (roll : Nat) (st : State) (obs : Obs) (limit : Nat)
    (wire : Bool) (h : ValidState cfg st limit) :
    ValidState cfg (openTrial cfg roll st obs limit wire).2.2 (openTrial cfg roll st obs limit wire).1 := by
  unfold openTrial
  cases hev : evidence st limit with
  | none => exact h
  | some r =>
    simp only
    split
    · exact h
    next hg =>
      have hn : r.nothing = false := by simp [trialHoldGuard] at hg; exact hg.1
      obtain ⟨x, hx, hxpos⟩ := evidence_some_nothing_false st limit r hev hn
      have armed := h.samples_stall x hx hxpos
      cases hp : st.phase with
      | trial | settling => exact h
      | steady p =>
        have hv := h.phase_valid
        simp only [hp] at hv
        simp only
        split
        · exact ⟨h.wf, h.limit_low, h.limit_high, h.ceiling, Nat.zero_le _, by simp,
            steadyWaitingValid p hv⟩
        next due =>
          split
          · exact h
          split
          next hj =>
            have hb : p.backoff > 1 := by
              have lo := hv.1
              apply Classical.byContradiction; intro he
              have heq : p.backoff = 1 := by omega
              simp [jitterValue, hv.2.2.1 heq, heq] at hj
            exact ⟨h.wf, h.limit_low, h.limit_high, h.ceiling, h.samples_len, h.samples_stall,
              steadyJitterSetValid p hv _ hb (by omega)⟩
          · exact openAfterJitter_valid cfg st obs limit p r _ h hp armed

theorem bpPlan_limit (st : State) (limit : Nat) :
    (bpPlan st limit).1.limit = min limit (st.ceiling.map Ceiling.limit |>.getD limit) := by
  cases hc : st.ceiling <;> simp [bpPlan, hc]

theorem cutForBackpressure_valid (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) :
    ValidState cfg (cutForBackpressure cfg st obs limit).2.2 (cutForBackpressure cfg st obs limit).1 := by
  unfold cutForBackpressure
  apply cut_valid _ _ _ _ _ _ st.ceiling
  · exact h
  · refine ⟨?_, Nat.le_max_left _ _⟩
    rw [bpPlan_limit]
    have hc := h.ceiling
    have hl := h.limit_low
    unfold ActiveCeilingValid at hc
    cases he : st.ceiling <;> simp [he] at hc ⊢ <;> omega

/-- Every cut from this branch, including the floor case, installs the tightened ceiling. -/
theorem bp_branch_bound (cfg : Config) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) :
    let d := cutForBackpressure cfg st obs limit
    ∃ c, d.2.2.ceiling = some c ∧ c.limit = min limit (st.ceiling.map Ceiling.limit |>.getD limit) ∧
      d.1 ≤ max cfg.minLimit (below c.limit) := by
  have hc : (cutForBackpressure cfg st obs limit).2.2.ceiling = some (bpPlan st limit).1 := by
    unfold cutForBackpressure cut
    simp only
    cases st.phase <;> simp only <;> split <;> rfl
  have bound := (cutForBackpressure_valid cfg st obs limit h).ceiling
  unfold ActiveCeilingValid at bound
  rw [hc] at bound
  exact ⟨_, hc, bpPlan_limit st limit, bound.2⟩

theorem valid_state_preserved_by_step (cfg : Config) (roll : Nat) (st : State) (obs : Obs)
    (limit : Nat) (h : ValidState cfg st limit) :
    ValidState cfg (step cfg roll st obs limit).2.2 (step cfg roll st obs limit).1 := by
  have hv := observe_valid cfg st obs limit h
  unfold step
  generalize observe cfg st obs limit = result at hv ⊢
  rcases result with ⟨s, parked, row, wire⟩
  change ValidState cfg s limit at hv
  have hc : ActiveCeilingValid cfg s cfg.minLimit := by
    have he := hv.ceiling
    unfold ActiveCeilingValid at he ⊢
    cases hx : s.ceiling with
    | none => trivial
    | some c => rw [hx] at he; exact ⟨he.1, Nat.le_max_left _ _⟩
  unfold dispatch
  simp only
  cases hp : s.phase <;> simp only
  all_goals try exact hv
  all_goals
    split
    · exact cutForBackpressure_valid cfg s obs limit hv
    split
    · exact cut_valid cfg s obs limit _ _ s.ceiling hv hc
    cases hi : trialInconclusive cfg s obs limit row with
    | some d => exact trialInconclusive_valid cfg s obs limit row hv d hi
    | none =>
      simp only
      split
      · exact hv
      split
      · exact hv
      first
      | split
        · exact hv
        · exact judgeTrial_valid cfg s obs limit row hv
      | split
        · exact hv
        · exact openTrial_valid cfg roll s obs limit wire hv

/-- Auto.note_pause with the current admission limit supplied. -/
def note_pause (cfg : Config) (st : State) (limit : Nat) : Decision :=
  let new := match st.phase with
    | .trial t => if limit > t.origin then clamp cfg st t.origin else limit
    | _ => limit
  let p := match st.phase with | .steady s => s | _ => Steady.default
  (new, .holdBreaker, { st with phase := .steady p, samples := [], silent := 0 })

theorem note_pause_safety (cfg : Config) (st : State) (limit : Nat) (h : ValidState cfg st limit) :
    let d := note_pause cfg st limit
    ValidState cfg d.2.2 d.1 ∧
    d.2.2.phase = .steady (match st.phase with | .steady p => p | _ => Steady.default) ∧
    d.2.2.samples = [] ∧ d.2.2.silent = 0 ∧ d.2.2.ceiling = st.ceiling ∧
    d.2.2.seenCeiling = st.seenCeiling ∧ d.2.2.stallArmed = st.stallArmed ∧
    (∀ t, st.phase = .trial t → limit > t.origin → d.1 = clamp cfg st t.origin) := by
  refine ⟨?_, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  · have hv := h.phase_valid
    unfold note_pause
    cases hp : st.phase <;> simp only [hp] at hv ⊢
    · exact ⟨h.wf, h.limit_low, h.limit_high, h.ceiling, Nat.zero_le _, by simp, hv⟩
    · split
      · exact ⟨h.wf, clamp_ge_min _ _ _, clamp_le_max _ h.wf _ _,
          activeCeiling_clamp _ _ _ _ h.ceiling, Nat.zero_le _, by simp, steadyDefault_valid⟩
      · exact ⟨h.wf, h.limit_low, h.limit_high, h.ceiling, Nat.zero_le _, by simp, steadyDefault_valid⟩
    · exact ⟨h.wf, h.limit_low, h.limit_high, h.ceiling, Nat.zero_le _, by simp, steadyDefault_valid⟩
  · intro t hp hu; simp [note_pause, hp, hu]

/-! ### Trial progress: account for the *bounded* rolling evidence window. -/

private theorem sum_append_one (xs : List Sample) (x : Sample) :
    sumCompletions (xs ++ [x]) = sumCompletions xs + x.completions := by
  induction xs <;> simp_all [sumCompletions, Nat.add_assoc]

/-- After n productive ticks in a Trial every retained suffix contains at least the contributions
of its most recent min(n, length) ticks, and `evidenceSliceList true xs` covers `min limit (k * (n - 1))`. -/
private structure Credit (xs : List Sample) (n k limit : Nat) : Prop where
  suffix : ∀ j ≤ xs.length, k * min n (xs.length - j) ≤ sumCompletions (xs.drop j)
  total : min limit (k * (n - 1)) ≤ sumCompletions (evidenceSliceList true xs)
  size : min 2 n ≤ xs.length

private theorem credit_trim {xs : List Sample} {n k limit : Nat} (h : Credit xs n k limit) :
    Credit (trimSamples xs limit true) n k limit := by
  unfold trimSamples
  split
  · split
    next rest hdrop =>
      dsimp only
      split
      next cond =>
        have hlt : rest.length < xs.length := dropThroughFirstPos_lt hdrop
        obtain ⟨m, _, hml, hrest⟩ := dropThroughFirstPos_drop hdrop
        have hsub : Credit rest n k limit := by
          refine ⟨?_, Nat.le_trans (Nat.min_le_left _ _) cond.2, ?_⟩
          · intro j hj
            rw [hrest, List.drop_drop, List.length_drop]
            rw [hrest, List.length_drop] at hj
            have hs := h.suffix (m + j) (by omega)
            have : xs.length - m - j = xs.length - (m + j) := by omega
            rw [this]
            exact hs
          · have hlen : (evidenceSliceList true rest).length ≤ rest.length := by
              cases rest with
              | nil => simp [evidenceSliceList]
              | cons a b => simp only [evidenceSliceList]; split <;> simp
            have hge := cond.1
            unfold MAX_SAMPLES at hge
            omega
        exact credit_trim hsub
      · exact h
    · exact h
  · exact h
termination_by xs.length

private theorem credit_next {xs : List Sample} {n k limit : Nat} (h : Credit xs n k limit)
    (rate : limit ≤ k * (MAX_EVIDENCE_TICKS - 1)) (x : Sample) (hx : k ≤ x.completions) :
    Credit (keepSamples (xs ++ [x]) limit true) (n+1) k limit := by
  have ha : Credit (xs ++ [x]) (n+1) k limit := by
    constructor
    · intro j hj
      by_cases le : j ≤ xs.length
      · rw [List.drop_append_of_le_length le, sum_append_one]
        have eq : min (n+1) ((xs ++ [x]).length - j) = min n (xs.length - j) + 1 := by
          simp; omega
        rw [eq, Nat.mul_succ]
        exact Nat.add_le_add (h.suffix j le) hx
      · have : (xs ++ [x]).length - j = 0 := by simp; omega
        rw [this]; simp
    · cases xs with
      | nil =>
        have hn0 : n = 0 := by have := h.size; simp at this; omega
        subst hn0; simp
      | cons a rest =>
        have heq : evidenceSliceList true ((a :: rest) ++ [x]) = evidenceSliceList true (a :: rest) ++ [x] := by
          rw [List.cons_append]; simp only [evidenceSliceList]; split <;> simp
        rw [heq, sum_append_one]
        have ht := h.total
        cases n with
        | zero => simp
        | succ m =>
          simp only [Nat.add_sub_cancel] at ht ⊢
          rw [Nat.mul_succ]
          omega
    · have := h.size; simp; omega
  unfold keepSamples
  apply credit_trim
  generalize xs ++ [x] = ys at ha ⊢
  split
  next big =>
    let d := ys.length - MAX_EVIDENCE_TICKS
    have hd : d ≤ ys.length := Nat.sub_le _ _
    have len : ys.length - d = MAX_EVIDENCE_TICKS := by unfold d; omega
    constructor
    · intro j hj
      rw [List.drop_drop, List.length_drop, Nat.sub_sub]
      rw [List.length_drop] at hj
      exact ha.suffix _ (by omega)
    · have hdrop1_le : sumCompletions ((ys.drop d).drop 1) ≤ sumCompletions (evidenceSliceList true (ys.drop d)) := by
        cases hys : ys.drop d with
        | nil => simp [evidenceSliceList]
        | cons a rest => simp only [evidenceSliceList, List.drop_succ_cons, List.drop_zero]; split <;> simp [sumCompletions]
      rw [List.drop_drop] at hdrop1_le
      have hs := ha.suffix (d + 1) (by unfold MAX_EVIDENCE_TICKS at len; omega)
      have len1 : ys.length - (d + 1) = MAX_EVIDENCE_TICKS - 1 := by omega
      rw [len1] at hs
      have hle : k * min n (MAX_EVIDENCE_TICKS - 1) ≤ sumCompletions (evidenceSliceList true (ys.drop d)) := by
        have hm : min n (MAX_EVIDENCE_TICKS - 1) ≤ min (n + 1) (MAX_EVIDENCE_TICKS - 1) := by omega
        exact Nat.le_trans (Nat.mul_le_mul_left k hm) (Nat.le_trans hs hdrop1_le)
      cases Nat.le_total n (MAX_EVIDENCE_TICKS - 1) with
      | inl le =>
        rw [Nat.min_eq_left le] at hle
        simpa using Nat.le_trans (Nat.min_le_right _ _) hle
      | inr ge =>
        rw [Nat.min_eq_right ge] at hle
        simpa using Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans rate hle)
    · rw [List.length_drop, len]; unfold MAX_EVIDENCE_TICKS; omega
  · simpa using ha

private theorem drop_last_mem (xs : List Sample) (x : Sample) (j : Nat) (hj : j ≤ xs.length) :
    x ∈ (xs ++ [x]).drop j := by simp [List.drop_append_of_le_length hj]

private theorem trim_last (xs : List Sample) (x : Sample) (limit : Nat) (inTrial : Bool) :
    ∃ ys, trimSamples (xs ++ [x]) limit inTrial = ys ++ [x] := by
  unfold trimSamples
  split
  · split
    next rest hdrop =>
      dsimp only
      split
      next cond =>
        have hlt : rest.length < (xs ++ [x]).length := dropThroughFirstPos_lt hdrop
        obtain ⟨k, _, hkle, hrest⟩ := dropThroughFirstPos_drop hdrop
        have hne : rest ≠ [] := by
          intro hnil
          rw [hnil] at cond
          simp [evidenceSliceList, MAX_SAMPLES] at cond
        have hkle2 : k ≤ xs.length := by
          by_cases hgt : k > xs.length
          · have heq : k = xs.length + 1 := by simp at hkle; omega
            rw [heq, show xs.length + 1 = (xs ++ [x]).length by simp, List.drop_length] at hrest
            exact absurd hrest hne
          · omega
        rw [List.drop_append_of_le_length hkle2] at hrest
        rw [hrest]
        have : (xs.drop k ++ [x]).length < (xs ++ [x]).length := by rw [← hrest]; exact hlt
        exact trim_last (xs.drop k) x limit inTrial
      · exact ⟨xs, rfl⟩
    · exact ⟨xs, rfl⟩
  · exact ⟨xs, rfl⟩
termination_by (xs ++ [x]).length

private theorem accumulated_evidence (st : State) (xs : List Sample) (x : Sample) (limit : Nat) (t : Trial)
    (hp : st.phase = .trial t)
    (he : st.samples = keepSamples (xs ++ [x]) limit true) (hx : 0 < x.completions) (ht : 0 < x.dt)
    (size : 2 ≤ st.samples.length) (total : limit ≤ sumCompletions (evidenceSlice st)) :
    ∃ r, evidence st limit = some r := by
  have last : ∃ ys, st.samples = ys ++ [x] := by
    rw [he, keepSamples]
    let d := if (xs ++ [x]).length > MAX_EVIDENCE_TICKS then (xs ++ [x]).length - MAX_EVIDENCE_TICKS else 0
    have le : d ≤ xs.length := by simp [d, MAX_EVIDENCE_TICKS]; split <;> omega
    rw [List.drop_append_of_le_length le]
    exact trim_last _ _ _ _
  obtain ⟨ys, hy⟩ := last
  have hys_ne : ys ≠ [] := by
    intro h0; rw [h0] at hy; rw [hy] at size; simp at size
  have hused_last : ∃ zs, evidenceSlice st = zs ++ [x] := by
    unfold evidenceSlice
    rw [hp, hy]
    simp only [isTrialPhase]
    cases ys with
    | nil => exact absurd rfl hys_ne
    | cons a rest =>
      rw [List.cons_append]
      simp only [evidenceSliceList]
      split
      · exact ⟨rest, rfl⟩
      · exact ⟨a :: rest, rfl⟩
  obtain ⟨zs, hzs⟩ := hused_last
  have hne_used : (evidenceSlice st).isEmpty = false := by rw [hzs]; simp
  have recent : (recentSamples (evidenceSlice st)).any (fun s => decide (s.completions > 0)) = true := by
    apply List.any_eq_true.mpr
    refine ⟨x, ?_, by simp [hx]⟩
    rw [recentSamples, hzs]; apply drop_last_mem; simp [MAX_SAMPLES]
  have pos : ∀ ws : List Sample, x ∈ ws → 0 < sumDt ws := by
    intro ws; induction ws with
    | nil => simp
    | cons z ws ih =>
      rw [List.mem_cons, sumDt]
      rintro (rfl | hm)
      · omega
      · have := ih hm; omega
  have dt := pos (evidenceSlice st) (by rw [hzs]; simp)
  simp [evidence, Nat.not_lt.mpr size, hne_used, Nat.not_lt.mpr total, recent, Nat.ne_of_gt dt]

private theorem observe_trial (cfg : Config) (st : State) (obs : Obs) (limit : Nat) (t : Trial)
    (hp : st.phase = .trial t) (hpark : isParked obs = false) :
    ∃ s wire, observe cfg st obs limit = (s, false, rowFullAt obs limit, wire) ∧
      s.phase = .trial (trialNext obs t false (rowFullAt obs limit)) ∧
      s.clock = st.clock + obs.tick ∧
      (rowFullAt obs limit = true → obs.inputBound = false →
        s.samples = keepSamples (st.samples ++ [sampleOf obs s.clock]) limit true) := by
  let a := releaseCeiling cfg limit (observeBase st obs)
  have ha : a.phase = .trial t ∧ a.clock = st.clock + obs.tick ∧ a.samples = st.samples := by
    unfold a releaseCeiling
    cases (observeBase st obs).ceiling <;> simp [observeBase, hp]
    split <;> simp
  let b := { a with phase := .trial (trialNext obs t false (rowFullAt obs limit)) }
  refine ⟨finishObserve obs limit b false (rowFullAt obs limit), decide (5 * wireOccupancy obs ≥ 4 * limit), ?_, ?_⟩
  · have hphase := ha.1
    unfold a at hphase
    simp only [observe, observePre, hpark, updateTrialPhase, hphase, b]; rfl
  · unfold finishObserve
    simp only [b, ha.2.1, ha.2.2, isTrialPhase]
    cases rowFullAt obs limit <;> cases obs.inputBound <;> simp

/-- Includes a cut request at the floor: even without changing the limit it ends the trial. -/
def TrialExit (d : Decision) : Prop :=
  (∀ t, d.2.2.phase ≠ .trial t) ∧
  (d.2.1 = .cutBp ∨ d.2.1 = .cutStall ∨ d.2.1 = .holdFloor ∨
    d.2.1 = .trialInconclusive ∨ d.2.1 = .holdKept ∨ d.2.1 = .revert)

private theorem trial_dispatch (cfg : Config) (roll : Nat) (s : State) (obs : Obs) (limit : Nat)
    (t : Trial) (row wire : Bool) (hp : s.phase = .trial t)
    (noExit : ¬TrialExit (dispatch cfg roll s obs limit false row wire)) :
    (dispatch cfg roll s obs limit false row wire).1 = limit ∧
    (dispatch cfg roll s obs limit false row wire).2.2 = s ∧
    ((row = false ∨ obs.inputBound = true) → t.underused < inconcHorizon obs t) ∧
    (row = true → obs.inputBound = false → t.ticks ≥ 3 → s.clock ≥ settledBy t → evidence s limit = none) := by
  unfold dispatch at *
  simp only [hp] at noExit ⊢
  split at noExit
  · simp only [cutForBackpressure, cut, hp] at noExit
    split at noExit <;> simp [TrialExit, settle] at noExit
  next hb =>
    rw [ite_eq_right hb]
    split at noExit
    · simp only [cut, hp] at noExit
      split at noExit <;> simp [TrialExit, settle] at noExit
    next hs =>
      rw [ite_eq_right hs]
      cases hi : trialInconclusive cfg s obs limit row with
      | some d =>
        simp only [hi] at noExit
        simp only [trialInconclusive, hp] at hi
        split at hi
        · injection hi with he; subst d; simp [TrialExit, settle] at noExit
        · contradiction
      | none =>
        have hinc : (row = false ∨ obs.inputBound = true) → t.underused < inconcHorizon obs t := by
          simp [trialInconclusive, hp] at hi
          exact hi
        simp only [hi, judgeTrial, hp, Bool.false_eq_true, ↓reduceIte] at noExit ⊢
        by_cases ho : obs.inputBound = true
        · rw [ite_eq_left ho]; exact ⟨rfl, rfl, hinc, by simp [ho]⟩
        · rw [ite_eq_right ho] at noExit ⊢
          cases row with
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at noExit ⊢
            cases he : evidence s limit with
            | none => exact ⟨rfl, rfl, hinc, by simp⟩
            | some r =>
              simp only [he, judgeWithReading] at noExit
              split at noExit
              next early =>
                refine ⟨by simp [judgeWithReading, early], by simp [judgeWithReading, early], hinc, ?_⟩
                intro _ _ ht hc
                simp [judgeEarlyExit, judgeSettled, ht, hc] at early
              · split at noExit <;> simp [TrialExit, settle] at noExit
          | false =>
            simp only [Bool.not_false, ↓reduceIte] at noExit ⊢
            exact ⟨trivial, trivial, fun _ => hinc (Or.inl rfl), by simp⟩

/-- A finite stream of actual steps, stopped at the first exit. k = 0 selects continuous
underuse (including input starvation); positive k selects a lower bound on completions
per usable tick. The time bounds are on the updated, possibly newly learned latencies. -/
theorem trial_termination_no_wedge (cfg : Config) (bound k : Nat)
    (window : Nat → Nat) (st : Nat → State) (obs : Nat → Obs) (roll : Nat → Nat) (t₀ : Trial)
    (start : (st 0).phase = .trial t₀) (positive : 0 < bound)
    (run : ∀ i, i < bound →
      let d := step cfg (roll i) (st i) (obs i) (window i)
      window (i+1) = d.1 ∧ st (i+1) = d.2.2)
    (progress : ∀ i, i < bound → ∀ t, (st i).phase = .trial t →
      let o := obs i
      let limit := window i
      let full := rowFullAt o limit
      let next := trialNext o t false full
      o.tick > 0 ∧ isParked o = false ∧
      (if k = 0 then (full = false ∨ o.inputBound = true) ∧ inconcHorizon o next ≤ bound
       else full = true ∧ o.inputBound = false ∧ k ≤ o.successes ∧
         settledBy next ≤ (st 0).clock + bound ∧ 3 ≤ bound ∧
         limit ≤ k * (MAX_EVIDENCE_TICKS - 1) ∧ limit ≤ k * (bound - 1))) :
    ∃ i, i < bound ∧ TrialExit (step cfg (roll i) (st i) (obs i) (window i)) := by
  apply Classical.byContradiction
  intro never
  have inv (n : Nat) (hn : n ≤ bound) : n < bound ∧ ∃ t, (st n).phase = .trial t ∧
      (st 0).clock + n ≤ (st n).clock ∧
      (if k = 0 then n ≤ t.underused else n ≤ t.ticks ∧ Credit (st n).samples n k (window n)) := by
    induction n with
    | zero =>
      refine ⟨positive, t₀, start, Nat.le_refl _, ?_⟩
      split
      · omega
      · refine ⟨Nat.zero_le _, ?_⟩
        constructor <;> simp
    | succ i ih =>
      let limit := window i
      obtain ⟨hi, t, hp, clock, hist⟩ := ih (by omega)
      obtain ⟨tick, park, mode⟩ := progress i hi t hp
      obtain ⟨s, wire, he, phase, time, samples⟩ := observe_trial cfg (st i) (obs i) (window i) t hp park
      have noExit : ¬TrialExit (step cfg (roll i) (st i) (obs i) (window i)) := fun ex => never ⟨i, hi, ex⟩
      obtain ⟨win, tr⟩ := run i hi
      simp only [step, he] at noExit tr win
      obtain ⟨held, same, under, busy⟩ := trial_dispatch _ _ _ _ _ _ _ _ phase noExit
      rw [same] at tr
      let next := trialNext (obs i) t false (rowFullAt (obs i) limit)
      have clock' : (st 0).clock + (i+1) ≤ s.clock := by omega
      rw [tr, win, held]
      suffices i+1 < bound ∧
          (if k = 0 then i+1 ≤ next.underused else i+1 ≤ next.ticks ∧ Credit s.samples (i+1) k limit) from
        ⟨this.1, next, phase, clock', this.2⟩
      by_cases hk : k = 0
      · rw [ite_eq_left hk] at hist mode ⊢
        have inc : next.underused = t.underused + (obs i).tick := by
          rcases mode.1 with full | input
          · simp [next, trialNext, limit, full]
          · simp [next, trialNext, input]
        have lt : next.underused < bound := Nat.lt_of_lt_of_le (under mode.1) mode.2
        omega
      · rw [ite_eq_right hk] at hist mode ⊢
        obtain ⟨ticks, cprev⟩ := hist
        obtain ⟨full, input, count, settleTime, three, rate, enough⟩ := mode
        have ticks' : i+1 ≤ next.ticks := by
          have : next.ticks = t.ticks + 1 := by simp [next, trialNext, limit, full, input]
          omega
        have hs := samples full input
        have credit : Credit s.samples (i+1) k limit := by
          rw [hs]; exact credit_next cprev rate _ count
        refine ⟨?_, ticks', credit⟩
        apply Nat.lt_of_le_of_ne hn
        intro eq
        rw [← eq] at three settleTime enough
        have size := credit.size
        have total := credit.total
        have htot : limit ≤ sumCompletions (evidenceSlice s) := by
          unfold evidenceSlice isTrialPhase
          rw [phase]
          exact Nat.le_trans (Nat.le_min.mpr ⟨Nat.le_refl _, enough⟩) total
        obtain ⟨r, hr⟩ := accumulated_evidence s _ _ _ _ phase hs (Nat.lt_of_lt_of_le (by omega : 0 < k) count)
          tick (by omega) htot
        rw [busy full input (Nat.le_trans three ticks') (Nat.le_trans settleTime clock')] at hr
        contradiction

  exact Nat.lt_irrefl _ (inv bound (Nat.le_refl _)).1

/-- `cut:bp` can only come from the backpressure branch. The ceiling being
 tightened is the one *after* this tick's possible expiry in `_observe`. -/
theorem ceiling_bound_after_cut (cfg : Config) (roll : Nat) (st : State) (obs : Obs) (limit : Nat)
    (h : ValidState cfg st limit) (bp : (step cfg roll st obs limit).2.1 = .cutBp) :
    let d := step cfg roll st obs limit
    let seen := (observe cfg st obs limit).1.ceiling
    ∃ c, d.2.2.ceiling = some c ∧ c.limit = min limit (seen.map Ceiling.limit |>.getD limit) ∧
      d.1 ≤ max cfg.minLimit (below c.limit) := by
  have hv := observe_valid cfg st obs limit h
  unfold step at bp ⊢
  generalize observe cfg st obs limit = result at hv bp ⊢
  rcases result with ⟨s, parked, row, wire⟩
  simp only at bp ⊢
  suffices dispatch cfg roll s obs limit parked row wire = cutForBackpressure cfg s obs limit by
    rw [this]; exact bp_branch_bound _ _ _ _ hv
  cases hp : s.phase <;> simp only [dispatch, hp] at bp ⊢
  all_goals try contradiction
  all_goals
    split
    · rfl
    next hb =>
      rw [ite_eq_right hb] at bp
      split at bp
      · simp only [cut, hp] at bp; split at bp <;> contradiction
      cases hi : trialInconclusive cfg s obs limit row with
      | some d =>
        simp only [hi] at bp
        simp only [trialInconclusive, hp] at hi
        first
        | contradiction
        | split at hi
          · injection hi with he; subst d; contradiction
          · contradiction
      | none =>
        simp only [hi, judgeTrial, openTrial, hp] at bp
        split at bp
        · contradiction
        split at bp
        · contradiction
        cases he : evidence s limit <;> simp only [he, judgeWithReading] at bp
        all_goals repeat' first | contradiction | split at bp
        all_goals simp only [openAfterJitter] at bp
        all_goals split at bp <;> simp only at bp <;> split at bp <;> contradiction

end Saturate.Controller
