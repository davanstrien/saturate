import Init

/-! `saturate/transport.py:217-497`. One step is a synchronous segment of one
coroutine. The FIFO head reserves the lock while sleeping until `_next_probe_at`;
only the returned trial lease counts as an active probe. A passive caller can
retry on notification but cannot bypass the queue. -/
namespace Saturate.Breaker

structure Config where
  threshold : Nat := 8
  probeInterval : Nat := 1
  maxOpen : Option Nat := some 600 -- none = infinite

inductive Deadline where
  | closed
  | untilTime (time : Nat)
  | infinite
  deriving DecidableEq

structure Gate where
  epoch : Nat := 0                  -- Python opens (trip count)
  generation : Nat := 0             -- ghost: trip, reschedule or close
  consecutive : Nat := 0
  dead : Bool := false
  deadline : Deadline := .closed
  nextProbeAt : Nat := 0

structure Attempt where
  id : Nat
  epoch : Nat
  trial : Bool
  deadline : Deadline
  deriving DecidableEq

structure State where
  gate : Gate := {}
  now : Nat := 0
  probing : Bool := false
  active : List Attempt := []
  waiters : List Nat := []
  passive : List Nat := []

def expire (g : Gate) (now : Nat) : Gate :=
  match g.deadline with
  | .untilTime d => if now ≥ d then { g with dead := true, deadline := .closed } else g
  | _ => g

theorem expire_epoch (g : Gate) (now : Nat) :
    (expire g now).epoch = g.epoch ∧ (expire g now).generation = g.generation := by
  unfold expire; split <;> first | exact ⟨rfl, rfl⟩ | split <;> exact ⟨rfl, rfl⟩

/-- `retryAfter` is zero for missing, negative or nonfinite values. -/
def boundedDelay (cfg : Config) (base retryAfter : Nat) : Nat :=
  max base (if cfg.maxOpen.isNone then min retryAfter 86400 else retryAfter)

inductive Result where
  | success
  | failure (retryAfter : Nat)
  | cancel

inductive Change where
  | inert
  | count (n : Nat)
  | trip (retryAfter : Nat)
  | reschedule (retryAfter : Nat)
  | close
  deriving DecidableEq

/-- `_record_success` and `_record_failure`, after the shared expiry check. -/
def change (cfg : Config) (g : Gate) (a : Attempt) (result : Result) : Change :=
  if g.dead || a.epoch != g.epoch then .inert
  else match result with
  | .cancel => .inert
  | .success =>
    if g.deadline = .closed then .count 0 else if a.trial then .close else .inert
  | .failure ra =>
    if g.deadline ≠ .closed then if a.trial then .reschedule ra else .inert
    else if g.consecutive + 1 ≥ cfg.threshold then .trip ra else .count (g.consecutive + 1)

def applyChange (cfg : Config) (g : Gate) (now : Nat) : Change → Gate
  | .inert => g
  | .count n => { g with consecutive := n }
  | .trip ra =>
    let deadline := match cfg.maxOpen with
      | some n => Deadline.untilTime (now + n)
      | none => Deadline.infinite
    expire { g with
      epoch := g.epoch + 1, generation := g.generation + 1,
      consecutive := g.consecutive + 1, deadline := deadline,
      nextProbeAt := now + boundedDelay cfg 0 ra } now
  | .reschedule ra => { g with
      generation := g.generation + 1,
      nextProbeAt := now + boundedDelay cfg cfg.probeInterval ra }
  | .close => { g with generation := g.generation + 1, deadline := .closed, consecutive := 0 }

/-- `_acquire` and `_acquire_passive`. Request ids name single-use leases.
A blocked caller repeats `acquire` with its own id after a wakeup. -/
def acquire (s : State) (id : Nat) (canProbe : Bool) : State :=
  let pop := { s with waiters := s.waiters.erase id, passive := s.passive.erase id }
  if s.gate.dead then pop
  else if s.gate.deadline = .closed then
    { pop with active := ⟨id, s.gate.epoch, false, .closed⟩ :: s.active }
  else if !canProbe && !(s.waiters.contains id) && (s.probing || !s.waiters.isEmpty) then
    if s.passive.contains id then s else { s with passive := s.passive ++ [id] }
  else
    let queue := if s.waiters.contains id then s.waiters else s.waiters ++ [id]
    if !s.probing && queue.head? == some id && s.now ≥ s.gate.nextProbeAt then
      { pop with probing := true, active := ⟨id, s.gate.epoch, true, s.gate.deadline⟩ :: s.active }
    else { s with waiters := queue, passive := pop.passive }

/-- Settlement is single-use. Trial release is unconditional, even if the shared
outage expired and Python raises in `check_alive` (the `finally` clause). -/
def settle (cfg : Config) (s : State) (a : Attempt) (r : Result) : State :=
  if a ∈ s.active then
    { s with
      gate := applyChange cfg s.gate s.now (change cfg s.gate a r),
      active := s.active.filter (· != a), probing := if a.trial then false else s.probing }
  else s

inductive Event where
  | acquire (id : Nat) (canProbe : Bool)
  | cancelWaiter (id : Nat)
  | settle (a : Attempt) (result : Result)
  | advanceClock (dt : Nat)
  | checkAlive

def checked (s : State) : State := { s with gate := expire s.gate s.now }

def step (cfg : Config) (s : State) : Event → State
  | .advanceClock dt => { s with now := s.now + dt }
  | .checkAlive => checked s
  | .acquire id canProbe => acquire (checked s) id canProbe
  | .cancelWaiter id => { s with waiters := s.waiters.erase id, passive := s.passive.erase id }
  | .settle a r => settle cfg (checked s) a r

/-- Strict versioning is a ghost specification, not the lease epoch. -/
theorem epoch_on_change (cfg : Config) (g : Gate) (now : Nat) (c : Change) :
    let next := applyChange cfg g now c
    next.epoch = g.epoch + (match c with | .trip _ => 1 | _ => 0) ∧
    next.generation = g.generation +
      (match c with | .trip _ | .reschedule _ | .close => 1 | _ => 0) := by
  cases c <;> first | exact ⟨rfl, rfl⟩ | exact expire_epoch _ _

private theorem acquire_gate (s : State) (id : Nat) (canProbe : Bool) :
    (acquire s id canProbe).gate = s.gate := by
  unfold acquire; simp only; repeat' first | rfl | split

theorem epoch_monotonic (cfg : Config) (s : State) (e : Event) :
    s.gate.epoch ≤ (step cfg s e).gate.epoch ∧ s.gate.generation ≤ (step cfg s e).gate.generation := by
  have hc := expire_epoch s.gate s.now
  cases e with
  | advanceClock | cancelWaiter => exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  | checkAlive => simp [step, checked, hc]
  | acquire => simp only [step, acquire_gate, checked, hc, Nat.le_refl, and_self]
  | settle a r =>
    simp only [step, settle]
    split
    · have eff := epoch_on_change cfg (checked s).gate s.now (change cfg (checked s).gate a r)
      simp only [checked, hc] at eff ⊢
      omega
    · simp [checked, hc]

/-- The live attempt list is independent of the lock flag. In particular a live
probe belongs to this outage, even if `check_alive` has just marked it dead. -/
def probes (s : State) : List Attempt := s.active.filter Attempt.trial

def InSync (s : State) : Prop :=
  (probes s).length = (if s.probing then 1 else 0) ∧
  ∀ a ∈ probes s, a.epoch = s.gate.epoch ∧ (if s.gate.dead then s.gate.deadline = .closed else s.gate.deadline ≠ .closed)

private theorem checked_sync {s : State} (h : InSync s) : InSync (checked s) := by
  refine ⟨h.1, ?_⟩
  intro a ha
  obtain ⟨he, hd⟩ := h.2 a ha
  refine ⟨he.trans (expire_epoch _ _).1.symm, ?_⟩
  unfold checked expire; split
  · split <;> simp_all
  · exact hd

private theorem acquire_sync {s : State} (h : InSync s) (id : Nat) (canProbe : Bool) :
    InSync (acquire s id canProbe) := by
  unfold acquire; simp only
  split
  · exact h
  split
  · simpa [InSync, probes] using h
  split
  · split <;> exact h
  generalize (if s.waiters.contains id then s.waiters else s.waiters ++ [id]) = queue
  split
  next grant =>
    have free : s.probing = false := by simp at grant; exact grant.1.1
    have empty : probes s = [] := by simpa [free] using h.1
    unfold probes at empty
    simp only [InSync, probes, List.filter_cons, empty]; simp_all
  · exact h

private theorem filter_probe (s : State) (a : Attempt) :
    (s.active.filter (· != a)).filter Attempt.trial = (probes s).filter (· != a) := by
  simp only [probes, List.filter_filter, Bool.and_comm]

private theorem settle_sync (cfg : Config) {s : State} (h : InSync s) (a : Attempt) (r : Result) :
    InSync (settle cfg s a r) := by
  unfold settle; split
  next mem =>
    cases hp : a.trial with
    | true =>
      have hm : a ∈ probes s := List.mem_filter.mpr ⟨mem, hp⟩
      have single : probes s = [a] := by
        have len := h.1
        cases he : probes s with
        | nil => simp [he] at hm
        | cons x xs =>
          rw [he, List.length_cons] at len
          have nil : xs = [] := List.length_eq_zero_iff.mp (by split at len <;> omega)
          simp [he, nil] at hm; simp [nil, hm]
      unfold InSync probes at *
      simp only [filter_probe]
      unfold probes
      simp [single]
    | false =>
      have same : (probes s).filter (· != a) = probes s := by
        apply List.filter_eq_self.mpr
        intro b hb; have := (List.mem_filter.mp hb).2
        have ne : b ≠ a := by intro e; subst b; simp [hp] at this
        simp [ne]
      unfold InSync probes
      simp only [filter_probe, same, Bool.false_eq_true, ↓reduceIte]
      refine ⟨h.1, ?_⟩
      intro b hb
      obtain ⟨he, hd⟩ := h.2 b hb
      have inert : change cfg s.gate a r = .inert := by
        split at hd <;> cases r <;> simp_all [change]
      rw [inert]; exact ⟨he, hd⟩
  · exact h

theorem sync_preserved (cfg : Config) {s : State} (h : InSync s) (e : Event) :
    InSync (step cfg s e) := by
  cases e with
  | advanceClock | cancelWaiter => exact h
  | checkAlive => exact checked_sync h
  | acquire => exact acquire_sync (checked_sync h) _ _
  | settle => exact settle_sync _ (checked_sync h) _ _

theorem single_probe_mutual_exclusion (cfg : Config) (events : List Event) :
    let s := events.foldl (step cfg) ({} : State)
    InSync s ∧ (probes s).length ≤ 1 ∧ (s.probing = true ↔ (probes s).length = 1) := by
  have run (xs : List Event) (s : State) (h : InSync s) : InSync (xs.foldl (step cfg) s) := by
    induction xs generalizing s with
    | nil => exact h
    | cons e xs ih => exact ih _ (sync_preserved cfg h e)
  have h := run events {} (by simp [InSync, probes])
  refine ⟨h, ?_⟩
  rw [h.1]; split <;> simp_all

/-- A stale settlement can observe expiry, but cannot cause *any* further gate
change, reschedule a probe, or release another lease's lock. -/
theorem stale_epoch_immunity (cfg : Config) (s : State) (a : Attempt) (r : Result)
    (h : InSync s) (old : a.epoch < s.gate.epoch) :
    let next := step cfg s (.settle a r)
    next.gate = expire s.gate s.now ∧ next.probing = s.probing ∧ probes next = probes s := by
  have ne := Nat.ne_of_lt old
  by_cases mem : a ∈ s.active
  · simp only [step, settle, checked, mem, ↓reduceIte]
    have pass : a.trial = false := by
      cases hp : a.trial with
      | false => rfl
      | true => exact False.elim (ne (h.2 a (List.mem_filter.mpr ⟨mem, hp⟩)).1)
    have hc := expire_epoch s.gate s.now
    have inert : change cfg (expire s.gate s.now) a r = .inert := by simp [change, hc.1, ne]
    refine ⟨by rw [inert]; rfl, by simp [pass], ?_⟩
    unfold probes
    rw [filter_probe]
    apply List.filter_eq_self.mpr
    intro b hb; have := (List.mem_filter.mp hb).2
    have neq : b ≠ a := by intro e; subst b; simp [pass] at this
    simp [neq]
  · simp [step, settle, checked, mem, probes]

theorem no_stranded_probe_on_cancel_or_settle (cfg : Config) (s : State) (a : Attempt)
    (r : Result) (h : InSync s) (ha : a ∈ probes s) :
    let next := step cfg s (.settle a r)
    next.probing = false ∧ probes next = [] ∧ next.waiters = s.waiters ∧
      next.passive = s.passive ∧ (r = .success → next.gate.deadline = .closed) := by
  have hs := (sync_preserved cfg h (.settle a r)).1
  obtain ⟨mem, trial⟩ := List.mem_filter.mp ha
  have released : (step cfg s (.settle a r)).probing = false := by simp [step, settle, checked, mem, trial]
  rw [released] at hs
  refine ⟨released, List.length_eq_zero_iff.mp hs, ?_, ?_, ?_⟩
  · simp [step, settle, checked, mem]
  · simp [step, settle, checked, mem]
  · intro ok
    obtain ⟨he, hd⟩ := (checked_sync h).2 a ha
    simp only [step, settle, ok, show a ∈ (checked s).active from mem, ↓reduceIte]
    split at hd <;> simp_all [change, applyChange]

/-- Once delay has elapsed and the outage is still live, a scheduled FIFO
head can actually use the released slot, rather than waiting on a dead lease. -/
theorem ready_head_acquires (cfg : Config) (s : State) (id : Nat) (tail : List Nat)
    (queue : s.waiters = id :: tail) (free : s.probing = false)
    (alive : (checked s).gate.dead = false) (outage : (checked s).gate.deadline ≠ .closed)
    (due : (checked s).gate.nextProbeAt ≤ s.now) :
    let next := step cfg s (.acquire id true)
    next.probing = true ∧ next.waiters = tail ∧
    ⟨id, s.gate.epoch, true, (checked s).gate.deadline⟩ ∈ probes next := by
  have he : (checked s).gate.epoch = s.gate.epoch := (expire_epoch _ _).1
  have hq : (checked s).waiters = id :: tail := queue
  have hf : (checked s).probing = false := free
  have ht : (checked s).now = s.now := rfl
  simp [step, acquire, hq, hf, ht, alive, outage, due, he, probes]

end Saturate.Breaker
