import Init

/-! ID-level semantics of `saturate/sink.py` and CONTRACT §§1,3,4. File keys,
validated IDs and diagnostics have distinct roles but opaque numeric identities.
One stable directory snapshot; no transient I/O errors or inconsistent listings. -/
namespace Saturate.Sink
noncomputable section
open scoped Classical

abbrev ID := Nat
abbrev IDs := ID → Prop
abbrev Diagnostic := ID × Nat

structure Snapshot where
  done : IDs
  errors : List Diagnostic := [] -- legacy inline errors; order matters in duplicate manifests

inductive Part where
  | intact (rows : Snapshot)
  | corrupt (projection : Option Snapshot) -- full decode failed; ID projection may still work

def Part.project : Part → Option Snapshot
  | .intact rows => some rows
  | .corrupt projection => projection

inductive Key where
  | part (name : Nat)
  | manifest (name : Nat)
  | legacy (name : Nat)
  | jsonl (name index : Nat)
  deriving DecidableEq

inductive Blob where
  | part (p : Part)
  | manifest (rows : Snapshot)
  | jsonl (errors : List Diagnostic)
  | corrupt

abbrev Disk := Key → Option Blob

def partAt (fs : Disk) (name : Nat) : Option Part :=
  match fs (.part name) with
  | some (.part p) => some p
  | none => none
  | _ => some (.corrupt none)

def readable : Option Blob → Option Snapshot
  | some (.manifest r) => some r
  | _ => none

/-- `_resolve_part_done_and_errors` (650-691): identical success sets AND identical
ordered diagnostic lists are required when both layouts are readable. -/
def accepted (fs : Disk) (name : Nat) : Option Snapshot :=
  match readable (fs (.manifest name)), readable (fs (.legacy name)) with
  | some a, some b => if a = b then some a else none
  | some a, none => some a
  | none, b => b

def resolve (fs : Disk) (name : Nat) : Option Snapshot :=
  match partAt fs name with
  | none => none -- _group_manifests_by_part ignores orphans
  | some p => match accepted fs name with
    | some a => some a
    | none => p.project

def successes (fs : Disk) : IDs := fun id => ∃ name a, resolve fs name = some a ∧ a.done id

def failures (fs : Disk) : IDs := fun id =>
  (∃ name a msg, resolve fs name = some a ∧ (id, msg) ∈ a.errors) ∨
  (∃ name index records msg, fs (.jsonl name index) = some (.jsonl records) ∧ (id, msg) ∈ records)

def errorOnly (fs : Disk) : IDs := fun id => failures fs id ∧ ¬successes fs id

def existingIds (fs : Disk) (retryErrors : Bool) : IDs := fun id =>
  successes fs id ∨ (retryErrors = false ∧ errorOnly fs id)

/-- ID projection of read_errors (1980-2046); the historical stream also has
multiplicities and diagnostic ordering not represented by an ID set. -/
def readErrors (fs : Disk) (unresolvedOnly : Bool := true) : IDs := fun id =>
  failures fs id ∧ (unresolvedOnly = true → ¬successes fs id)

/-- `_part_durability_reason` (1863-1892), consulted only on decode failure. -/
def Blocked (fs : Disk) (name : Nat) : Prop :=
  ∃ projection, partAt fs name = some (.corrupt projection) ∧
    (accepted fs name ≠ none ∨ projection ≠ none)

def fullIds (fs : Disk) : IDs := fun id => ∃ name a, partAt fs name = some (.intact a) ∧ a.done id

/-- read_output (1895-1944) decodes *all* parts before yielding its first row. -/
def readOutput (fs : Disk) : Except Unit IDs :=
  if ∃ name, Blocked fs name then .error () else .ok (fullIds fs)

/-- A readable, unopposed sidecar is trusted without comparing to the part.
Only that case needs an integrity premise; conflicting duplicates are harmless. -/
def Faithful (fs : Disk) : Prop :=
  ∀ name a b, partAt fs name = some (.intact a) → accepted fs name = some b → a.done = b.done

theorem conflicting_manifests (fs : Disk) (name : Nat) (a b : Snapshot)
    (ha : readable (fs (.manifest name)) = some a) (hb : readable (fs (.legacy name)) = some b)
    (hne : a ≠ b) : accepted fs name = none ∧ resolve fs name = (partAt fs name).bind Part.project := by
  have hc : accepted fs name = none := by simp [accepted, ha, hb, hne]
  refine ⟨hc, ?_⟩
  cases hp : partAt fs name <;> simp [resolve, hp, hc]

/-- Also covers a successful local commit whose best-effort manifest failed. -/
theorem scan_fallback (fs : Disk) (name : Nat) (a : Snapshot)
    (hp : partAt fs name = some (.intact a)) (hm : accepted fs name = none) :
    resolve fs name = some a ∧ ∀ id, a.done id → existingIds fs true id ∧ fullIds fs id := by
  have he : resolve fs name = some a := by simp [resolve, hp, hm, Part.project]
  exact ⟨he, fun _ hd => ⟨Or.inl ⟨name, a, he, hd⟩, name, a, hp, hd⟩⟩

private theorem intact_done {fs : Disk} (h : Faithful fs) (name : Nat) (a : Snapshot)
    (hp : partAt fs name = some (.intact a)) :
    ∃ b, resolve fs name = some b ∧ a.done = b.done := by
  cases hm : accepted fs name with
  | none => exact ⟨a, by simp [resolve, hp, hm, Part.project], rfl⟩
  | some b => exact ⟨b, by simp [resolve, hp, hm], h name a b hp hm⟩

private theorem full_eq_resume (fs : Disk) (h : Faithful fs) (clear : ¬∃ name, Blocked fs name) :
    fullIds fs = existingIds fs true := by
  funext id; apply propext
  simp only [existingIds, Bool.true_eq_false, false_and, or_false]
  constructor
  · rintro ⟨name, a, hp, hd⟩
    obtain ⟨b, hm, he⟩ := intact_done h name a hp
    exact ⟨name, b, hm, he ▸ hd⟩
  · rintro ⟨name, b, hm, hd⟩
    cases hp : partAt fs name with
    | none => simp [resolve, hp] at hm
    | some p =>
      cases p with
      | intact a =>
        obtain ⟨c, hc, he⟩ := intact_done h name a hp
        rw [hm] at hc; cases hc
        exact ⟨name, a, hp, he.symm ▸ hd⟩
      | corrupt proj =>
        exfalso; apply clear; refine ⟨name, proj, hp, ?_⟩
        by_cases ha : accepted fs name = none
        · right; intro he; simp [resolve, hp, ha, Part.project, he] at hm
        · exact Or.inl ha

theorem no_split_brain_resume_reader (fs : Disk) :
    (Faithful fs →
      (∀ name a id, partAt fs name = some (.intact a) → a.done id →
        existingIds fs true id ∧ fullIds fs id) ∧
      (readOutput fs = .ok (existingIds fs true) ∨ readOutput fs = .error ())) ∧
    (∀ name, partAt fs name = none → resolve fs name = none) ∧
    (∀ name, partAt fs name = some (.corrupt none) → accepted fs name = none →
      resolve fs name = none ∧ ¬Blocked fs name ∧ ∀ a, partAt fs name ≠ some (.intact a)) ∧
    (∀ name, Blocked fs name → readOutput fs = .error ()) ∧
    (∀ id, existingIds fs false id ↔ existingIds fs true id ∨ errorOnly fs id) ∧
    (∀ id, ¬(errorOnly fs id ∧ existingIds fs true id)) ∧
    (∀ id, readErrors fs true id ↔ existingIds fs false id ∧ ¬existingIds fs true id) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; constructor
    · intro name a id hp hd
      obtain ⟨b, hm, he⟩ := intact_done h name a hp
      exact ⟨Or.inl ⟨name, b, hm, he ▸ hd⟩, name, a, hp, hd⟩
    · unfold readOutput; split
      · exact Or.inr rfl
      next clear => exact Or.inl (congrArg Except.ok (full_eq_resume fs h clear))
  · intro name hp; simp [resolve, hp]
  · intro name hp hm; simp [resolve, hp, hm, Blocked, Part.project]
  · intro name hp; exact ite_eq_left (show ∃ n, Blocked fs n from ⟨name, hp⟩)
  · simp [existingIds]
  · simp [existingIds, errorOnly]
  · intro id; simp [readErrors, existingIds, errorOnly]; grind

/-- Checked counterexample: a well-formed but tampered manifest substitutes ID 2
for ID 1. Neither Python reader verifies this sidecar against the part. -/
def tampered : Disk
  | .part 0 => some (.part (.intact { done := (· = 1) }))
  | .manifest 0 => some (.manifest { done := (· = 2) })
  | _ => none

theorem tampered_manifest_counterexample :
    readOutput tampered = .ok (fullIds tampered) ∧ fullIds tampered 1 ∧ ¬existingIds tampered true 1 := by
  have clear : ¬∃ name, Blocked tampered name := by
    rintro ⟨name, pr, hp, _⟩; cases name <;> simp [partAt, tampered] at hp
  refine ⟨ite_eq_right clear, ⟨0, _, rfl, rfl⟩, ?_⟩
  simp only [existingIds, Bool.true_eq_false, false_and, or_false]
  rintro ⟨name, a, hm, hd⟩
  cases name <;> simp [resolve, partAt, accepted, readable, tampered] at hm
  subst a; contradiction

/-! ### _PendingFlush (sink.py:790-815, 1325-1479) -/

inductive Row where
  | success (id : ID)
  | failure (id : ID) (msg : Nat)

def good : Row → Option ID
  | .success id => some id
  | _ => none

def bad : Row → Option Diagnostic
  | .failure id msg => some (id, msg)
  | _ => none

/-- Frozen input after salvage/demotion. `name` is the stable (ms,seq,uuid)
identity shared by the part, its manifest, and every numbered JSONL chunk. -/
structure PendingFlush where
  name : Nat
  rows : List Row
  chunks : List (List Diagnostic)
  encoded : chunks.flatten = rows.filterMap bad

def PendingFlush.rowCount (p : PendingFlush) := p.rows.length

def PendingFlush.snapshot (p : PendingFlush) : Snapshot :=
  { done := fun id => id ∈ p.rows.filterMap good }

/-- _prepare_flush: no part or manifest in an all-error flush. -/
def payload (p : PendingFlush) : Key → Option Blob
  | .part n => if n = p.name ∧ p.rows.filterMap good ≠ [] then some (.part (.intact p.snapshot)) else none
  | .manifest n => if n = p.name ∧ p.rows.filterMap good ≠ [] then some (.manifest p.snapshot) else none
  | .legacy _ => none
  | .jsonl n i => if n = p.name then p.chunks[i]?.map Blob.jsonl else none

/-- Per-key acknowledgment flags are scoped to this pending flush, not inferred
from existence. A failed remote call may have landed unacknowledged data. -/
structure Slot where
  file : Option Blob
  written : Bool := false

abbrev Publication := Key → Slot
abbrev Mask := Key → Bool

def disk (w : Publication) : Disk := fun k => (w k).file

def startWrite (fs : Disk) : Publication := fun k => ⟨fs k, false⟩

def remaining (p : PendingFlush) (w : Publication) (k : Key) : Bool :=
  (payload p k).isSome && !(w k).written

/-- Arbitrary subset of components successfully acknowledged by this call.
The local writer attempts part, then errors, then best-effort manifest; taking
all subsets also covers partial batches and retries in a different order. -/
def writePending (p : PendingFlush) (w : Publication) (mask : Mask) : Publication := fun k =>
  if remaining p w k && mask k then ⟨payload p k, true⟩ else w k

def allKeys : Mask := fun _ => true

theorem skip_unrelated_keys (p : PendingFlush) (w : Publication) (mask : Mask) (k : Key)
    (noneHere : payload p k = none) : writePending p w mask k = w k := by
  simp [writePending, remaining, noneHere]

theorem retry_skips_written (p : PendingFlush) (w : Publication) (mask : Mask) (k : Key)
    (ack : (w k).written = true) :
    remaining p w k = false ∧ writePending p w mask k = w k := by
  simp [writePending, remaining, ack]

theorem retry_idempotent (p : PendingFlush) (w : Publication) (mask : Mask) :
    writePending p (writePending p w mask) mask = writePending p w mask := by
  funext k
  cases h : remaining p w k && mask k <;> simp [writePending, remaining] at h ⊢ <;> grind

private theorem finish_after_partial (p : PendingFlush) (w : Publication) (mask : Mask) :
    writePending p (writePending p w mask) allKeys = writePending p w allKeys := by
  funext k
  cases hp : (payload p k).isSome <;> cases hw : (w k).written <;> cases hm : mask k <;>
    simp [writePending, remaining, hp, hw, hm, allKeys]

private theorem finish_after_retries (p : PendingFlush) (w : Publication) (masks : List Mask) :
    writePending p (masks.foldl (writePending p) w) allKeys = writePending p w allKeys := by
  induction masks generalizing w with
  | nil => rfl
  | cons m ms ih => rw [List.foldl_cons, ih, finish_after_partial]

structure Buffer where
  rows : List Row
  weights : List Nat

def commitPending (p : PendingFlush) (buf : Buffer) : Buffer :=
  ⟨buf.rows.drop p.rowCount, buf.weights.drop p.rowCount⟩

private theorem clear_after_write (p : PendingFlush) (fs : Disk)
    (clear : ¬∃ name, Blocked fs name) :
    ¬∃ name, Blocked (disk (writePending p (startWrite fs) allKeys)) name := by
  rintro ⟨name, pr, hp, hd⟩
  by_cases has : name = p.name ∧ p.rows.filterMap good ≠ []
  · simp [partAt, disk, writePending, startWrite, remaining, allKeys, payload, has] at hp
  · apply clear
    refine ⟨name, pr, ?_, ?_⟩
    · simpa only [partAt, disk, writePending, startWrite, remaining, allKeys, payload, has,
        ↓reduceIte, Option.isSome_none, Bool.false_and, Bool.false_eq_true] using hp
    · simpa only [accepted, disk, writePending, startWrite, remaining, allKeys, payload, has,
        ↓reduceIte, Option.isSome_none, Bool.false_and, Bool.false_eq_true] using hd

private theorem success_durable (p : PendingFlush) (fs : Disk) (id : ID)
    (mem : .success id ∈ p.rows) :
    fullIds (disk (writePending p (startWrite fs) allKeys)) id := by
  have hm : id ∈ p.rows.filterMap good := List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  have ne : p.rows.filterMap good ≠ [] := by intro he; simp [he] at hm
  refine ⟨p.name, p.snapshot, ?_, hm⟩
  simp [partAt, disk, writePending, startWrite, remaining, allKeys, payload, ne]

private theorem error_durable (p : PendingFlush) (fs : Disk) (id : ID) (msg : Nat)
    (mem : .failure id msg ∈ p.rows) :
    readErrors (disk (writePending p (startWrite fs) allKeys)) false id := by
  have hm : (id, msg) ∈ p.chunks.flatten := by
    rw [p.encoded]; exact List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  obtain ⟨chunk, hc, hm⟩ := List.mem_flatten.mp hm
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hc
  refine ⟨Or.inr ⟨p.name, i, chunk, msg, ?_, hm⟩, by simp⟩
  simp [disk, writePending, startWrite, remaining, allKeys, payload, hi]

/-- Any finite sequence of partially successful calls followed by a successful
call is exactly one publication (including flags). Other undecodable durable
parts would make the *entire* reader raise. Historical errors survive healing. -/
theorem pending_flush_idempotent_convergence (p : PendingFlush) (fs : Disk) (masks : List Mask)
    (clear : ¬∃ name, Blocked fs name) (weights : List Nat) (later : Buffer)
    (aligned : weights.length = p.rowCount) :
    let partials := masks.foldl (writePending p) (startWrite fs)
    let final := writePending p partials allKeys
    let buf : Buffer := ⟨p.rows ++ later.rows, weights ++ later.weights⟩
    final = writePending p (startWrite fs) allKeys ∧
    (∀ k, (partials k).written = true → remaining p partials k = false ∧ final k = partials k) ∧
    (∀ k file, payload p k = some file → final k = ⟨some file, true⟩) ∧
    (∃ ids, readOutput (disk final) = .ok ids ∧ ∀ id, .success id ∈ p.rows → ids id) ∧
    (∀ id msg, .failure id msg ∈ p.rows → readErrors (disk final) false id ∧
      (¬successes (disk final) id → readErrors (disk final) true id)) ∧
    commitPending p buf = later := by
  simp only
  refine ⟨finish_after_retries _ _ _, fun k => retry_skips_written _ _ _ k, ?_⟩
  rw [finish_after_retries]
  refine ⟨?_, ⟨_, ite_eq_right (clear_after_write p fs clear), success_durable p fs⟩, ?_, ?_⟩
  · intro k file hf; simp [writePending, remaining, startWrite, allKeys, hf]
  · intro id msg hm
    have hist := error_durable p fs id msg hm
    exact ⟨hist, fun unresolved => ⟨hist.1, fun _ => unresolved⟩⟩
  · unfold commitPending
    simp only [PendingFlush.rowCount, List.drop_left]
    rw [show p.rows.length = weights.length from aligned.symm, List.drop_left]

end
end Saturate.Sink
