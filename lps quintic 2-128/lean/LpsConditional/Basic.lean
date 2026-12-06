import Mathlib.Tactic
import Mathlib.Data.Nat.Factorization.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

set_option linter.style.header false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

/-!
# Conditional Proof of the Lander–Parkin–Selfridge Conjecture for k = 5

Formalizes the effective upper bound on nontrivial primitive solutions to
`a^5 + b^5 = c^5 + d^5` conditional on an explicit truncated 4-term Vojta conjecture
outside an exceptional locus `Z`, and combines it with an exhaustive computational
search bound (`2^128`).
-/

open Real

namespace LPS5

/-- The radical (squarefree kernel) of a natural number: product of its distinct prime factors. -/
def rad (n : ℕ) : ℕ :=
  ∏ p ∈ n.primeFactors, p

/-- A nontrivial positive integer solution to a^5 + b^5 = c^5 + d^5. -/
def IsNontrivialSol (a b c d : ℕ) : Prop :=
  0 < a ∧ 0 < b ∧ 0 < c ∧ 0 < d ∧
  a ^ 5 + b ^ 5 = c ^ 5 + d ^ 5 ∧
  ¬((a = c ∧ b = d) ∨ (a = d ∧ b = c))

/-- Primitivity: no common factor > 1 divides all four integers. -/
def IsPrimitive (a b c d : ℕ) : Prop :=
  Nat.gcd (Nat.gcd a b) (Nat.gcd c d) = 1

/-- No proper nonempty subset of {x₁, x₂, x₃, x₄} sums to 0. -/
def NoVanishingSubsum4 (x₁ x₂ x₃ x₄ : ℤ) : Prop :=
  x₁ ≠ 0 ∧ x₂ ≠ 0 ∧ x₃ ≠ 0 ∧ x₄ ≠ 0 ∧
  x₁ + x₂ ≠ 0 ∧ x₁ + x₃ ≠ 0 ∧ x₁ + x₄ ≠ 0 ∧
  x₂ + x₃ ≠ 0 ∧ x₂ + x₄ ≠ 0 ∧ x₃ + x₄ ≠ 0

/-- Explicit truncated 4-term Vojta conjecture outside an exceptional locus `Z`
    (absorbing proper Zariski-closed subsets such as the Browkin–Brzeziński curve). -/
def ExplicitVojta4 (Z : ℤ → ℤ → ℤ → ℤ → Prop) (ε K : ℝ) : Prop :=
  ∀ x₁ x₂ x₃ x₄ : ℤ,
    x₁ + x₂ + x₃ + x₄ = 0 →
    Int.gcd (Int.gcd x₁ x₂) (Int.gcd x₃ x₄) = 1 →
    NoVanishingSubsum4 x₁ x₂ x₃ x₄ →
    ¬ Z x₁ x₂ x₃ x₄ →
    max (max |(x₁ : ℝ)| |(x₂ : ℝ)|) (max |(x₃ : ℝ)| |(x₄ : ℝ)|) ≤
      K * (rad (x₁ * x₂ * x₃ * x₄).natAbs : ℝ) ^ (1 + ε)

/-- Computational hypothesis: exhaustive search verified no primitive solution with sum ≤ B. -/
def ExhaustiveSearchCleared (B : ℝ) : Prop :=
  ∀ a b c d : ℕ, IsNontrivialSol a b c d → IsPrimitive a b c d → B < ((a ^ 5 + b ^ 5 : ℕ) : ℝ)

/-- The 2^128 GPU search frontier as a real number. -/
noncomputable def frontier_2_128 : ℝ := (2 : ℝ) ^ (128 : ℝ)

lemma rad_le_self {n : ℕ} (hn : 0 < n) : rad n ≤ n := by
  unfold rad
  exact Nat.le_of_dvd hn (Nat.prod_primeFactors_dvd n)

lemma rad_pow {n k : ℕ} (hk : k ≠ 0) : rad (n ^ k) = rad n := by
  unfold rad
  rw [Nat.primeFactors_pow n hk]

lemma pow_five_inj {x y : ℕ} (h : x ^ 5 = y ^ 5) : x = y := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact ne_of_lt (Nat.pow_lt_pow_left hlt (by norm_num)) h
  · exact ne_of_gt (Nat.pow_lt_pow_left hgt (by norm_num)) h

lemma exists_primitive_of_nontrivial {a b c d : ℕ} (h : IsNontrivialSol a b c d) :
    ∃ a' b' c' d' : ℕ, IsNontrivialSol a' b' c' d' ∧ IsPrimitive a' b' c' d' := by
  rcases h with ⟨ha, hb, hc, hd, heq, hnt⟩
  set g := Nat.gcd (Nat.gcd a b) (Nat.gcd c d)
  have hg_pos : 0 < g := by
    apply Nat.gcd_pos_of_pos_left
    exact Nat.gcd_pos_of_pos_left _ ha
  have hga : g ∣ a := dvd_trans (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_left _ _)
  have hgb : g ∣ b := dvd_trans (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_right _ _)
  have hgc : g ∣ c := dvd_trans (Nat.gcd_dvd_right _ _) (Nat.gcd_dvd_left _ _)
  have hgd : g ∣ d := dvd_trans (Nat.gcd_dvd_right _ _) (Nat.gcd_dvd_right _ _)
  refine ⟨a / g, b / g, c / g, d / g, ?_, ?_⟩
  · refine ⟨Nat.div_pos (Nat.le_of_dvd ha hga) hg_pos,
            Nat.div_pos (Nat.le_of_dvd hb hgb) hg_pos,
            Nat.div_pos (Nat.le_of_dvd hc hgc) hg_pos,
            Nat.div_pos (Nat.le_of_dvd hd hgd) hg_pos, ?_, ?_⟩
    · have hmul : g ^ 5 * ((a / g) ^ 5 + (b / g) ^ 5) = g ^ 5 * ((c / g) ^ 5 + (d / g) ^ 5) := by
        simp only [mul_add, ← mul_pow, Nat.mul_div_cancel' hga, Nat.mul_div_cancel' hgb,
                   Nat.mul_div_cancel' hgc, Nat.mul_div_cancel' hgd]
        exact heq
      exact Nat.eq_of_mul_eq_mul_left (pow_pos hg_pos 5) hmul
    · intro htriv
      apply hnt
      rcases htriv with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · left
        exact ⟨by rw [← Nat.mul_div_cancel' hga, ← Nat.mul_div_cancel' hgc, h1],
               by rw [← Nat.mul_div_cancel' hgb, ← Nat.mul_div_cancel' hgd, h2]⟩
      · right
        exact ⟨by rw [← Nat.mul_div_cancel' hga, ← Nat.mul_div_cancel' hgd, h1],
               by rw [← Nat.mul_div_cancel' hgb, ← Nat.mul_div_cancel' hgc, h2]⟩
  · unfold IsPrimitive
    have hdiv : g * Nat.gcd (Nat.gcd (a / g) (b / g)) (Nat.gcd (c / g) (d / g)) = g := by
      rw [← Nat.gcd_mul_left, ← Nat.gcd_mul_left, ← Nat.gcd_mul_left,
          Nat.mul_div_cancel' hga, Nat.mul_div_cancel' hgb,
          Nat.mul_div_cancel' hgc, Nat.mul_div_cancel' hgd]
    exact Nat.eq_of_mul_eq_mul_left hg_pos (by simpa using hdiv)

lemma am_gm_four_bases {a b c d : ℕ} (heq : a ^ 5 + b ^ 5 = c ^ 5 + d ^ 5) :
    ((a * b * c * d : ℕ) : ℝ) ^ 5 ≤ (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 4 := by
  have hS1 : (a : ℝ) ^ 5 + (b : ℝ) ^ 5 = ((a ^ 5 + b ^ 5 : ℕ) : ℝ) := by push_cast; rfl
  have hS2 : (c : ℝ) ^ 5 + (d : ℝ) ^ 5 = ((a ^ 5 + b ^ 5 : ℕ) : ℝ) := by
    have : ((c ^ 5 + d ^ 5 : ℕ) : ℝ) = ((a ^ 5 + b ^ 5 : ℕ) : ℝ) := by exact_mod_cast heq.symm
    push_cast at this ⊢
    exact this
  have h1 : (a : ℝ) ^ 5 * (b : ℝ) ^ 5 ≤ (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 := by
    rw [← hS1]
    nlinarith [sq_nonneg ((a : ℝ) ^ 5 - (b : ℝ) ^ 5)]
  have h2 : (c : ℝ) ^ 5 * (d : ℝ) ^ 5 ≤ (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 := by
    rw [← hS2]
    nlinarith [sq_nonneg ((c : ℝ) ^ 5 - (d : ℝ) ^ 5)]
  have hprod : ((a : ℝ) ^ 5 * (b : ℝ) ^ 5) * ((c : ℝ) ^ 5 * (d : ℝ) ^ 5) ≤
               (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 * (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 :=
    mul_le_mul h1 h2 (by positivity) (by positivity)
  have hL : ((a * b * c * d : ℕ) : ℝ) ^ 5 =
      ((a : ℝ) ^ 5 * (b : ℝ) ^ 5) * ((c : ℝ) ^ 5 * (d : ℝ) ^ 5) := by
    push_cast; ring
  have hR : (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 4 =
      (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 * (((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2) ^ 2 := by
    ring
  rw [hL, hR]
  exact hprod

theorem lps5_effective_upper_bound {Z : ℤ → ℤ → ℤ → ℤ → Prop} {ε K : ℝ}
    (hε0 : 0 < ε) (hε4 : ε < 1 / 4) (hK : 0 < K)
    (hVojta : ExplicitVojta4 Z ε K)
    {a b c d : ℕ} (hsol : IsNontrivialSol a b c d) (hprim : IsPrimitive a b c d)
    (hOffZ : ¬ Z ((a : ℤ) ^ 5) ((b : ℤ) ^ 5) (-(c : ℤ) ^ 5) (-(d : ℤ) ^ 5)) :
    ((a ^ 5 + b ^ 5 : ℕ) : ℝ) ≤ 2 * K ^ (5 / (1 - 4 * ε)) := by
  rcases hsol with ⟨ha, hb, hc, hd, heq, hnt⟩
  generalize hT_def : ((a ^ 5 + b ^ 5 : ℕ) : ℝ) / 2 = T
  have hS_eq : ((a ^ 5 + b ^ 5 : ℕ) : ℝ) = 2 * T := by linarith
  have hT_pos : 0 < T := by
    rw [← hT_def]
    positivity

  set x₁ : ℤ := (a : ℤ) ^ 5
  set x₂ : ℤ := (b : ℤ) ^ 5
  set x₃ : ℤ := -(c : ℤ) ^ 5
  set x₄ : ℤ := -(d : ℤ) ^ 5

  have hsum : x₁ + x₂ + x₃ + x₄ = 0 := by
    dsimp only [x₁, x₂, x₃, x₄]
    have : (a : ℤ) ^ 5 + (b : ℤ) ^ 5 = (c : ℤ) ^ 5 + (d : ℤ) ^ 5 := by exact_mod_cast heq
    linarith

  have hgcd : Int.gcd (Int.gcd x₁ x₂) (Int.gcd x₃ x₄) = 1 := by
    dsimp only [x₁, x₂, x₃, x₄]
    have h1 : Int.gcd ((a : ℤ) ^ 5) ((b : ℤ) ^ 5) = Nat.gcd (a ^ 5) (b ^ 5) := by
      rw [← Int.natCast_pow, ← Int.natCast_pow, Int.gcd_natCast_natCast]
    have h2 : Int.gcd (-(c : ℤ) ^ 5) (-(d : ℤ) ^ 5) = Nat.gcd (c ^ 5) (d ^ 5) := by
      rw [Int.gcd, Int.natAbs_neg, Int.natAbs_neg, ← Int.natCast_pow, ← Int.natCast_pow,
          Int.natAbs_natCast, Int.natAbs_natCast]
    rw [h1, h2, Int.gcd_natCast_natCast]
    by_contra hne
    obtain ⟨p, hp, hpdvd⟩ := Nat.exists_prime_and_dvd hne
    have hpa : p ∣ a := hp.dvd_of_dvd_pow
      (dvd_trans hpdvd (dvd_trans (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_left _ _)))
    have hpb : p ∣ b := hp.dvd_of_dvd_pow
      (dvd_trans hpdvd (dvd_trans (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_right _ _)))
    have hpc : p ∣ c := hp.dvd_of_dvd_pow
      (dvd_trans hpdvd (dvd_trans (Nat.gcd_dvd_right _ _) (Nat.gcd_dvd_left _ _)))
    have hpd : p ∣ d := hp.dvd_of_dvd_pow
      (dvd_trans hpdvd (dvd_trans (Nat.gcd_dvd_right _ _) (Nat.gcd_dvd_right _ _)))
    have hp1 : p ∣ 1 := by
      rw [← hprim]
      exact Nat.dvd_gcd (Nat.dvd_gcd hpa hpb) (Nat.dvd_gcd hpc hpd)
    exact hp.not_dvd_one hp1

  have hnovan : NoVanishingSubsum4 x₁ x₂ x₃ x₄ := by
    dsimp only [x₁, x₂, x₃, x₄]
    refine ⟨by positivity, by positivity, by linarith [pow_pos (Nat.cast_pos.mpr hc : (0 : ℤ) < c) 5],
            by linarith [pow_pos (Nat.cast_pos.mpr hd : (0 : ℤ) < d) 5],
            by positivity, ?_, ?_, ?_, ?_, ?_⟩
    · intro h; apply hnt; left
      have h1 : a = c := pow_five_inj (by exact_mod_cast (show (a : ℤ) ^ 5 = (c : ℤ) ^ 5 by linarith))
      have h2 : b = d := pow_five_inj (by rw [h1] at heq; omega)
      exact ⟨h1, h2⟩
    · intro h; apply hnt; right
      have h1 : a = d := pow_five_inj (by exact_mod_cast (show (a : ℤ) ^ 5 = (d : ℤ) ^ 5 by linarith))
      have h2 : b = c := pow_five_inj (by rw [h1] at heq; omega)
      exact ⟨h1, h2⟩
    · intro h; apply hnt; right
      have h1 : b = c := pow_five_inj (by exact_mod_cast (show (b : ℤ) ^ 5 = (c : ℤ) ^ 5 by linarith))
      have h2 : a = d := pow_five_inj (by rw [h1] at heq; omega)
      exact ⟨h2, h1⟩
    · intro h; apply hnt; left
      have h1 : b = d := pow_five_inj (by exact_mod_cast (show (b : ℤ) ^ 5 = (d : ℤ) ^ 5 by linarith))
      have h2 : a = c := pow_five_inj (by rw [h1] at heq; omega)
      exact ⟨h2, h1⟩
    · linarith [pow_pos (Nat.cast_pos.mpr hc : (0 : ℤ) < c) 5,
                pow_pos (Nat.cast_pos.mpr hd : (0 : ℤ) < d) 5]

  have hV := hVojta x₁ x₂ x₃ x₄ hsum hgcd hnovan hOffZ

  have hLHS : T ≤ max (max |(x₁ : ℝ)| |(x₂ : ℝ)|) (max |(x₃ : ℝ)| |(x₄ : ℝ)|) := by
    have h1 : (x₁ : ℝ) = (a : ℝ) ^ 5 := by simp [x₁]
    have h2 : (x₂ : ℝ) = (b : ℝ) ^ 5 := by simp [x₂]
    have hmax : T ≤ max ((a : ℝ) ^ 5) ((b : ℝ) ^ 5) := by
      have : (a : ℝ) ^ 5 + (b : ℝ) ^ 5 = 2 * T := by push_cast at hS_eq; exact hS_eq
      rcases le_total ((a : ℝ) ^ 5) ((b : ℝ) ^ 5) with h | h
      · rw [max_eq_right h]; linarith
      · rw [max_eq_left h]; linarith
    refine le_trans hmax (le_trans ?_ (le_max_left _ _))
    rw [h1, h2, abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]

  have hrad_nat : rad (x₁ * x₂ * x₃ * x₄).natAbs ≤ a * b * c * d := by
    have habs : (x₁ * x₂ * x₃ * x₄).natAbs = (a * b * c * d) ^ 5 := by
      have : x₁ * x₂ * x₃ * x₄ = (((a * b * c * d) ^ 5 : ℕ) : ℤ) := by
        dsimp only [x₁, x₂, x₃, x₄]; push_cast; ring
      rw [this, Int.natAbs_natCast]
    rw [habs, rad_pow (by norm_num)]
    exact rad_le_self (by positivity)

  have habcd_le : ((a * b * c * d : ℕ) : ℝ) ≤ T ^ (4 / 5 : ℝ) := by
    have h5 : ((a * b * c * d : ℕ) : ℝ) ^ (5 : ℝ) ≤ T ^ (4 : ℝ) := by
      have h := am_gm_four_bases heq
      rw [hT_def] at h
      exact_mod_cast h
    have hpow : (((a * b * c * d : ℕ) : ℝ) ^ (5 : ℝ)) ^ (1 / 5 : ℝ) ≤
                (T ^ (4 : ℝ)) ^ (1 / 5 : ℝ) :=
      Real.rpow_le_rpow (by positivity) h5 (by norm_num)
    rw [← Real.rpow_mul (by positivity), ← Real.rpow_mul (le_of_lt hT_pos)] at hpow
    have h1 : (5 : ℝ) * (1 / 5) = 1 := by norm_num
    have h2 : (4 : ℝ) * (1 / 5) = 4 / 5 := by norm_num
    rw [h1, h2, Real.rpow_one] at hpow
    exact hpow

  have hrad_le : (rad (x₁ * x₂ * x₃ * x₄).natAbs : ℝ) ≤ T ^ (4 / 5 : ℝ) :=
    le_trans (by exact_mod_cast hrad_nat) habcd_le

  have hcomb : T ≤ K * T ^ (4 * (1 + ε) / 5) := by
    have hrpow : (rad (x₁ * x₂ * x₃ * x₄).natAbs : ℝ) ^ (1 + ε) ≤
                 (T ^ (4 / 5 : ℝ)) ^ (1 + ε) :=
      Real.rpow_le_rpow (by positivity) hrad_le (by linarith)
    rw [← Real.rpow_mul (le_of_lt hT_pos)] at hrpow
    have hmul : K * (rad (x₁ * x₂ * x₃ * x₄).natAbs : ℝ) ^ (1 + ε) ≤
                K * T ^ (4 * (1 + ε) / 5) := by
      have : (4 / 5 : ℝ) * (1 + ε) = 4 * (1 + ε) / 5 := by ring
      rw [this] at hrpow
      exact mul_le_mul_of_nonneg_left hrpow (le_of_lt hK)
    exact le_trans hLHS (le_trans hV hmul)

  have hT_exp : T ^ ((1 - 4 * ε) / 5) ≤ K := by
    have hdiv : T / T ^ (4 * (1 + ε) / 5) ≤ K :=
      (div_le_iff₀ (Real.rpow_pos_of_pos hT_pos _)).mpr hcomb
    have hsub : T / T ^ (4 * (1 + ε) / 5) = T ^ ((1 - 4 * ε) / 5) := by
      have h1 : (1 : ℝ) - 4 * (1 + ε) / 5 = (1 - 4 * ε) / 5 := by ring
      rw [← h1, Real.rpow_sub hT_pos, Real.rpow_one]
    rwa [hsub] at hdiv

  have h1m4 : 0 < 1 - 4 * ε := by linarith
  have hexp_pos : 0 < 5 / (1 - 4 * ε) := div_pos (by norm_num) h1m4
  have hT_bound : T ≤ K ^ (5 / (1 - 4 * ε)) := by
    have hpow := Real.rpow_le_rpow (Real.rpow_nonneg (le_of_lt hT_pos) _) hT_exp (le_of_lt hexp_pos)
    rw [← Real.rpow_mul (le_of_lt hT_pos)] at hpow
    have hcancel : (1 - 4 * ε) / 5 * (5 / (1 - 4 * ε)) = 1 := by
      have hne : 1 - 4 * ε ≠ 0 := ne_of_gt h1m4
      field_simp
    rw [hcancel, Real.rpow_one] at hpow
    exact hpow

  rw [hS_eq]
  linarith [hT_bound]

theorem lps5_conditional_proof {Z : ℤ → ℤ → ℤ → ℤ → Prop} {ε K : ℝ}
    (hε0 : 0 < ε) (hε4 : ε < 1 / 4) (hK : 0 < K)
    (hVojta : ExplicitVojta4 Z ε K)
    (hOffZ : ∀ a b c d : ℕ, IsNontrivialSol a b c d → IsPrimitive a b c d →
      ¬ Z ((a : ℤ) ^ 5) ((b : ℤ) ^ 5) (-(c : ℤ) ^ 5) (-(d : ℤ) ^ 5))
    (hSearch : ExhaustiveSearchCleared (2 * K ^ (5 / (1 - 4 * ε)))) :
    ∀ a b c d : ℕ, ¬ IsNontrivialSol a b c d := by
  intro a b c d hsol
  rcases exists_primitive_of_nontrivial hsol with ⟨a', b', c', d', hsol', hprim'⟩
  have hle := lps5_effective_upper_bound hε0 hε4 hK hVojta hsol' hprim'
    (hOffZ a' b' c' d' hsol' hprim')
  have hlt := hSearch a' b' c' d' hsol' hprim'
  linarith

theorem lps5_conditional_from_2_128 {Z : ℤ → ℤ → ℤ → ℤ → Prop} {ε K : ℝ}
    (hε0 : 0 < ε) (hε4 : ε < 1 / 4) (hK : 0 < K)
    (hVojta : ExplicitVojta4 Z ε K)
    (hOffZ : ∀ a b c d : ℕ, IsNontrivialSol a b c d → IsPrimitive a b c d →
      ¬ Z ((a : ℤ) ^ 5) ((b : ℤ) ^ 5) (-(c : ℤ) ^ 5) (-(d : ℤ) ^ 5))
    (hBound : 2 * K ^ (5 / (1 - 4 * ε)) ≤ frontier_2_128)
    (hSearch : ExhaustiveSearchCleared frontier_2_128) :
    ∀ a b c d : ℕ, ¬ IsNontrivialSol a b c d := by
  intro a b c d hsol
  rcases exists_primitive_of_nontrivial hsol with ⟨a', b', c', d', hsol', hprim'⟩
  have hle := lps5_effective_upper_bound hε0 hε4 hK hVojta hsol' hprim'
    (hOffZ a' b' c' d' hsol' hprim')
  have hlt := hSearch a' b' c' d' hsol' hprim'
  exact not_lt_of_ge (le_trans hle hBound) hlt

#print axioms lps5_conditional_from_2_128

end LPS5
