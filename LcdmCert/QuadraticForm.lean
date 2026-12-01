/-
  LcdmCert/QuadraticForm.lean

  Zero-dependency Lean 4.35.0 formalization of Section 3 (3D Cosmic Rest-Frame Quadratic Form):
  1. `SymMat3` & `Vec3`: Exact 3D symmetric precision matrix and velocity vector algebra.
  2. `normal_eq_global_min_identity`: Whenever `S` is symmetric and `S v_* = b`, for every
     `v in R^3`, `(v^T S v - 2 b^T v) - (v_*^T S v_* - 2 b^T v_*) = (v - v_*)^T S (v - v_*)`.
  3. `cauchy_schwarz_12`: Division-free 12-dimensional Cauchy-Schwarz inequality over any
     linearly ordered commutative ring `R`, proved from the 12-square identity
     `sum_j (L * r_j - S * lam_j)^2 = L * (L * sum_j r_j^2 - S^2) >= 0`.
-/

namespace LcdmCert

open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

/-- Three-dimensional Galactic Cartesian vector `(x, y, z)`. -/
structure Vec3 (R : Type) where
  x : R
  y : R
  z : R

/-- Symmetric `3 x 3` inverse-covariance matrix. -/
structure SymMat3 (R : Type) where
  sxx : R
  sxy : R
  sxz : R
  syy : R
  syz : R
  szz : R

def vecSub {R : Type} [CommRing R] (u v : Vec3 R) : Vec3 R :=
  ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩

def dot3 {R : Type} [CommRing R] (u v : Vec3 R) : R :=
  u.x * v.x + u.y * v.y + u.z * v.z

def symMulVec {R : Type} [CommRing R] (S : SymMat3 R) (v : Vec3 R) : Vec3 R :=
  ⟨S.sxx * v.x + S.sxy * v.y + S.sxz * v.z,
   S.sxy * v.x + S.syy * v.y + S.syz * v.z,
   S.sxz * v.x + S.syz * v.y + S.szz * v.z⟩

def quadForm3 {R : Type} [CommRing R] (S : SymMat3 R) (v : Vec3 R) : R :=
  dot3 v (symMulVec S v)

/-- Exact 3D normal-equation completion of the square: if `S v_* = b`, then for every `v in R^3`,
    `(v^T S v - 2 b^T v) - (v_*^T S v_* - 2 b^T v_*) = (v - v_*)^T S (v - v_*)`. -/
theorem normal_eq_global_min_identity
    {R : Type} [CommRing R]
    (S : SymMat3 R) (b v v_star : Vec3 R)
    (hnorm : symMulVec S v_star = b) :
    (quadForm3 S v - 2 * dot3 b v) - (quadForm3 S v_star - 2 * dot3 b v_star) =
      quadForm3 S (vecSub v v_star) := by
  cases S; cases b; cases v; cases v_star
  injection hnorm with hx hy hz
  unfold quadForm3 symMulVec dot3 vecSub at *
  dsimp at *
  grind

private theorem nonneg_of_pos_mul_nonneg
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    {a b : R} (ha : 0 < a) (hab : 0 ≤ a * b) : 0 ≤ b := by
  by_cases hb : b < 0
  · have hmb : 0 < -b := by grind
    have hp : 0 < a * (-b) := OrderedRing.mul_pos ha hmb
    grind
  · grind

private theorem sq_nonneg_ring
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (x : R) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact OrderedRing.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have hp : 0 ≤ (-x) * (-x) := OrderedRing.mul_nonneg hnx hnx
    grind

private theorem cs_step_sum
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (L S A B C l r : R)
    (hprev : 0 ≤ L * L * A - 2 * L * S * B + S * S * C) :
    0 ≤ L * L * (A + r * r) - 2 * L * S * (B + l * r) + S * S * (C + l * l) := by
  have hterm : 0 ≤ (L * r - S * l) * (L * r - S * l) := sq_nonneg_ring (L * r - S * l)
  have hexp :
      L * L * (A + r * r) - 2 * L * S * (B + l * r) + S * S * (C + l * l) =
        (L * L * A - 2 * L * S * B + S * S * C) + (L * r - S * l) * (L * r - S * l) := by
    grind
  rw [hexp]
  grind

private theorem cs_core_bound
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (L Q S : R)
    (l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11 : R)
    (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 : R)
    (hL_pos : 0 < L)
    (hL : l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 +
          l6*l6 + l7*l7 + l8*l8 + l9*l9 + l10*l10 + l11*l11 = L)
    (hQ : r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 +
          r6*r6 + r7*r7 + r8*r8 + r9*r9 + r10*r10 + r11*r11 = Q)
    (hS : l0*r0 + l1*r1 + l2*r2 + l3*r3 + l4*r4 + l5*r5 +
          l6*r6 + l7*r7 + l8*r8 + l9*r9 + l10*r10 + l11*r11 = S) :
    S * S ≤ L * Q := by
  have s1 : 0 ≤ L * L * (r0 * r0) - 2 * L * S * (l0 * r0) + S * S * (l0 * l0) := by
    have h0 := sq_nonneg_ring (L * r0 - S * l0)
    grind
  have s2  := cs_step_sum L S _ _ _ l1  r1  s1
  have s3  := cs_step_sum L S _ _ _ l2  r2  s2
  have s4  := cs_step_sum L S _ _ _ l3  r3  s3
  have s5  := cs_step_sum L S _ _ _ l4  r4  s4
  have s6  := cs_step_sum L S _ _ _ l5  r5  s5
  have s7  := cs_step_sum L S _ _ _ l6  r6  s6
  have s8  := cs_step_sum L S _ _ _ l7  r7  s7
  have s9  := cs_step_sum L S _ _ _ l8  r8  s8
  have s10 := cs_step_sum L S _ _ _ l9  r9  s9
  have s11 := cs_step_sum L S _ _ _ l10 r10 s10
  have s12 := cs_step_sum L S _ _ _ l11 r11 s11
  rw [hQ, hS, hL] at s12
  have hfac : L * L * Q - 2 * L * S * S + S * S * L = L * (L * Q - S * S) := by grind
  rw [hfac] at s12
  have hd := nonneg_of_pos_mul_nonneg hL_pos s12
  grind

/-- Exact 12-component Cauchy-Schwarz inequality over any linearly ordered commutative ring `R`. -/
theorem cauchy_schwarz_12
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11 : R)
    (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 : R)
    (hL : 0 < l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 +
              l6*l6 + l7*l7 + l8*l8 + l9*l9 + l10*l10 + l11*l11) :
    let L := l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 +
             l6*l6 + l7*l7 + l8*l8 + l9*l9 + l10*l10 + l11*l11
    let Q := r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 +
             r6*r6 + r7*r7 + r8*r8 + r9*r9 + r10*r10 + r11*r11
    let S := l0*r0 + l1*r1 + l2*r2 + l3*r3 + l4*r4 + l5*r5 +
             l6*r6 + l7*r7 + l8*r8 + l9*r9 + l10*r10 + l11*r11
    S * S ≤ L * Q :=
  cs_core_bound _ _ _ l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11 r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11
    hL rfl rfl rfl

end LcdmCert
