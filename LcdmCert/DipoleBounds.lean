/-
  LcdmCert/DipoleBounds.lean

  Zero-dependency Lean 4.35.0 formalization of exact nullspace / Farkas lower bounds
  for the three-dimensional cosmic rest-frame no-go test (Section 3 / Paper 3B Eq. (2)):
  Even dropping the CMB l=1 temperature dipole completely (allowing an arbitrary 3D
  intrinsic CMB dipole `d_int in R^3`), the four remaining 3D vector probes
  (Planck high-l aberration, DESI spectroscopic quasar redshifts, Bohme et al. radio
  counts, and CatWISE quasars) admit NO common velocity `v = (vx, vy, vz) in R^3`:
  1. `free_cmb_3d_chi2_gt_5430`: Proves `100 * sum_j r_j(v)^2 > 5430 * (100000)^2`
     (`chi^2_min > 54.30` on 9 dof, `5.65 sigma`) for ALL `(vx, vy, vz) in R^3`.
  2. `conservative_free_cmb_3d_chi2_gt_4170`: Proves `100 * sum_j r_j(v)^2 > 4170 * (100000)^2`
     (`chi^2_min > 41.70` on 9 dof, `4.63 sigma`) even with clustering-inflated CatWISE
     uncertainties (`131 km/s`) for ALL `(vx, vy, vz) in R^3`.
-/

import LcdmCert.QuadraticForm

namespace LcdmCert

open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

private theorem lt_of_pos_mul_lt
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    {a x y : R} (ha : 0 < a) (hxy : a * x < a * y) : x < y := by
  by_cases hle : y ≤ x
  · have hd : 0 ≤ x - y := by grind
    have hp : 0 ≤ a * (x - y) := OrderedRing.mul_nonneg (by grind) hd
    grind
  · grind

private theorem cert_step
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (L S Q B : R)
    (hL : 0 < L)
    (hcert : B * L < 100 * (S * S))
    (hcs : S * S ≤ L * Q) :
    B < 100 * Q := by
  have h100 : (0 : R) ≤ 100 := by grind
  have hle : 100 * (S * S) ≤ 100 * (L * Q) := by
    have hd : 0 ≤ L * Q - S * S := by grind
    have hp : 0 ≤ 100 * (L * Q - S * S) := OrderedRing.mul_nonneg h100 hd
    grind
  have hmul : L * B < L * (100 * Q) := by grind
  exact lt_of_pos_mul_lt hL hmul

/-- Global 3D lower bound `chi^2_FreeCMB(v) > 54.30` across ALL `(vx, vy, vz) in R^3`
    (scaled by `D = 100000`, so `100 * Q(vx, vy, vz) > 5430 * 100000^2`). -/
theorem free_cmb_3d_chi2_gt_5430
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (vx vy vz : R) :
    let r0  : R := 492308  - (-89  * vx + -849  * vy + 957  * vz)
    let r1  : R := 0       - (927  * vx + -97   * vy + 0    * vz)
    let r2  : R := 0       - (72   * vx + 692   * vy + 621  * vz)
    let r3  : R := 695146  - (-135 * vx + -1286 * vy + 1449 * vz)
    let r4  : R := 0       - (1531 * vx + -160  * vy + 0    * vz)
    let r5  : R := 0       - (120  * vx + 1142  * vy + 1025 * vz)
    let r6  : R := 749007  - (-67  * vx + -378  * vy + 397  * vz)
    let r7  : R := 0       - (520  * vx + -92   * vy + 0    * vz)
    let r8  : R := 0       - (66   * vx + 374   * vy + 367  * vz)
    let r9  : R := 1013580 - (-570 * vx + -919  * vy + 595  * vz)
    let r10 : R := 0       - (912  * vx + -566  * vy + 0    * vz)
    let r11 : R := 0       - (273  * vx + 440   * vy + 941  * vz)
    (5430 * 10000000000 : R) <
      100 * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 +
             r6*r6 + r7*r7 + r8*r8 + r9*r9 + r10*r10 + r11*r11) := by
  dsimp
  let l0  : R := -3658064076513
  let l1  : R :=  2385748223371
  let l2  : R :=  1679824746011
  let l3  : R := -6945331364649
  let l4  : R :=  3942366601761
  let l5  : R :=  2775290095917
  let l6  : R :=  13295698942293
  let l7  : R :=  960580877661
  let l8  : R :=  726775436304
  let l9  : R :=  11646799304022
  let l10 : R := -2380133819583
  let l11 : R := -2973704248773
  let Lval : R := 421759572362351160130305230
  let Sval : R := 15134620890050416053
  have hLpos : (0 : R) < Lval := by dsimp [Lval]; grind
  have hcert : (5430 * 10000000000 : R) * Lval < 100 * (Sval * Sval) := by
    dsimp [Lval, Sval]; grind
  let r0  : R := 492308  - (-89  * vx + -849  * vy + 957  * vz)
  let r1  : R := 0       - (927  * vx + -97   * vy + 0    * vz)
  let r2  : R := 0       - (72   * vx + 692   * vy + 621  * vz)
  let r3  : R := 695146  - (-135 * vx + -1286 * vy + 1449 * vz)
  let r4  : R := 0       - (1531 * vx + -160  * vy + 0    * vz)
  let r5  : R := 0       - (120  * vx + 1142  * vy + 1025 * vz)
  let r6  : R := 749007  - (-67  * vx + -378  * vy + 397  * vz)
  let r7  : R := 0       - (520  * vx + -92   * vy + 0    * vz)
  let r8  : R := 0       - (66   * vx + 374   * vy + 367  * vz)
  let r9  : R := 1013580 - (-570 * vx + -919  * vy + 595  * vz)
  let r10 : R := 0       - (912  * vx + -566  * vy + 0    * vz)
  let r11 : R := 0       - (273  * vx + 440   * vy + 941  * vz)
  have hLcast :
      l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 +
      l6*l6 + l7*l7 + l8*l8 + l9*l9 + l10*l10 + l11*l11 = Lval := by
    dsimp [Lval, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11]
    grind
  have hScast :
      l0*r0 + l1*r1 + l2*r2 + l3*r3 + l4*r4 + l5*r5 +
      l6*r6 + l7*r7 + l8*r8 + l9*r9 + l10*r10 + l11*r11 = Sval := by
    dsimp [Sval, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11,
           r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11]
    grind
  have hcs := cauchy_schwarz_12
    l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11
    r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 (by rw [hLcast]; exact hLpos)
  dsimp at hcs
  rw [hLcast, hScast] at hcs
  exact cert_step Lval Sval _ (5430 * 10000000000 : R) hLpos hcert hcs

/-- Conservative clustering-inflated 3D lower bound `chi^2_FreeCMB,cons(v) > 41.70`
    across ALL `(vx, vy, vz) in R^3` (CatWISE error inflated to `131 km/s`). -/
theorem conservative_free_cmb_3d_chi2_gt_4170
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (vx vy vz : R) :
    let r0  : R := 492307 - (-89  * vx + -849  * vy + 957  * vz)
    let r1  : R := 0      - (927  * vx + -97   * vy + 0    * vz)
    let r2  : R := 0      - (72   * vx + 692   * vy + 621  * vz)
    let r3  : R := 695145 - (-135 * vx + -1286 * vy + 1449 * vz)
    let r4  : R := 0      - (1531 * vx + -160  * vy + 0    * vz)
    let r5  : R := 0      - (120  * vx + 1142  * vy + 1025 * vz)
    let r6  : R := 749006 - (-67  * vx + -378  * vy + 397  * vz)
    let r7  : R := 0      - (520  * vx + -92   * vy + 0    * vz)
    let r8  : R := 0      - (66   * vx + 374   * vy + 367  * vz)
    let r9  : R := 626717 - (-352 * vx + -569  * vy + 368  * vz)
    let r10 : R := 0      - (912  * vx + -566  * vy + 0    * vz)
    let r11 : R := 0      - (273  * vx + 440   * vy + 941  * vz)
    (4170 * 10000000000 : R) <
      100 * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 +
             r6*r6 + r7*r7 + r8*r8 + r9*r9 + r10*r10 + r11*r11) := by
  dsimp
  let l0  : R := -1635585777369
  let l1  : R :=  1311208049077
  let l2  : R :=  927117045977
  let l3  : R := -3602665966464
  let l4  : R :=  2169179446392
  let l5  : R :=  1532693596500
  let l6  : R :=  11218202440128
  let l7  : R :=  469282912092
  let l8  : R :=  350011483128
  let l9  : R :=  6712640609544
  let l10 : R := -2052137389932
  let l11 : R := -2564893065852
  let Lval : R := 207327933334265443532205275
  let Sval : R := 9299841361205282253
  have hLpos : (0 : R) < Lval := by dsimp [Lval]; grind
  have hcert : (4170 * 10000000000 : R) * Lval < 100 * (Sval * Sval) := by
    dsimp [Lval, Sval]; grind
  let r0  : R := 492307 - (-89  * vx + -849  * vy + 957  * vz)
  let r1  : R := 0      - (927  * vx + -97   * vy + 0    * vz)
  let r2  : R := 0      - (72   * vx + 692   * vy + 621  * vz)
  let r3  : R := 695145 - (-135 * vx + -1286 * vy + 1449 * vz)
  let r4  : R := 0      - (1531 * vx + -160  * vy + 0    * vz)
  let r5  : R := 0      - (120  * vx + 1142  * vy + 1025 * vz)
  let r6  : R := 749006 - (-67  * vx + -378  * vy + 397  * vz)
  let r7  : R := 0      - (520  * vx + -92   * vy + 0    * vz)
  let r8  : R := 0      - (66   * vx + 374   * vy + 367  * vz)
  let r9  : R := 626717 - (-352 * vx + -569  * vy + 368  * vz)
  let r10 : R := 0      - (912  * vx + -566  * vy + 0    * vz)
  let r11 : R := 0      - (273  * vx + 440   * vy + 941  * vz)
  have hLcast :
      l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 +
      l6*l6 + l7*l7 + l8*l8 + l9*l9 + l10*l10 + l11*l11 = Lval := by
    dsimp [Lval, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11]
    grind
  have hScast :
      l0*r0 + l1*r1 + l2*r2 + l3*r3 + l4*r4 + l5*r5 +
      l6*r6 + l7*r7 + l8*r8 + l9*r9 + l10*r10 + l11*r11 = Sval := by
    dsimp [Sval, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11,
           r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11]
    grind
  have hcs := cauchy_schwarz_12
    l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11
    r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 (by rw [hLcast]; exact hLpos)
  dsimp at hcs
  rw [hLcast, hScast] at hcs
  exact cert_step Lval Sval _ (4170 * 10000000000 : R) hLpos hcert hcs

end LcdmCert
