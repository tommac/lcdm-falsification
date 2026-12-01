/-
  LcdmCert/StaticDuality.lean

  Zero-dependency Lean 4.35.0 formalization of Section 1 / Paper 3A Eq. (2):
  Etherington reciprocity & supernova-BAO distance duality in static vs. expanding spacetimes.
  1. `static_fixed_ruler_duality_violation`: In any static spherically symmetric spacetime
     with photon redshift `1 + z > 1` (`z > 0`) and fixed proper BAO ruler `L_0` (`D_M = R > 0`),
     Etherington reciprocity `d_L = (1 + z)^2 R` strictly exceeds the expanding comoving-ruler
     law `(1 + z) D_M` by `z * (1 + z) * R > 0`.
  2. `static_duality_factor_three_at_z2`: At `z = 2` (the DESI Lyman-alpha BAO regime),
     `d_L / D_M = 9` vs. `1 + z = 3`, an exact factor-of-3 distance-ratio discrepancy.
  3. `weyl_shrinking_ruler_restores_duality`: Co-shrinking Weyl rulers `D_M_weyl = (1 + z) R`
     restore `d_L = (1 + z) * D_M_weyl` identically.
-/

namespace LcdmCert

open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

/-- Static metric with a fixed proper BAO ruler (`D_M = R > 0`) violates the expanding
    comoving-ruler duality `d_L = (1 + z) D_M` for every `z > 0` (`d_L - (1 + z) D_M = z(1 + z)R > 0`). -/
theorem static_fixed_ruler_duality_violation
    {R : Type} [CommRing R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (z rad : R) (hz : 0 < z) (hrad : 0 < rad) :
    let d_L := (1 + z) * (1 + z) * rad
    let D_M := rad
    d_L - (1 + z) * D_M = z * (1 + z) * rad ∧ (1 + z) * D_M < d_L := by
  dsimp
  have h1z : 0 < 1 + z := by grind
  have hz1z : 0 < z * (1 + z) := OrderedRing.mul_pos hz h1z
  have hpos : 0 < z * (1 + z) * rad := OrderedRing.mul_pos hz1z hrad
  refine ⟨by grind, by grind⟩

/-- At `z = 2`, a static fixed-ruler metric predicts `d_L = 9 R = 3 * ((1 + 2) R)`. -/
theorem static_duality_factor_three_at_z2
    {R : Type} [CommRing R] (rad : R) :
    (1 + (2 : R)) * (1 + (2 : R)) * rad = 3 * ((1 + (2 : R)) * rad) := by
  grind

/-- Weyl-rescaled static frame with co-shrinking ruler `L(z) = L_0 / (1 + z)` gives
    `D_M_weyl = (1 + z) * rad` and restores `d_L = (1 + z) * D_M_weyl` identically. -/
theorem weyl_shrinking_ruler_restores_duality
    {R : Type} [CommRing R] (z rad : R) :
    let d_L := (1 + z) * (1 + z) * rad
    let D_M_weyl := (1 + z) * rad
    d_L = (1 + z) * D_M_weyl := by
  dsimp
  grind

end LcdmCert
