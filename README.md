# Multi-probe tests of constant dark energy, cosmic acceleration, ΛCDM concordance, and single-frame isotropy

**Tom Maciejewski** · Preprint, 2026 · [Read the paper (PDF)](paper.pdf) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24726673.svg)](https://doi.org/10.5281/zenodo.24726673)

## Abstract

We test three foundational pillars of the standard ΛCDM cosmological model—constant dark energy and cosmic acceleration, early-to-late parameter concordance, and a single statistically isotropic cosmic rest frame—against public supernova, baryon acoustic oscillation (BAO), cosmic microwave background (CMB), and laboratory datasets. First, combining the full 1,365 × 1,365 Pantheon+ supernova statistical-plus-systematic covariance matrix with DESI DR2 BAO, Planck CMB priors, and CMB lensing while leaving an unconstrained host-galaxy mass step, cosmic supernova age evolution disfavors a cosmological constant by Δχ² = 40.8 to 87.4 (6.0σ to 9.0σ) and makes a presently non-accelerating universe (q₀ ≥ 0) statistically indistinguishable from the best fit (Δχ² = 0.07). By contrast, Wiltshire's zero-dark-energy Timescape model fails DESI DR2 BAO at χ² = 292.9 (11 degrees of freedom), and static metrics with fixed rulers fail supernova–BAO distance duality. Second, enforcing terrestrial neutrino oscillation mass bounds alongside 2026 laboratory deuterium burning rates and local H₀ excludes six-parameter ΛCDM concordance at 4.4σ–4.7σ omitting lithium (5.7σ–5.9σ with lithium). Third, minimizing over all three-dimensional observer velocities shows that no single isotropic FLRW rest frame reconciles kinematic redshift and aberration dipoles with radio and quasar number counts (5.7σ excluded in 3D, 4.6σ with conservative clustering errors, even allowing an arbitrary intrinsic CMB dipole).

## What was done

- Cholesky generalized least-squares joint fits across the complete 1,365 x 1,365 Pantheon+ STAT+SYS covariance matrix, the 13 x 13 DESI DR2 BAO likelihood, Planck 2018 distance priors, and ACT DR6 + Planck CMB lensing with an analytically profiled residual host-galaxy mass step.
- Direct DESI DR2 BAO geometric tests of Wiltshire's zero-dark-energy Timescape model (chi^2 = 292.89 bare and 597.56 dressed on 11 dof) and Etherington distance-duality proofs for static metrics.
- Six-parameter ΛCDM+SBBN concordance optimization under terrestrial neutrino oscillation mass floors (0.0587 eV NO, 0.0995 eV IO), 2026 laboratory deuterium nuclear cross sections, and local H_0.
- Exact three-dimensional Galactic Cartesian quadratic-form minimization over all observer velocities v in R^3 across kinematic aberration/redshift dipoles and radio/quasar number-count dipoles, with and without a free 3D intrinsic CMB dipole.

## Contents

| File | What it is |
|---|---|
| [`paper.pdf`](paper.pdf) | Compiled manuscript |
| [`paper.tex`](paper.tex) | LaTeX source |
| [`paper.bib`](paper.bib) | Structured BibTeX references |
| [`lcdm-falsification-figure.pdf`](lcdm-falsification-figure.pdf) | Vector PDF figure |
| [`research/`](research/) | Archived Pantheon+ `STAT+SYS` covariance, DESI DR2 BAO covariance, and FIRAS dipole tables |
| [`LcdmCert/`](LcdmCert/) | Zero-dependency Lean 4.35.0 formalization (`lake build && lake env leanchecker --fresh`) |
| [`anc/`](anc/) | Verification scripts (`anc/verify.py`, `anc/check_lcdm_falsification.py`) and recorded output (`anc/verification-output.txt`) |

## Checking the computations

```bash
python3 anc/verify.py
python3 anc/check_lcdm_falsification.py
lake build
lake env lean AxiomAudit.lean
lake env leanchecker --fresh
```

## Citing this paper

```bibtex
@misc{maciejewski2026lcdmtests,
  author = {Maciejewski, Tom},
  title  = {Multi-probe tests of constant dark energy, cosmic acceleration, ΛCDM concordance, and single-frame isotropy},
  year   = {2026},
  note   = {Preprint},
  doi    = {10.5281/zenodo.24726673},
}
```

## Status

This is a preprint and has not been peer reviewed. If you find an error, please open an issue.

## License

The paper is licensed under [CC BY 4.0](LICENSE). The code and formalization files are under the [MIT License](LICENSE-CODE).
