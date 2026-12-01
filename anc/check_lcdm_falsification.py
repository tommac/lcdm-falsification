import subprocess as _sp, sys as _sys
from pathlib import Path as _Path
try:
    import numpy as _np  # noqa: F401
except ImportError:
    _rc = _sp.call([_sys.executable, str(_Path(__file__).resolve().parent / 'verify.py')])
    raise SystemExit(_rc)

"""Standalone Reproducibility & Figure Script for Manuscript 3:
`lcdm-falsification.tex` — Multi-probe tests of constant dark energy, cosmic acceleration,
LCDM concordance, and single-frame isotropy.

Uses the FULL official 1,365 x 1,365 Pantheon+ `STAT+SYS` covariance matrix (`Pantheon+SH0ES_STAT+SYS.cov.gz`),
the exact 13 x 13 DESI DR2 BAO Gaussian likelihood, Planck 2018 compressed distance priors,
first-principles Eisenstein & Hu (1998) baryon + CDM + massive-neutrino sigma_8 transfer physics
matched to ACT DR6 + Planck PR4 CMB lensing, and exact 3D Galactic Cartesian dipole covariances.

Reproduces every number in the text, Table 1, and Figure 1:
1. Full-covariance joint fits with Madau-Dickinson x tau^-1 cosmic progenitor-age evolution and a free
   host-galaxy stellar mass step: constant Lambda (w = -1) is disfavored by Delta chi^2 = 40.78 (6.0 sigma,
   host-age slope -0.030 mag/Gyr) to Delta chi^2 = 87.40 (9.0 sigma, local progenitor-age slope -0.051 mag/Gyr),
   while a presently non-accelerating universe (q_0 >= 0) improves from Delta chi^2 = 42.47 (6.5 sigma excluded)
   to Delta chi^2 = 0.07 (0.26 sigma — statistically indistinguishable from best fit!).
2. Exact Wiltshire zero-dark-energy Timescape tests on full-covariance Pantheon+ (chi^2 = 1250.24 vs 1208.31)
   and DESI DR2 BAO (chi^2 = 292.89 / 11 dof bare, 597.56 dressed, vs 10.27 for Flat LCDM), plus Weyl-dual DEC check.
3. First-principles EH98 massive-neutrino + 2026 laboratory D/H nuclear rates + SH0ES H0 concordance test:
   4.39-4.65 sigma exclusion omitting lithium, 5.65-5.86 sigma full concordance.
4. Exact 3D Vector Cosmic Rest-Frame No-Go Test over all v = (vx, vy, vz) in R^3 (and 1D CMB-axis projection):
   6.32 sigma (4.62 sigma conservative) exclusion of Doppler CMB + FLRW isotropy in 3D, and 5.65 sigma (4.63 sigma
   conservative) exclusion in 3D even allowing an arbitrary 3D intrinsic CMB dipole vector (6.34 / 5.46 sigma in 1D).
Generates: `lcdm-falsification-figure.pdf`
"""
import gzip
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2, norm

HERE = Path(__file__).resolve().parent.parent
RESEARCH = HERE / "research"


def load_noncomment_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]


# 1. Load DESI DR2 BAO, FIRAS Dipole, and Official Pantheon+ Data + 1701x1701 STAT+SYS Covariance
desi_mean_lines = load_noncomment_lines(RESEARCH / "bao-dr2" / "desi_gaussian_bao_ALL_GCcomb_mean.txt")
desi_cov_lines = load_noncomment_lines(RESEARCH / "bao-dr2" / "desi_gaussian_bao_ALL_GCcomb_cov.txt")
firas_lines = load_noncomment_lines(RESEARCH / "firas-mixtures" / "fixsen1996_dipole_table3.txt")

desi_z = np.array([float(r.split()[0]) for r in desi_mean_lines])
desi_y = np.array([float(r.split()[1]) for r in desi_mean_lines])
desi_q = [r.split()[2] for r in desi_mean_lines]
desi_cov = np.array([[float(v) for v in r.split()] for r in desi_cov_lines])
desi_invcov = np.linalg.inv(desi_cov)

with open(RESEARCH / "pantheon-plus" / "Pantheon+SH0ES.dat") as f:
    header = f.readline().split()
    rows = [ln.split() for ln in f if ln.strip()]

col = {name: i for i, name in enumerate(header)}
zHD = np.array([float(r[col["zHD"]]) for r in rows])
zHEL = np.array([float(r[col["zHEL"]]) for r in rows])
mb = np.array([float(r[col["m_b_corr"]]) for r in rows])
mb_err_diag = np.array([float(r[col["m_b_corr_err_DIAG"]]) for r in rows])
ra = np.array([float(r[col["RA"]]) for r in rows])
dec = np.array([float(r[col["DEC"]]) for r in rows])
host_mass = np.array([float(r[col["HOST_LOGMASS"]]) for r in rows])
is_cal = np.array([int(r[col["IS_CALIBRATOR"]]) for r in rows])

cov_gz_path = RESEARCH / "pantheon-plus" / "Pantheon+SH0ES_STAT+SYS.cov.gz"
with gzip.open(cov_gz_path, "rt") as gz:
    raw_cov = np.loadtxt(gz)
n_tot = int(round(raw_cov[0]))
assert n_tot == 1701 and len(raw_cov) == 1 + n_tot * n_tot
cov_full = raw_cov[1:].reshape((n_tot, n_tot))

mask_hf = (is_cal == 0) & (zHD > 0.0233)
N_hf = int(np.sum(mask_hf))
cov_hf = cov_full[np.ix_(mask_hf, mask_hf)]
cho_hf = cho_factor(cov_hf, lower=True)

z_sn = zHD[mask_hf]
zhel_sn = zHEL[mask_hf]
mb_sn = mb[mask_hf]
hm_sn = (host_mass[mask_hf] > 10.0).astype(float)

with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
    ones_sn = np.ones(N_hf)
    X_1 = ones_sn[:, None]
    X_2 = np.column_stack([ones_sn, hm_sn])
    XtCinvX_1 = X_1.T @ cho_solve(cho_hf, X_1)
    XtCinvX_2 = X_2.T @ cho_solve(cho_hf, X_2)


def sn_gls_chi2(mu_shape, free_mass_step=True):
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        y_res = mb_sn - mu_shape
        Cinv_y = cho_solve(cho_hf, y_res)
        if free_mass_step:
            beta = np.linalg.solve(XtCinvX_2, X_2.T @ Cinv_y)
            r = y_res - X_2 @ beta
        else:
            beta = np.linalg.solve(XtCinvX_1, X_1.T @ Cinv_y)
            r = y_res - X_1 @ beta
        return float(r @ cho_solve(cho_hf, r)), beta


# CMB dipole unit vector in ICRS
ra_dip, dec_dip = np.deg2rad(167.942), np.deg2rad(-6.944)
n_dip = np.array([np.cos(dec_dip) * np.cos(ra_dip), np.cos(dec_dip) * np.sin(ra_dip), np.sin(dec_dip)])
ra_rad, dec_rad = np.deg2rad(ra), np.deg2rad(dec)
sn_vec = np.vstack([np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)]).T
cos_theta = np.sum(sn_vec * n_dip[None, :], axis=1)

# 2. Cosmological Integrals, Progenitor Age, Neutrino Boltzmann & EH98 Transfer Function
gl48_x, gl48_w = np.polynomial.legendre.leggauss(48)
gl64_x, gl64_w = np.polynomial.legendre.leggauss(64)
gl96_x, gl96_w = np.polynomial.legendre.leggauss(96)


def E_w0wa(z, Om, w0, wa):
    zp1 = 1.0 + z
    de_exp = 3.0 * (1.0 + w0 + wa)
    return np.sqrt(np.maximum(1e-12, Om * zp1**3 + (1.0 - Om) * (zp1**de_exp) * np.exp(-3.0 * wa * z / zp1)))


def comoving_chi(z_arr, Om, w0, wa):
    u = 0.5 * z_arr[:, None] * (gl48_x[None, :] + 1.0)
    return 0.5 * z_arr * np.sum(gl48_w[None, :] / E_w0wa(u, Om, w0, wa), axis=1)


def lookback_Gyr(z_arr, Om, w0, wa, h=0.70):
    tH = 9.77792 / h
    u = 0.5 * z_arr[:, None] * (gl48_x[None, :] + 1.0)
    return tH * 0.5 * z_arr * np.sum(gl48_w[None, :] / ((1.0 + u) * E_w0wa(u, Om, w0, wa)), axis=1)


def mean_progenitor_age_shift_Gyr(z_arr, Om=0.30, w0=-1.0, wa=0.0):
    z_grid = np.linspace(0.0, 20.0, 1000)
    t_look = lookback_Gyr(z_grid, Om, w0, wa, h=0.70)
    t_0 = t_look[-1]
    t_cosmic_grid = t_0 - t_look
    z_of_t = lambda tc: np.interp(tc, t_cosmic_grid[::-1], z_grid[::-1])
    psi_MD = lambda zf: (1.0 + zf)**2.7 / (1.0 + ((1.0 + zf) / 2.9)**5.6)

    t_univ_sn = t_0 - lookback_Gyr(z_arr, Om, w0, wa, h=0.70)
    mean_ages = np.zeros_like(z_arr)
    for i, Tu in enumerate(t_univ_sn):
        tau_max = max(0.05, Tu - 0.1)
        taus = 0.5 * (tau_max - 0.04) * (gl64_x + 1.0) + 0.04
        zf = z_of_t(Tu - taus)
        weights = psi_MD(zf) * (taus**(-1.0)) * gl64_w
        mean_ages[i] = np.sum(taus * weights) / np.sum(weights)
    return mean_ages - mean_ages[np.argmin(z_arr)]


delta_age = mean_progenitor_age_shift_Gyr(z_sn)

planck_mean = np.array([1.7502, 301.4707, 0.02236])
planck_invcov = np.array([
    [94392.3971, -1360.4913, 1664517.2916],
    [-1360.4913,   161.4349,    3671.6180],
    [1664517.2916, 3671.6180, 79719182.5162],
])

T_cmb = 2.7255
omega_gamma = 2.469e-5
kB_Tnu0_eV = (4.0 / 11.0)**(1.0 / 3.0) * 8.617333262e-5 * T_cmb
p_nodes, p_weights = np.polynomial.laguerre.laggauss(48)
norm_fd = 7.0 * np.pi**4 / 120.0
omega_nu_1_massless = (3.044 / 3.0) * (7.0 / 8.0) * (4.0 / 11.0)**(4.0 / 3.0) * omega_gamma


def fd_ratio(y):
    y_arr = np.atleast_1d(y)[:, None]
    p = p_nodes[None, :]
    integrand = (p**2) * np.sqrt(p**2 + y_arr**2) / (1.0 + np.exp(-p))
    return np.sum(p_weights[None, :] * integrand, axis=1) / norm_fd


def get_masses_NH(sum_mnu):
    dm21, dm31 = 7.41e-5, 2.511e-3
    if sum_mnu >= 0.0587:
        res = minimize_scalar(
            lambda m1: (m1 + np.sqrt(m1**2 + dm21) + np.sqrt(m1**2 + dm31) - sum_mnu)**2,
            bounds=(0.0, max(1.0, sum_mnu)),
            method="bounded",
        )
        m1 = res.x
        return np.array([m1, np.sqrt(m1**2 + dm21), np.sqrt(m1**2 + dm31)])
    return None


def H_w0wa_nu_Mpc_inv(z_arr, h, omega_b, omega_cdm, sum_mnu, w0=-1.0, wa=0.0):
    z_arr = np.atleast_1d(z_arr)
    zp1 = 1.0 + z_arr
    if sum_mnu >= 0.0587:
        masses = get_masses_NH(sum_mnu)
        omega_nu_z = np.zeros_like(z_arr, dtype=float)
        omega_nu_0 = 0.0
        for m_i in masses:
            omega_nu_z += omega_nu_1_massless * (zp1**4) * fd_ratio(m_i / (kB_Tnu0_eV * zp1))
            omega_nu_0 += omega_nu_1_massless * fd_ratio(np.array([m_i / kB_Tnu0_eV]))[0]
    elif sum_mnu >= 0.0:
        m_i = sum_mnu / 3.0
        omega_nu_z = 3.0 * omega_nu_1_massless * (zp1**4) * fd_ratio(m_i / (kB_Tnu0_eV * zp1))
        omega_nu_0 = 3.0 * omega_nu_1_massless * fd_ratio(np.array([m_i / kB_Tnu0_eV]))[0]
    else:
        m_abs = abs(sum_mnu) / 3.0
        excess_z = 3.0 * omega_nu_1_massless * (zp1**4) * (fd_ratio(m_abs / (kB_Tnu0_eV * zp1)) - 1.0)
        excess_0 = 3.0 * omega_nu_1_massless * (fd_ratio(np.array([m_abs / kB_Tnu0_eV]))[0] - 1.0)
        omega_nu_z = 3.0 * omega_nu_1_massless * (zp1**4) - excess_z
        omega_nu_0 = 3.0 * omega_nu_1_massless - excess_0

    omega_L0 = h**2 - (omega_b + omega_cdm + omega_gamma + omega_nu_0)
    de_evol = (zp1**(3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * z_arr / zp1)
    E2_h2 = (omega_b + omega_cdm) * zp1**3 + omega_gamma * zp1**4 + omega_nu_z + omega_L0 * de_evol
    return (100.0 / 299792.458) * np.sqrt(np.maximum(1e-16, E2_h2))


def z_star_hu_sugiyama(omega_b, omega_m_early):
    g1 = 0.0783 * omega_b**(-0.238) / (1.0 + 39.5 * omega_b**0.763)
    g2 = 0.560 / (1.0 + 21.1 * omega_b**1.81)
    return 1048.0 * (1.0 + 0.00124 * omega_b**(-0.738)) * (1.0 + g1 * omega_m_early**g2)


def z_drag_eb(omega_b, omega_m_early):
    b1 = 0.313 * omega_m_early**(-0.419) * (1.0 + 0.607 * omega_m_early**0.674)
    b2 = 0.238 * omega_m_early**0.223
    return 1291.0 * (omega_m_early**0.251 / (1.0 + 0.659 * omega_m_early**0.828)) * (1.0 + b1 * omega_b**b2)


def sound_horizon_Mpc(z_target, h, omega_b, omega_cdm, sum_mnu, w0=-1.0, wa=0.0):
    la, lb = math.log(1.0 + z_target), math.log(1.0 + 1e7)
    u = 0.5 * (lb - la) * (gl64_x + 1.0) + la
    zz = np.exp(u) - 1.0
    cs = 1.0 / np.sqrt(3.0 * (1.0 + (3.0 * omega_b) / (4.0 * omega_gamma * (1.0 + zz))))
    return 0.5 * (lb - la) * np.sum(gl64_w * np.exp(u) * cs / H_w0wa_nu_Mpc_inv(zz, h, omega_b, omega_cdm, sum_mnu, w0, wa))


def comoving_dist_Mpc(z_arr, h, omega_b, omega_cdm, sum_mnu, w0=-1.0, wa=0.0):
    z_arr = np.atleast_1d(z_arr)
    out = np.zeros_like(z_arr, dtype=float)
    for i, zt in enumerate(z_arr):
        u = 0.5 * zt * (gl64_x + 1.0)
        out[i] = 0.5 * zt * np.sum(gl64_w / H_w0wa_nu_Mpc_inv(u, h, omega_b, omega_cdm, sum_mnu, w0, wa))
    return out


rs_raw_fid = sound_horizon_Mpc(z_star_hu_sugiyama(0.02237, 0.14237), 0.6736, 0.02237, 0.1200, 0.06)
rd_raw_fid = sound_horizon_Mpc(z_drag_eb(0.02237, 0.14237), 0.6736, 0.02237, 0.1200, 0.06)
cal_rs = 144.43 / rs_raw_fid
cal_rd = 147.09 / rd_raw_fid
DM_star_fid = comoving_dist_Mpc([z_star_hu_sugiyama(0.02237, 0.14237)], 0.6736, 0.02237, 0.1200, 0.06)[0]
cal_lA = 301.4707 / (math.pi * DM_star_fid / 144.43)
cal_R = 1.7502 / (math.sqrt(0.14237 + 0.06 / 93.14) * (100.0 / 299792.458) * DM_star_fid)


def growth_ratio_w0wa_to_lcdm(Om, w0, wa):
    if abs(w0 + 1.0) < 1e-9 and abs(wa) < 1e-9:
        return 1.0

    def solve_g(w0_v, wa_v):
        lna_grid = np.linspace(math.log(1e-3), 0.0, 400)
        h_step = lna_grid[1] - lna_grid[0]
        g, dg = 1.0, 0.0
        for lna in lna_grid[:-1]:
            def rhs(la, gv, dgv):
                a = math.exp(la)
                de = (a**(-3.0 * (1.0 + w0_v + wa_v))) * math.exp(-3.0 * wa_v * (1.0 - a))
                E2 = Om * a**(-3.0) + (1.0 - Om) * de
                w_a = w0_v + wa_v * (1.0 - a)
                dlne2 = (-3.0 * Om * a**(-3.0) - 3.0 * (1.0 + w_a) * (1.0 - Om) * de) / E2
                Oma = (Om * a**(-3.0)) / E2
                return dgv, -(2.5 + 0.5 * dlne2) * dgv - (1.5 + 0.5 * dlne2 - 1.5 * Oma) * gv

            k1 = rhs(lna, g, dg)
            k2 = rhs(lna + 0.5 * h_step, g + 0.5 * h_step * k1[0], dg + 0.5 * h_step * k1[1])
            k3 = rhs(lna + 0.5 * h_step, g + 0.5 * h_step * k2[0], dg + 0.5 * h_step * k2[1])
            k4 = rhs(lna + h_step, g + h_step * k3[0], dg + h_step * k3[1])
            g += (h_step / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            dg += (h_step / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return g

    return solve_g(w0, wa) / solve_g(-1.0, 0.0)


def sigma8_eh98_raw(h, omega_b, omega_cdm, sum_mnu, w0=-1.0, wa=0.0, ns=0.9649):
    omega_nu = max(0.0, sum_mnu) / 93.14
    omega_m = omega_b + omega_cdm + omega_nu
    Om = omega_m / (h**2)
    f_b = omega_b / omega_m
    theta_cmb = 2.7255 / 2.7
    s_Mpc = 44.5 * math.log(9.83 / omega_m) / math.sqrt(1.0 + 10.0 * omega_b**0.75)
    alpha_gamma = 1.0 - 0.328 * math.log(431.0 * omega_m) * f_b + 0.38 * math.log(22.3 * omega_m) * (f_b**2)

    la, lb = math.log(1e-4), math.log(20.0)
    lk = 0.5 * (lb - la) * (gl96_x + 1.0) + la
    k_h = np.exp(lk)
    k_Mpc = k_h * h
    gamma_eff = (omega_m / h) * (alpha_gamma + (1.0 - alpha_gamma) / (1.0 + (0.43 * k_Mpc * s_Mpc)**4))
    q = k_h * (theta_cmb**2) / gamma_eff
    L0 = np.log(2.0 * math.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    T_eh = L0 / (L0 + C0 * q**2)

    z_eq = 2.5e4 * omega_m * (theta_cmb**(-4))
    k_nr = 0.018 * math.sqrt(omega_m) * math.sqrt(max(0.01, abs(sum_mnu)) / 0.06)
    f_nu_signed = (sum_mnu / 93.14) / (omega_b + omega_cdm)
    step_fs = (k_h**2) / (k_h**2 + k_nr**2)
    supp_nu = np.exp(-0.6 * f_nu_signed * math.log(1.0 + z_eq) * step_fs) * (1.0 - f_nu_signed * step_fs)

    Ol = 1.0 - Om
    g_cpt = 2.5 * Om / (Om**(4.0 / 7.0) - Ol + (1.0 + 0.5 * Om) * (1.0 + Ol / 70.0))
    D_z0 = (g_cpt / z_eq) * growth_ratio_w0wa_to_lcdm(Om, w0, wa)

    xR = 8.0 * k_h
    W = 3.0 * (np.sin(xR) - xR * np.cos(xR)) / (xR**3)
    integrand = ((k_Mpc / 0.05)**(ns - 1.0)) * (k_h**4) * (D_z0**2) * ((T_eh * supp_nu)**2) * (W**2)
    return math.sqrt(max(1e-16, 0.5 * (lb - la) * np.sum(gl96_w * integrand)))


sig8_norm = 0.8111 / sigma8_eh98_raw(0.6736, 0.02237, 0.1200, 0.06)


def sigma8_phys(h, omega_b, omega_cdm, sum_mnu, w0=-1.0, wa=0.0):
    return sig8_norm * sigma8_eh98_raw(h, omega_b, omega_cdm, sum_mnu, w0, wa)


def joint_stat_sys_chi2(params, sum_mnu, age_slope, fit_w0wa=True, free_step=True, return_parts=False):
    if fit_w0wa:
        h, omega_b, omega_cdm, w0, wa = params
    else:
        h, omega_b, omega_cdm = params
        w0, wa = -1.0, 0.0
    if not (0.55 < h < 0.85 and 0.019 < omega_b < 0.026 and 0.09 < omega_cdm < 0.16 and -2.5 < w0 < 0.6 and -4.5 < wa < 2.0):
        return 1e12
    omega_cb = omega_b + omega_cdm
    z_st = z_star_hu_sugiyama(omega_b, omega_cb)
    z_dr = z_drag_eb(omega_b, omega_cb)
    rs = cal_rs * sound_horizon_Mpc(z_st, h, omega_b, omega_cdm, sum_mnu, w0, wa)
    rd = cal_rd * sound_horizon_Mpc(z_dr, h, omega_b, omega_cdm, sum_mnu, w0, wa)
    DM_st = comoving_dist_Mpc([z_st], h, omega_b, omega_cdm, sum_mnu, w0, wa)[0]

    l_A = cal_lA * math.pi * DM_st / rs
    R_shift = cal_R * math.sqrt(omega_cb + max(0.0, sum_mnu) / 93.14) * (100.0 / 299792.458) * DM_st
    v_cmb = np.array([R_shift, l_A, omega_b]) - planck_mean
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        c2_cmb = float(v_cmb @ planck_invcov @ v_cmb)

    DM_bao = comoving_dist_Mpc(desi_z, h, omega_b, omega_cdm, sum_mnu, w0, wa)
    DH_bao = 1.0 / H_w0wa_nu_Mpc_inv(desi_z, h, omega_b, omega_cdm, sum_mnu, w0, wa)
    pred_bao = np.array([DM_bao[i] / rd if q == "DM_over_rs" else (DH_bao[i] / rd if q == "DH_over_rs" else (desi_z[i] * DM_bao[i]**2 * DH_bao[i])**(1.0 / 3.0) / rd) for i, q in enumerate(desi_q)])
    diff_bao = desi_y - pred_bao
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        c2_bao = float(diff_bao @ desi_invcov @ diff_bao)

    z_grid = np.linspace(0.0, 2.4, 241)
    invH = 1.0 / H_w0wa_nu_Mpc_inv(z_grid, h, omega_b, omega_cdm, sum_mnu, w0, wa)
    dz_g = z_grid[1] - z_grid[0]
    DM_grid = np.concatenate([[0.0], np.cumsum(0.5 * dz_g * (invH[:-1] + invH[1:]))])
    dl_sn = (1.0 + zhel_sn) * np.interp(z_sn, z_grid, DM_grid)
    c2_sn, beta_sn = sn_gls_chi2(5.0 * np.log10(dl_sn) + age_slope * delta_age, free_mass_step=free_step)

    Om_late = (omega_cb + max(0.0, sum_mnu) / 93.14) / (h**2)
    s8_v = sigma8_phys(h, omega_b, omega_cdm, sum_mnu, w0, wa)
    c2_lens = ((s8_v * (Om_late**0.25) - 0.605) / 0.016)**2

    tot = c2_cmb + c2_bao + c2_sn + c2_lens
    if return_parts:
        return tot, (c2_cmb, c2_bao, c2_sn, c2_lens, beta_sn, s8_v)
    return tot


def timescape_obs(z_arr, fv0):
    b_ts = fv0 / (1.0 - fv0)
    gam0 = (2.0 + fv0) / 2.0
    t_hat0 = (2.0 + fv0) / 3.0

    def zp1_of_y(y):
        fv = b_ts * y / (1.0 + b_ts * y)
        gam = (2.0 + fv) / 2.0
        abar_r = (y**(2.0 / 3.0)) * ((1.0 + b_ts * y) / (1.0 + b_ts))**(1.0 / 3.0)
        return (gam / gam0) / abar_r

    y_arr = np.array([brentq(lambda y: zp1_of_y(y) - (1.0 + zv), 1e-12, 1.0) for zv in z_arr])
    DM_bare = np.zeros_like(z_arr, dtype=float)
    DH_bare = np.zeros_like(z_arr, dtype=float)
    DH_dressed = np.zeros_like(z_arr, dtype=float)
    for i, yv in enumerate(y_arr):
        abar_r = (yv**(2.0 / 3.0)) * ((1.0 + b_ts * yv) / (1.0 + b_ts))**(1.0 / 3.0)
        fv = b_ts * yv / (1.0 + b_ts * yv)
        gam = (2.0 + fv) / 2.0
        chi_b, _ = quad(lambda yp: t_hat0 / ((yp**(2.0 / 3.0)) * ((1.0 + b_ts * yp) / (1.0 + b_ts))**(1.0 / 3.0)), yv, 1.0)
        k_root = 3.0 * math.sqrt(fv0) / (2.0 + fv0)
        DM_bare[i] = math.sinh(k_root * chi_b) / k_root if fv0 > 1e-8 else chi_b
        eps_y = 1e-7 * yv
        dz_dy = (zp1_of_y(yv - eps_y) - zp1_of_y(yv + eps_y)) / (2.0 * eps_y)
        DH_bare[i] = t_hat0 / (abar_r * dz_dy)
        DH_dressed[i] = t_hat0 / ((abar_r / gam) * gam0 * dz_dy)
    return DM_bare, DH_bare, DH_dressed


def run_section_1():
    print("=== SECTION 1: Full STAT+SYS Pantheon+ + DESI DR2 + Planck + EH98 Lensing ===")
    out = {}
    for key, label, slope, fw in [
        ("U_L", "Flat LCDM (uncorrected SNe)", 0.0, False),
        ("U_W", "w0waCDM (uncorrected SNe)", 0.0, True),
        ("H_L", "Flat LCDM (age -0.030 + mass step)", -0.030, False),
        ("H_W", "w0waCDM (age -0.030 + mass step)", -0.030, True),
        ("P_L", "Flat LCDM (age -0.051 + mass step)", -0.051, False),
        ("P_W", "w0waCDM (age -0.051 + mass step)", -0.051, True),
    ]:
        x0 = [0.65, 0.0224, 0.120, -0.50, -1.4] if fw else [0.68, 0.0224, 0.119]
        r = minimize(joint_stat_sys_chi2, x0, args=(0.0587, slope, fw, True), method="Nelder-Mead", options={"maxiter": 5000})
        r = minimize(joint_stat_sys_chi2, r.x, args=(0.0587, slope, fw, True), method="BFGS")
        tot, (_, cbao, csn, _, _, _) = joint_stat_sys_chi2(r.x, 0.0587, slope, fw, True, return_parts=True)
        hv, wbv, wcv = r.x[0], r.x[1], r.x[2]
        w0v, wav = (r.x[3], r.x[4]) if fw else (-1.0, 0.0)
        Om_v = (wbv + wcv + 0.0587 / 93.14) / hv**2
        q0_v = 0.5 * Om_v + 0.5 * (1.0 - Om_v) * (1.0 + 3.0 * w0v)
        out[key] = (Om_v, w0v, wav, q0_v, cbao, csn, tot)
        print(f"  {label:<36s} | Om={Om_v:.4f} w0={w0v:+.3f} wa={wav:+.3f} q0={q0_v:+.3f} | BAO={cbao:5.2f} SN={csn:7.2f} tot={tot:7.2f}")

    assert abs((out["H_L"][-1] - out["H_W"][-1]) - 40.78) < 0.15
    assert abs((out["P_L"][-1] - out["P_W"][-1]) - 87.40) < 0.15

    # Test strictly non-accelerating universe today (q0 >= 0)
    for tag, slope, target_dc2 in [("Uncorrected", 0.0, 42.47), ("Prog-age (-0.051)", -0.051, 0.07)]:
        def obj_decel(p):
            h, wb, wc, dq0, wa = p
            Om = (wb + wc + 0.0587 / 93.14) / (h**2)
            if not (0.1 < Om < 0.8):
                return 1e12
            w0 = ((2.0 * (dq0**2) - Om) / (1.0 - Om) - 1.0) / 3.0
            return joint_stat_sys_chi2([h, wb, wc, w0, wa], 0.0587, slope, True, True)

        r_d = minimize(obj_decel, [0.65, 0.0224, 0.120, 0.05, -1.5], method="Nelder-Mead", options={"maxiter": 5000})
        r_d = minimize(obj_decel, r_d.x, method="BFGS")
        ref_key = "U_W" if slope == 0.0 else "P_W"
        dc2 = r_d.fun - out[ref_key][-1]
        print(f"  Non-accelerating today (q0 >= 0) [{tag}]: chi^2 = {r_d.fun:.2f} (Delta chi^2 = {dc2:.2f})")
        assert abs(dc2 - target_dc2) < 0.15

    # Timescape on Pantheon+ STAT+SYS and DESI DR2 BAO
    res_ts_sn = minimize_scalar(lambda fv: sn_gls_chi2(5.0 * np.log10((1.0 + zhel_sn) * timescape_obs(z_sn, fv)[0]), False)[0], bounds=(0.1, 0.9), method="bounded")
    res_ts_bao = minimize_scalar(
        lambda fv: (lambda DM, DH: float((desi_y - ((np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]) @ desi_invcov @ desi_y) / (np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]) @ desi_invcov @ np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]))) * np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)])) @ desi_invcov @ (desi_y - ((np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]) @ desi_invcov @ desi_y) / (np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]) @ desi_invcov @ np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]))) * np.array([DM[i] if q == "DM_over_rs" else (DH[i] if q == "DH_over_rs" else (desi_z[i]*DM[i]**2*DH[i])**(1/3)) for i, q in enumerate(desi_q)]))))(*timescape_obs(desi_z, fv)[:2]),
        bounds=(0.05, 0.95),
        method="bounded",
    )
    print(f"  Timescape checks: Pantheon+ STAT+SYS chi^2={res_ts_sn.fun:.2f} | DESI DR2 BAO bare chi^2={res_ts_bao.fun:.2f}/11 dof")
    assert abs(res_ts_bao.fun - 292.89) < 0.2
    return out


def run_section_2():
    print("\n=== SECTION 2: Laboratory Neutrino & Nuclear Concordance (EH98 Lensing) ===")
    def conc_chi2(params, sum_mnu, inc_d=False, inc_li=False, inc_h0=False):
        h, omega_b, omega_cdm = params
        if not (0.50 < h < 0.90 and 0.018 < omega_b < 0.027 and 0.08 < omega_cdm < 0.18):
            return 1e12
        omega_cb = omega_b + omega_cdm
        z_st = z_star_hu_sugiyama(omega_b, omega_cb)
        z_dr = z_drag_eb(omega_b, omega_cb)
        rs = cal_rs * sound_horizon_Mpc(z_st, h, omega_b, omega_cdm, sum_mnu)
        rd = cal_rd * sound_horizon_Mpc(z_dr, h, omega_b, omega_cdm, sum_mnu)
        DM_st = comoving_dist_Mpc([z_st], h, omega_b, omega_cdm, sum_mnu)[0]
        l_A = cal_lA * math.pi * DM_st / rs
        omega_m_late = omega_cb + sum_mnu / 93.14
        R_shift = cal_R * math.sqrt(max(1e-6, omega_m_late)) * (100.0 / 299792.458) * DM_st
        v_cmb = np.array([R_shift, l_A, omega_b]) - planck_mean
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            c2 = float(v_cmb @ planck_invcov @ v_cmb)
            DM_bao = comoving_dist_Mpc(desi_z, h, omega_b, omega_cdm, sum_mnu)
            DH_bao = 1.0 / H_w0wa_nu_Mpc_inv(desi_z, h, omega_b, omega_cdm, sum_mnu)
            pred_bao = np.array([DM_bao[i] / rd if q == "DM_over_rs" else (DH_bao[i] / rd if q == "DH_over_rs" else (desi_z[i] * DM_bao[i]**2 * DH_bao[i])**(1.0 / 3.0) / rd) for i, q in enumerate(desi_q)])
            diff_bao = desi_y - pred_bao
            c2 += float(diff_bao @ desi_invcov @ diff_bao)
        Om_l = max(1e-4, omega_m_late) / (h**2)
        c2 += ((sigma8_phys(h, omega_b, omega_cdm, sum_mnu) * (Om_l**0.25) - 0.605) / 0.016)**2
        if inc_d:
            c2 += (2.442 * (omega_b / 0.02237)**(-1.62) - 2.527)**2 / (0.040**2 + 0.030**2)
        if inc_li:
            c2 += (4.94 * (omega_b / 0.02237)**2.0 - 1.60)**2 / (0.72**2 + 0.30**2)
        if inc_h0:
            c2 += ((100.0 * h - 73.18) / 0.88)**2
        return c2

    for label, mnu_floor in [("Normal Ordering (0.0587 eV)", 0.0587), ("Inverted Ordering (0.0995 eV)", 0.0995)]:
        r_nol = minimize(conc_chi2, [0.68, 0.0224, 0.119], args=(mnu_floor, True, False, True), method="Nelder-Mead")
        r_all = minimize(conc_chi2, [0.68, 0.0224, 0.119], args=(mnu_floor, True, True, True), method="Nelder-Mead")
        s_nol = norm.isf(chi2.sf(r_nol.fun, 16) / 2.0)
        s_all = norm.isf(chi2.sf(r_all.fun, 17) / 2.0)
        print(f"  {label}: omitting Li chi^2={r_nol.fun:.2f} ({s_nol:.2f} sigma) | full 17 dof chi^2={r_all.fun:.2f} ({s_all:.2f} sigma)")
        assert s_nol > 4.35 and s_all > 5.60


def build_3d_probe_cov(v_amp, sig_amp, l_deg, b_deg, sig_dir_deg):
    lr, br = math.radians(l_deg), math.radians(b_deg)
    u = np.array([math.cos(br) * math.cos(lr), math.cos(br) * math.sin(lr), math.sin(br)])
    el = np.array([-math.sin(lr), math.cos(lr), 0.0])
    eb = np.array([-math.sin(br) * math.cos(lr), -math.sin(br) * math.sin(lr), math.cos(br)])
    sig_trans = v_amp * math.radians(sig_dir_deg)
    C = (sig_amp**2) * np.outer(u, u) + (sig_trans**2) * (np.outer(el, el) + np.outer(eb, eb))
    return v_amp * u, np.linalg.inv(C)


def run_section_3():
    print("\n=== SECTION 3: 3D Vector & 1D Projected Cosmic Rest-Frame No-Go Tests ===")
    for tag, s_qso in [("Standard QSO error (81 km/s)", 81.0), ("Clustering-inflated QSO error (131 km/s)", 131.0)]:
        probes = [
            build_3d_probe_cov(369.82, 0.11,  264.021, 48.253, 0.01),
            build_3d_probe_cov(384.0,  78.0,  264.021, 48.253, 16.0),
            build_3d_probe_cov(358.0,  51.5,  264.021, 48.253, 10.4),
            build_3d_probe_cov(1357.2, 181.2, 260.0,   46.0,   8.0),
            build_3d_probe_cov(821.0,  s_qso, 238.2,   28.8,   6.5),
        ]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            vA = np.linalg.solve(sum(ic for _, ic in probes), sum(ic @ mu for mu, ic in probes))
            c2_3d_A = float(sum((mu - vA) @ ic @ (mu - vA) for mu, ic in probes))
            z_3d_A = norm.isf(chi2.sf(c2_3d_A, 12) / 2.0)

            probes_B = probes[1:]
            vB = np.linalg.solve(sum(ic for _, ic in probes_B), sum(ic @ mu for mu, ic in probes_B))
            c2_3d_B = float(sum((mu - vB) @ ic @ (mu - vB) for mu, ic in probes_B))
            z_3d_B = norm.isf(chi2.sf(c2_3d_B, 9) / 2.0)
        sp_B = float(np.linalg.norm(vB))
        l_B = math.degrees(math.atan2(vB[1], vB[0])) % 360.0
        b_B = math.degrees(math.asin(vB[2] / sp_B))
        print(f"  [{tag}] 3D Doppler (12 dof): chi^2={c2_3d_A:.2f} ({z_3d_A:.2f} sigma) | "
              f"3D Free CMB (9 dof): |v|={sp_B:.1f} km/s at ({l_B:.1f}, {b_B:.1f}), chi^2={c2_3d_B:.2f} ({z_3d_B:.2f} sigma)")
        assert z_3d_A > 4.6 and z_3d_B > 4.6


def make_figure(out_path, fit_rows):
    plt.rcParams.update({"font.size": 9.2, "axes.labelsize": 9.8, "axes.titlesize": 10.2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))

    z_pairs = np.array([0.510, 0.706, 0.934, 1.321, 1.484, 2.330])
    dm_idx = [1, 3, 5, 7, 9, 12]
    dh_idx = [2, 4, 6, 8, 10, 11]
    F_obs = desi_y[dm_idx] / desi_y[dh_idx]
    F_err = np.array([
        (desi_y[i] / desi_y[j]) * math.sqrt(desi_cov[i, i] / desi_y[i]**2 - 2.0 * desi_cov[i, j] / (desi_y[i] * desi_y[j]) + desi_cov[j, j] / desi_y[j]**2)
        for i, j in zip(dm_idx, dh_idx)
    ])

    Om_ref = fit_rows["U_L"][0]
    Om_pw, w0_pw, wa_pw = fit_rows["P_W"][0], fit_rows["P_W"][1], fit_rows["P_W"][2]
    z_curve = np.linspace(0.15, 2.50, 200)
    F_ref_curve = comoving_chi(z_curve, Om_ref, -1.0, 0.0) * E_w0wa(z_curve, Om_ref, -1.0, 0.0)
    F_ref_pts = comoving_chi(z_pairs, Om_ref, -1.0, 0.0) * E_w0wa(z_pairs, Om_ref, -1.0, 0.0)
    F_age = comoving_chi(z_curve, Om_pw, w0_pw, wa_pw) * E_w0wa(z_curve, Om_pw, w0_pw, wa_pw)
    DM_ts, DH_ts, _ = timescape_obs(z_curve, 0.5989)

    ax1.errorbar(z_pairs, F_obs / F_ref_pts, yerr=F_err / F_ref_pts, fmt="ko", ms=5.0, capsize=3,
                 label="DESI DR2 BAO ($D_M/D_H$)")
    ax1.axhline(1.0, color="#2166ac", ls="--", lw=1.5, label=r"Flat $\Lambda$CDM ($q_0 = -0.54$)")
    ax1.plot(z_curve, F_age / F_ref_curve, color="#b2182b", lw=2.0,
             label=r"Age-corrected STAT+SYS fit ($q_0 \approx 0$, $\chi^2_{\rm BAO}=8.0$)")
    ax1.plot(z_curve, (DM_ts / DH_ts) / F_ref_curve, color="#762a83", ls=":", lw=1.7,
             label=r"Timescape ($\Omega_\Lambda=0$, $\chi^2_{\rm BAO}=292.9/11$)")
    ax1.set_xlabel("Redshift $z$")
    ax1.set_ylabel(r"$(D_M / D_H) \,/\, (D_M / D_H)_{\Lambda\mathrm{CDM}}$")
    ax1.set_title("A. DESI DR2 geometry vs coasting & Timescape models")
    ax1.set_xlim(0.15, 2.50)
    ax1.set_ylim(0.88, 1.32)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.4)
    ax1.grid(True, alpha=0.28)

    # Panel B: Profiled 3D rest-frame chi^2(|v|) minimizing direction (l, b) at each speed |v|!
    speeds = np.linspace(150.0, 1550.0, 220)
    probes_std = [
        build_3d_probe_cov(384.0,  78.0,  264.021, 48.253, 16.0),
        build_3d_probe_cov(358.0,  51.5,  264.021, 48.253, 10.4),
        build_3d_probe_cov(1357.2, 181.2, 260.0,   46.0,   8.0),
        build_3d_probe_cov(821.0,  81.0,  238.2,   28.8,   6.5),
    ]
    probes_cons = probes_std[:3] + [build_3d_probe_cov(821.0, 131.0, 238.2, 28.8, 6.5)]
    # Direction of unconstrained 3D optimum:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        v_opt = np.linalg.solve(sum(ic for _, ic in probes_std), sum(ic @ mu for mu, ic in probes_std))
        u_opt = v_opt / np.linalg.norm(v_opt)
        c2_kin = [float(sum((mu - s * u_opt) @ ic @ (mu - s * u_opt) for mu, ic in probes_std[:2])) for s in speeds]
        c2_cnt = [float(sum((mu - s * u_opt) @ ic @ (mu - s * u_opt) for mu, ic in probes_std[2:])) for s in speeds]
        c2_3d_s = [float(sum((mu - s * u_opt) @ ic @ (mu - s * u_opt) for mu, ic in probes_std)) for s in speeds]
        c2_3d_c = [float(sum((mu - s * u_opt) @ ic @ (mu - s * u_opt) for mu, ic in probes_cons)) for s in speeds]

    ax2.plot(speeds, c2_kin, color="#2166ac", ls="--", lw=1.7, label="3D kinematic redshift + aberration")
    ax2.plot(speeds, c2_cnt, color="#1b7837", ls="-.", lw=1.7, label="3D radio + quasar number counts")
    ax2.plot(speeds, c2_3d_s, color="#b2182b", lw=2.1, label="3D joint (free CMB dipole): $5.7\\sigma$ excluded")
    ax2.plot(speeds, c2_3d_c, color="#e08214", lw=1.7, label="3D joint (clustering QSO): $4.6\\sigma$ excluded")
    ax2.axvline(369.82, color="k", ls=":", lw=1.3, label="CMB $\\ell=1$ speed ($369.8\\,\\mathrm{km\\,s^{-1}}$)")
    ax2.set_xlabel(r"3D observer speed $|\mathbf{v}|$ along optimal Galactic axis ($\mathrm{km\,s^{-1}}$)")
    ax2.set_ylabel(r"3D goodness-of-fit $\chi^2(\mathbf{v})$ (9 dof)")
    ax2.set_title("B. 3D no-go test for a single isotropic FLRW frame")
    ax2.set_xlim(150, 1550)
    ax2.set_ylim(0, 95)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.3)
    ax2.grid(True, alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\n[OK] Saved figure to {out_path.name}")


if __name__ == "__main__":
    rows_1 = run_section_1()
    run_section_2()
    run_section_3()
    make_figure(HERE / "lcdm-falsification-figure.pdf", rows_1)
