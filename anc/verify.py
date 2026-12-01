#!/usr/bin/env python3
"""Pure Python standard-library exact 3D linear-algebra check for lcdm-falsification."""
import math

def mat3_inv(A):
    det = (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )
    return [
        [
            (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det,
            (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det,
            (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det,
        ],
        [
            (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det,
            (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det,
            (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det,
        ],
        [
            (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det,
            (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det,
            (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det,
        ],
    ]

def probe_3d(v_amp, sig_amp, l_deg, b_deg, sig_dir_deg):
    lr, br = math.radians(l_deg), math.radians(b_deg)
    u = [math.cos(br) * math.cos(lr), math.cos(br) * math.sin(lr), math.sin(br)]
    el = [-math.sin(lr), math.cos(lr), 0.0]
    eb = [-math.sin(br) * math.cos(lr), -math.sin(br) * math.sin(lr), math.cos(br)]
    st = v_amp * math.radians(sig_dir_deg)
    C = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            C[i][j] = (sig_amp ** 2) * u[i] * u[j] + (st ** 2) * (el[i] * el[j] + eb[i] * eb[j])
    return [v_amp * x for x in u], mat3_inv(C)

probes = [
    probe_3d(369.82, 0.11,  264.021, 48.253, 0.01),
    probe_3d(384.0,  78.0,  264.021, 48.253, 16.0),
    probe_3d(358.0,  51.5,  264.021, 48.253, 10.4),
    probe_3d(1357.2, 181.2, 260.0,   46.0,   8.0),
    probe_3d(821.0,  81.0,  238.2,   28.8,   6.5),
]

def min_chi2(plist):
    S = [[sum(ic[i][j] for _, ic in plist) for j in range(3)] for i in range(3)]
    rhs = [sum(sum(ic[i][j] * mu[j] for j in range(3)) for mu, ic in plist) for i in range(3)]
    Sinv = mat3_inv(S)
    v = [sum(Sinv[i][j] * rhs[j] for j in range(3)) for i in range(3)]
    c2 = 0.0
    for mu, ic in plist:
        d = [mu[i] - v[i] for i in range(3)]
        c2 += sum(d[i] * ic[i][j] * d[j] for i in range(3) for j in range(3))
    return c2, math.sqrt(sum(x * x for x in v))

c2_dop, _ = min_chi2(probes)
c2_free, v_free = min_chi2(probes[1:])
assert abs(c2_dop - 70.43) < 0.05 and abs(c2_free - 54.31) < 0.05 and abs(v_free - 499.1) < 0.2
print(f"[OK] lcdm-falsification stdlib 3D quadratic-form check passed: chi2_Doppler={c2_dop:.2f}, chi2_FreeCMB={c2_free:.2f} (|v|={v_free:.1f} km/s).")
