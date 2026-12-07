#!/usr/bin/env python3
"""
Reproducible Figure, LaTeX Table, and Verification Suite
Phase-Aware Combinatorial Spectral Consensus (Zenodo v1.0, 2026-12-07)

Dependencies: numpy, scipy, matplotlib
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvalsh

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def punctured_hypercube_quotient_rho(m: int):
    """Exact spectral radii via symmetrized m x m tridiagonal quotient matrix."""
    off_u = np.array([math.sqrt((m - j) * (j + 1)) for j in range(1, m)], dtype=np.float64)
    off_null = np.array([math.sqrt(j * (m - j)) for j in range(1, m)], dtype=np.float64)
    T_u = np.diag(off_u, 1) + np.diag(off_u, -1)
    T_null = np.diag(off_null, 1) + np.diag(off_null, -1)
    return float(eigvalsh(T_u)[-1]), float(eigvalsh(T_null)[-1])


def build_punctured_hypercube_full(m: int):
    """Explicit (2^m - 1) x (2^m - 1) adjacency matrices for direct verification."""
    n = (1 << m) - 1
    A_u = np.zeros((n, n), dtype=np.float64)
    A_null = np.zeros((n, n), dtype=np.float64)
    sizes = np.array([bin(mask).count("1") for mask in range(1, 1 << m)], dtype=np.float64)
    for mask in range(1, 1 << m):
        u = mask - 1
        s_u = int(sizes[u])
        for bit in range(m):
            if not (mask & (1 << bit)):
                v = (mask | (1 << bit)) - 1
                w = math.sqrt(s_u / (s_u + 1.0))
                A_u[u, v] = A_u[v, u] = 1.0
                A_null[u, v] = A_null[v, u] = w
    return A_u, A_null, sizes


def verify_general_m_theorems(max_m: int = 10):
    rows = []
    for m in range(2, max_m + 1):
        rho_u, rho_null_q = punctured_hypercube_quotient_rho(m)
        eig_res = 0.0
        if m <= 8:
            A_u, A_null, sizes = build_punctured_hypercube_full(m)
            rho_u_full = float(eigvalsh(A_u)[-1])
            rho_null_full = float(eigvalsh(A_null)[-1])
            assert abs(rho_u - rho_u_full) < 1e-11
            assert abs(rho_null_q - rho_null_full) < 1e-11
            v = np.sqrt(sizes)
            eig_res = float(np.max(np.abs(A_null @ v - (m - 1) * v)))

        null_floor = (m - 1.0) / rho_u
        cat_norm_sq = (1.0 + 2.0 ** (3 - 2 * m)) / 3.0
        cat_mult = m * cat_norm_sq
        trees = 1
        for k in range(1, 2 * m - 2, 2):
            trees *= k

        rows.append({
            "m": m,
            "nodes": (1 << m) - 1,
            "edges": m * (1 << (m - 1)) - m,
            "rho_u": rho_u,
            "rho_null": rho_null_q,
            "eig_res": eig_res,
            "null_floor": null_floor,
            "headroom_pct": 100.0 * (1.0 - null_floor),
            "cat_norm_sq": cat_norm_sq,
            "cat_mult": cat_mult,
            "trees": trees,
        })
    return rows


def make_hann_window(N: int) -> np.ndarray:
    w = np.hanning(N)
    return np.outer(w, w)


def radial_grid(N: int) -> np.ndarray:
    f = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(f, f)
    return np.rint(np.hypot(kx, ky)).astype(np.int64)


def radial_psd(field: np.ndarray, window: np.ndarray, kr: np.ndarray, k_max: int = 96):
    f = (field - np.mean(field)) * window
    P2 = np.abs(np.fft.fft2(f)) ** 2
    spec = np.zeros(k_max, dtype=np.float64)
    for k in range(1, k_max + 1):
        mask = (kr == k)
        if np.any(mask):
            spec[k - 1] = float(np.mean(P2[mask]))
    s = np.sum(spec)
    prob = spec / s if s > 0 else np.full(k_max, 1.0 / k_max)
    return spec, prob


def jsd_base2(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(p, eps, None); p /= np.sum(p)
    q = np.clip(q, eps, None); q /= np.sum(q)
    m = 0.5 * (p + q)
    return max(0.0, 0.5 * float(np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def windowed_corr(u: np.ndarray, v: np.ndarray, window: np.ndarray) -> float:
    uw = (u - np.mean(u)) * window
    vw = (v - np.mean(v)) * window
    denom = float(np.linalg.norm(uw) * np.linalg.norm(vw))
    return float(np.sum(uw * vw) / denom) if denom > 1e-15 else 0.0


def band_coherence(fields, window: np.ndarray, kr: np.ndarray, k_max: int = 96):
    m = len(fields)
    FFTs = [np.fft.fft2((f - np.mean(f)) * window) for f in fields]
    P_avg = np.abs(sum(FFTs) / m) ** 2
    P_mean = sum(np.abs(F) ** 2 for F in FFTs) / m

    def ratio(lo, hi):
        mask = (kr >= lo) & (kr <= hi)
        den = float(np.sum(P_mean[mask]))
        return float(np.sum(P_avg[mask]) / den) if den > 1e-15 else 0.0

    mask_all = (kr >= 1)
    g_tot = float(np.sum(P_avg[mask_all]) / max(np.sum(P_mean[mask_all]), 1e-15))
    return g_tot, ratio(1, 8), ratio(9, 32), ratio(33, k_max)


def power_law_r2(spec: np.ndarray, k_lo: int = 4, k_hi: int = 64):
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    ys = spec[k_lo - 1 : k_hi]
    valid = ys > 0
    lx, ly = np.log(ks[valid]), np.log(ys[valid])
    slope, intercept = np.polyfit(lx, ly, 1)
    ss_res = float(np.sum((ly - (slope * lx + intercept)) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    return float(-slope), (max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0)


def shape_log_fidelity(spec_avg: np.ndarray, specs_in) -> float:
    eps = 1e-15
    la = np.log(np.clip(spec_avg, eps, None))
    lm = np.mean([np.log(np.clip(s, eps, None)) for s in specs_in], axis=0)
    rmse = float(np.sqrt(np.mean(((la - np.mean(la)) - (lm - np.mean(lm))) ** 2)))
    return math.exp(-rmse)


def score_triplet(fields, window, kr, rho_u):
    m = 3
    nodes, specs, probs = [], [], []
    for mask in range(1, 1 << m):
        idxs = [b for b in range(m) if mask & (1 << b)]
        avg = sum(fields[i] for i in idxs) / len(idxs)
        s, p = radial_psd(avg, window, kr)
        nodes.append(avg); specs.append(s); probs.append(p)

    A_mag = np.zeros((7, 7), dtype=np.float64)
    A_coh = np.zeros((7, 7), dtype=np.float64)
    for mask in range(1, 1 << m):
        u = mask - 1
        for bit in range(m):
            if not (mask & (1 << bit)):
                v = (mask | (1 << bit)) - 1
                w_mag = math.exp(-math.sqrt(jsd_base2(probs[u], probs[v])))
                w_coh = max(0.0, windowed_corr(nodes[u], nodes[v], window)) * w_mag
                A_mag[u, v] = A_mag[v, u] = w_mag
                A_coh[u, v] = A_coh[v, u] = w_coh

    r_pf_mag = float(eigvalsh(A_mag)[-1]) / rho_u
    r_pf_coh = float(eigvalsh(A_coh)[-1]) / rho_u
    floor = (m - 1.0) / rho_u
    r_pf_exc = max(0.0, (r_pf_coh - floor) / (1.0 - floor))
    g_tot, g_low, g_mid, g_high = band_coherence(fields, window, kr)
    g_exc = max(0.0, (g_tot - 1.0 / m) / (1.0 - 1.0 / m))
    s_fid = shape_log_fidelity(specs[-1], [specs[0], specs[1], specs[3]])
    _, r2 = power_law_r2(specs[-1])

    return {
        "orig": 25.0 * (r_pf_mag + g_tot + s_fid + r2),
        "rem": 100.0 * g_exc * ((r_pf_exc * s_fid * r2) ** (1.0 / 3.0)),
        "r_pf_mag": r_pf_mag,
        "r_pf_exc": r_pf_exc,
        "gamma_tot": g_tot,
        "gamma_low": g_low,
        "gamma_mid": g_mid,
        "gamma_high": g_high,
    }


def generate_2d_fbm(N: int, H: float, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    amp = k ** (-(H + 1.0))
    amp[0, 0] = 0.0
    spec = amp * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(N, N)))
    fld = np.real(np.fft.ifft2(spec))
    fld -= np.mean(fld)
    return fld / max(np.std(fld), 1e-15)


def radial_phantom(N: int, R0: float, a: float, rng: np.random.Generator,
                   skin_amp: float = 0.25, center=(0.0, 0.0), scale: float = 1.0) -> np.ndarray:
    xs = np.linspace(-10.0, 10.0, N, endpoint=False)
    X, Y = np.meshgrid(xs - center[0], xs - center[1])
    rho = 1.0 / (1.0 + np.exp((np.hypot(X, Y) - R0) / a))
    skin = 4.0 * rho * (1.0 - rho)
    return scale * (rho + skin_amp * skin * generate_2d_fbm(N, 0.55, rng))


def ft_phase_rand(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mag = np.abs(np.fft.fft2(img))
    ph = np.angle(np.fft.fft2(rng.standard_normal(img.shape)))
    out = np.real(np.fft.ifft2(mag * np.exp(1j * ph)))
    return (out - np.mean(out)) / max(np.std(out), 1e-15) * np.std(img) + np.mean(img)


def iaaft_2d(img: np.ndarray, rng: np.random.Generator, n_iter: int = 35) -> np.ndarray:
    target_mag = np.abs(np.fft.fft2(img))
    sorted_vals = np.sort(img.ravel())
    x = rng.permutation(img.ravel()).reshape(img.shape)
    for _ in range(n_iter):
        y = np.real(np.fft.ifft2(target_mag * np.exp(1j * np.angle(np.fft.fft2(x)))))
        x_flat = np.empty_like(sorted_vals)
        x_flat[np.argsort(y.ravel())] = sorted_vals
        x = x_flat.reshape(img.shape)
    return x


def run_256_benchmark(N: int = 256, n_trials: int = 8, seed: int = 20261207):
    rng = np.random.default_rng(seed)
    window = make_hann_window(N)
    kr = radial_grid(N)
    rho_u = math.sqrt(7.0)

    pb_R0, pb_a = 6.6409, 0.5283
    ca_R0, ca_a = 3.7930, 0.4534
    o_R0, o_a = 2.5000, 0.4634

    scenarios = [
        ("Coherent 3x Phantom", "coh"),
        ("Radius-Aligned Norm", "norm"),
        ("Shuffled-Center Reg.", "shuf"),
        ("Multi-Scale Mismatch", "mis"),
        ("NIST SANS Signed SLD", "sans"),
        ("FT Phase-Rand Null", "ft"),
        ("2D IAAFT Surrogate", "iaaft"),
        ("Isotropic 2D fBm GRF", "grf"),
    ]

    results = []
    for label, key in scenarios:
        trials = []
        for _ in range(n_trials):
            if key == "coh":
                flds = [radial_phantom(N, pb_R0, pb_a, rng) for _ in range(3)]
            elif key == "norm":
                flds = [
                    radial_phantom(N, 5.0, 5.0 * (o_a / o_R0), rng),
                    radial_phantom(N, 5.0, 5.0 * (ca_a / ca_R0), rng),
                    radial_phantom(N, 5.0, 5.0 * (pb_a / pb_R0), rng),
                ]
            elif key == "shuf":
                cs = [(rng.uniform(-4.5, 4.5), rng.uniform(-4.5, 4.5)) for _ in range(3)]
                flds = [radial_phantom(N, pb_R0, pb_a, rng, center=c) for c in cs]
            elif key == "mis":
                flds = [
                    radial_phantom(N, o_R0, o_a, rng),
                    radial_phantom(N, ca_R0, ca_a, rng),
                    radial_phantom(N, pb_R0, pb_a, rng),
                ]
            elif key == "sans":
                flds = [radial_phantom(N, 4.5, 0.45, rng, skin_amp=0.35, scale=s)
                        for s in (9.414, 8.024, -1.949)]
            elif key == "ft":
                base = [radial_phantom(N, pb_R0, pb_a, rng) for _ in range(3)]
                flds = [ft_phase_rand(b, rng) for b in base]
            elif key == "iaaft":
                base = [radial_phantom(N, pb_R0, pb_a, rng) for _ in range(3)]
                flds = [iaaft_2d(b, rng, n_iter=35) for b in base]
            else:
                flds = [generate_2d_fbm(N, 0.55, rng) for _ in range(3)]
            trials.append(score_triplet(flds, window, kr, rho_u))

        row = {"scenario": label, "key": key}
        for k in trials[0]:
            vals = [t[k] for t in trials]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals, ddof=1))
        results.append(row)
    return results


def run_nist_signed_contrast(N: int = 128, n_trials: int = 20, seed: int = 20261208):
    """4-element NIST NCNR b_coh (Fe, Cr, Ni, Ti) cross-spectral Guinier vs Porod study."""
    rng = np.random.default_rng(seed)
    elements = ["Fe", "Cr", "Ni", "Ti"]
    b_coh = np.array([9.450, 3.635, 10.300, -3.438], dtype=np.float64)
    window = make_hann_window(N)
    kr = radial_grid(N)

    xs = np.linspace(-1.0, 1.0, N, endpoint=False)
    X, Y = np.meshgrid(xs, xs)
    morph = 1.0 / (1.0 + np.exp((np.hypot(X, Y) - 0.35) / 0.06))
    morph = (morph - np.mean(morph)) / np.std(morph)

    def cross_coh(Fi, Fj, mask):
        num = np.real(Fi[mask] * np.conj(Fj[mask]))
        den = np.maximum(np.abs(Fi[mask]) * np.abs(Fj[mask]), 1e-15)
        return float(np.mean(num / den))

    m_all = (kr >= 1) & (kr <= 60)
    m_low = (kr >= 1) & (kr <= 8)
    m_high = (kr >= 24) & (kr <= 60)

    W_all = np.zeros((4, 4), dtype=np.float64)
    W_low = np.zeros((4, 4), dtype=np.float64)
    W_high = np.zeros((4, 4), dtype=np.float64)
    null_means = []

    for _ in range(n_trials):
        FFTs, NFFTs = [], []
        for b in b_coh:
            noise = rng.standard_normal((N, N)) * 4.5
            sig = b * morph + noise
            sig_n = ft_phase_rand(sig, rng)
            FFTs.append(np.fft.fft2((sig - np.mean(sig)) * window))
            NFFTs.append(np.fft.fft2((sig_n - np.mean(sig_n)) * window))

        n_off = []
        for i in range(4):
            for j in range(4):
                if i == j:
                    W_all[i, j] += 1.0; W_low[i, j] += 1.0; W_high[i, j] += 1.0
                else:
                    W_all[i, j] += cross_coh(FFTs[i], FFTs[j], m_all)
                    W_low[i, j] += cross_coh(FFTs[i], FFTs[j], m_low)
                    W_high[i, j] += cross_coh(FFTs[i], FFTs[j], m_high)
                    if i < j:
                        n_off.append(cross_coh(NFFTs[i], NFFTs[j], m_all))
        null_means.append(float(np.mean(n_off)))

    W_all /= n_trials; W_low /= n_trials; W_high /= n_trials
    off_mask = ~np.eye(4, dtype=bool)
    obs_mean = float(np.mean(W_all[off_mask]))
    null_mean = float(np.mean(null_means))

    return {
        "elements": elements,
        "b_coh_fm": b_coh.tolist(),
        "W_all": W_all.tolist(),
        "W_low": W_low.tolist(),
        "W_high": W_high.tolist(),
        "observed_mean_offdiag": obs_mean,
        "null_mean_offdiag": null_mean,
        "chance_corrected_excess": obs_mean - null_mean,
    }


def run_simplex_sweep(N: int = 256, seed: int = 20261209):
    """28-node barycentric 2-simplex sweep on heterogeneous-roughness triplet."""
    rng = np.random.default_rng(seed)
    window = make_hann_window(N)
    kr = radial_grid(N)

    f1 = radial_phantom(N, 6.6409, 0.5283, rng, skin_amp=0.25)
    f2 = radial_phantom(N, 6.6409, 0.5283, rng, skin_amp=0.70)
    f3 = radial_phantom(N, 6.6409, 0.5283, rng, skin_amp=0.35)
    fields = [f1, f2, f3]
    in_specs = [radial_psd(f, window, kr)[0] for f in fields]
    FFTs = [np.fft.fft2((f - np.mean(f)) * window) for f in fields]
    P_in = [np.abs(F) ** 2 for F in FFTs]
    mask_all = (kr >= 1)

    pts = []
    for a in range(7):
        for b in range(7 - a):
            c = 6 - a - b
            w = (a / 6.0, b / 6.0, c / 6.0)
            comb = w[0] * f1 + w[1] * f2 + w[2] * f3
            s_comb, _ = radial_psd(comb, window, kr)
            fid = shape_log_fidelity(s_comb, in_specs)
            F_c = w[0] * FFTs[0] + w[1] * FFTs[1] + w[2] * FFTs[2]
            denom = sum(w[i] * float(np.sum(P_in[i][mask_all])) for i in range(3))
            coh = float(np.sum((np.abs(F_c) ** 2)[mask_all]) / max(denom, 1e-15))
            pts.append({"w": w, "fid": fid, "coh": coh})
    return pts


def save_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1_general_m(theorems, out_dir: Path):
    ms = [r["m"] for r in theorems]
    floors = [r["null_floor"] for r in theorems]
    mults = [r["cat_mult"] for r in theorems]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))

    ax1.plot(ms, floors, "o-", color="#1f4e79", lw=2, ms=5.5, label=r"Null Floor $(m-1)/\rho(H_m)$")
    ax1.fill_between(ms, floors, 1.0, color="#d9e8f5", alpha=0.65, label="Uncalibrated Headroom")
    ax1.axhline(1.0, color="gray", ls="--", lw=1)
    ax1.set_title("(a) Punctured-Hypercube Null Floor Scaling")
    ax1.set_xlabel("Number of Inputs $m$")
    ax1.set_ylabel(r"Normalized Spectral Radius $R_{\mathrm{PF,null}}$")
    ax1.set_ylim(0.65, 1.03)
    ax1.set_xticks(ms)
    ax1.legend(loc="lower right", frameon=False)
    ax1.annotate(f"m=10: {floors[-1]:.3f}\n(9.9% headroom)", xy=(10, floors[-1]),
                 xytext=(6.4, 0.77), arrowprops=dict(arrowstyle="->", color="#1f4e79"), fontsize=8.5)

    ax2.plot(ms, mults, "s-", color="#b22222", lw=2, ms=5.5, label=r"Caterpillar Tree $m(1+2^{3-2m})/3$")
    ax2.axhline(1.0, color="#2e7d32", ls="--", lw=1.4, label="Uniform Barycentric Floor (1.0x)")
    ax2.set_title("(b) Sequential-Tree Incoherent Noise Penalty")
    ax2.set_xlabel("Number of Inputs $m$")
    ax2.set_ylabel("Variance Multiplier vs. Uniform $1/m$")
    ax2.set_xticks(ms)
    ax2.set_ylim(0.85, 3.72)
    ax2.legend(loc="upper left", frameon=False)
    offsets = {3: (-0.45, 0.20), 6: (-0.80, 0.20), 10: (-1.35, 0.12)}
    for m_hl in (3, 6, 10):
        val = [r["cat_mult"] for r in theorems if r["m"] == m_hl][0]
        dx, dy = offsets[m_hl]
        ax2.annotate(f"{val:.3f}x", xy=(m_hl, val), xytext=(m_hl + dx, val + dy), fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_general_m_scaling")


def plot_fig2_scoreboard(bench, out_dir: Path):
    labels = [r["scenario"] for r in bench][::-1]
    orig = [r["orig_mean"] for r in bench][::-1]
    rem = [r["rem_mean"] for r in bench][::-1]
    rem_sd = [r["rem_std"] for r in bench][::-1]
    keys = [r["key"] for r in bench][::-1]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.4))

    colors = []
    for k in keys:
        if k in ("coh", "norm"):
            colors.append("#1b6ca8")
        elif k in ("shuf", "mis", "sans"):
            colors.append("#d97706")
        else:
            colors.append("#b91c1c")

    ax.barh(y + h / 2, orig, height=h, color="#cbd5e1", edgecolor="#64748b", lw=0.6,
            label="Original Magnitude-Only Score (/100)")
    ax.barh(y - h / 2, rem, height=h, xerr=rem_sd, capsize=2.5, color=colors,
            edgecolor="#1e293b", lw=0.6, label="Remediated Phase-Aware Score (/100)")

    for i, (o, r, sd) in enumerate(zip(orig, rem, rem_sd)):
        ax.text(o + 1.0, i + h / 2, f"{o:.1f}", va="center", fontsize=8, color="#475569")
        ax.text(r + sd + 1.4, i - h / 2, f"{r:.2f}", va="center", fontsize=8, fontweight="bold", color="#0f172a")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 109)
    ax.set_xlabel("Composite Consensus Score (0–100)")
    ax.set_title("256×256 Monte Carlo Audit: Remediated Phase-Aware vs. Original Magnitude-Only Score", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_remediated_scoreboard")


def plot_fig3_nist_sans(sans_res, out_dir: Path):
    els = sans_res["elements"]
    b_vals = sans_res["b_coh_fm"]
    W_low = np.array(sans_res["W_low"])
    W_high = np.array(sans_res["W_high"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    mat = W_low.copy()
    np.fill_diagonal(mat, 0.0)
    vmax = max(0.25, float(np.nanmax(np.abs(mat))))
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
    tick_lbls = [f"{e}\n({b:+.2f} fm)" for e, b in zip(els, b_vals)]
    ax1.set_xticklabels(tick_lbls, fontsize=8)
    ax1.set_yticklabels(tick_lbls, fontsize=8)
    ax1.set_title("(a) Guinier-Band ($k \\in [1,8]$) Signed Coherence")
    for i in range(4):
        for j in range(4):
            txt = "—" if i == j else f"{W_low[i, j]:+.3f}"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                     color="white" if (i != j and abs(W_low[i, j]) > 0.55 * vmax) else "black")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    pairs = [("Fe–Ni", 0, 2), ("Fe–Cr", 0, 1), ("Cr–Ni", 1, 2),
             ("Fe–Ti", 0, 3), ("Cr–Ti", 1, 3), ("Ni–Ti", 2, 3)]
    x = np.arange(len(pairs))
    low_v = [W_low[i, j] for _, i, j in pairs]
    high_v = [W_high[i, j] for _, i, j in pairs]
    w = 0.36
    ax2.bar(x - w / 2, low_v, width=w, color=["#1b6ca8" if v >= 0 else "#b91c1c" for v in low_v],
            label="Guinier Low-$k$ ($k \\in [1,8]$)")
    ax2.bar(x + w / 2, high_v, width=w, color="#94a3b8", label="Porod High-$k$ ($k \\in [24,60]$)")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pairs])
    ax2.set_ylabel("Mean Real Normalized Cross-Spectrum")
    ax2.set_title("(b) Scale Separation of Ti Contrast Inversion")
    ax2.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_nist_sans_contrast")


def plot_fig4_simplex(pts, out_dir: Path):
    xs, ys, fids, cohs = [], [], [], []
    for p in pts:
        w1, w2, w3 = p["w"]
        xs.append(w2 + 0.5 * w3)
        ys.append((math.sqrt(3.0) / 2.0) * w3)
        fids.append(p["fid"])
        cohs.append(p["coh"])

    xs, ys, fids, cohs = map(np.array, (xs, ys, fids, cohs))
    best_idx = int(np.argmax(fids))
    unif_idx = [i for i, p in enumerate(pts) if p["w"] == (2/6, 2/6, 2/6)][0]

    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    tri_x = [0.0, 1.0, 0.5, 0.0]
    tri_y = [0.0, 0.0, math.sqrt(3.0) / 2.0, 0.0]
    ax.plot(tri_x, tri_y, color="#334155", lw=1.2, zorder=1)

    sc = ax.scatter(xs, ys, c=fids, cmap="viridis", s=180, edgecolors="white", lw=0.8, zorder=3)
    ax.scatter([xs[unif_idx]], [ys[unif_idx]], s=240, facecolors="none", edgecolors="#dc2626",
               lw=2.0, zorder=4, label=f"Uniform (1/3,1/3,1/3): {fids[unif_idx]:.4f}")
    ax.scatter([xs[best_idx]], [ys[best_idx]], s=260, marker="*", color="#facc15",
               edgecolors="#0f172a", lw=1.0, zorder=5,
               label=f"Simplex Opt {tuple(round(v*6) for v in pts[best_idx]['w'])}/6: {fids[best_idx]:.4f}")

    ax.text(-0.04, -0.05, r"$I_1$ ($\sigma=0.25$)", ha="left", fontsize=9)
    ax.text(1.04, -0.05, r"$I_2$ ($\sigma=0.70$, rough)", ha="right", fontsize=9)
    ax.text(0.50, math.sqrt(3.0) / 2.0 + 0.04, r"$I_3$ ($\sigma=0.35$)", ha="center", fontsize=9)

    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.10, 0.98)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("28-Node Barycentric 2-Simplex Sweep: Shape-Aligned Log-Spectral Fidelity")
    cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label(r"$S_{\mathrm{FID,shape}}(w)$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_simplex_landscape")


def write_latex_tables(theorems, bench, sans_res, out_dir: Path):
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Exact general-$m$ punctured-hypercube null floor and caterpillar sequential-tree variance penalty ($m=2,\dots,10$).}",
        r"\label{tab:general_m}",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$m$ & $|V(H_m)|$ & $\rho(A_u)$ & $\rho(A_{\mathrm{null}})$ & Null Floor & Cat.\ Mult. & $(2m-3)!!$ \\",
        r"\midrule",
    ]
    for r in theorems:
        lines.append(
            f"{r['m']} & {r['nodes']} & {r['rho_u']:.4f} & {r['rho_null']:.1f} & "
            f"{r['null_floor']:.4f} & {r['cat_mult']:.3f}$\\times$ & {r['trees']:,} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table_theorems.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Paired $256\times 256$ Monte Carlo audit (8 trials per scenario, seed \texttt{20261207}): original magnitude-only score versus remediated phase-aware, chance-corrected score. Zero-clipping $\max(0,\cdot)$ causes right-skewed finite-sample SDs on near-zero null controls.}",
        r"\label{tab:scoreboard}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Scenario & Orig.\ (/100) & Rem.\ (/100) & $R_{\mathrm{PF,coh}}^{\mathrm{exc}}$ & $\Gamma_{\mathrm{tot}}$ & $\Gamma_{\mathrm{low}}/\Gamma_{\mathrm{high}}$ \\",
        r"\midrule",
    ]
    for r in bench:
        lines.append(
            f"{r['scenario']} & {r['orig_mean']:.2f} & "
            f"\\textbf{{{r['rem_mean']:.2f}}} $\\pm$ {r['rem_std']:.2f} & "
            f"{r['r_pf_exc_mean']:.3f} & {r['gamma_tot_mean']:.3f} & "
            f"{r['gamma_low_mean']:.3f} / {r['gamma_high_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table_scoreboard.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    W_low = sans_res["W_low"]
    W_high = sans_res["W_high"]
    W_all = sans_res["W_all"]
    pairs = [("Fe--Ni (same sign)", 0, 2), ("Fe--Cr (same sign)", 0, 1), ("Cr--Ni (same sign)", 1, 2),
             ("Fe--Ti (sign flip)", 0, 3), ("Cr--Ti (sign flip)", 1, 3), ("Ni--Ti (sign flip)", 2, 3)]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Phase-aware cross-spectral coherence across NIST NCNR $b_{\mathrm{coh}}$ contrasts (Fe $+9.45$, Cr $+3.635$, Ni $+10.30$, Ti $-3.438$ fm; 20 Monte Carlo trials, seed \texttt{20261208}).}",
        r"\label{tab:nist_sans}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Contrast Pair & Global $\mathrm{Re}\,\langle\hat{C}\rangle$ & Guinier ($k\in[1,8]$) & Porod ($k\in[24,60]$) \\",
        r"\midrule",
    ]
    for lbl, i, j in pairs:
        lines.append(f"{lbl} & {W_all[i][j]:+.4f} & {W_low[i][j]:+.4f} & {W_high[i][j]:+.4f} \\\\")
    lines += [
        r"\midrule",
        f"Chance-corrected excess vs.\\ null & \\multicolumn{{3}}{{c}}{{{sans_res['chance_corrected_excess']:+.4f} (null mean {sans_res['null_mean_offdiag']:+.4f})}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (out_dir / "table_nist_sans.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    out_dir = Path("paper_assets")
    out_dir.mkdir(exist_ok=True)

    theorems = verify_general_m_theorems(10)
    bench = run_256_benchmark(N=256, n_trials=8, seed=20261207)
    sans_res = run_nist_signed_contrast(N=128, n_trials=20, seed=20261208)
    simplex_pts = run_simplex_sweep(N=256, seed=20261209)

    (out_dir / "theorem_verification.json").write_text(json.dumps(theorems, indent=2), encoding="utf-8")
    (out_dir / "benchmark_summary.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (out_dir / "nist_sans_summary.json").write_text(json.dumps(sans_res, indent=2), encoding="utf-8")
    (out_dir / "simplex_sweep.json").write_text(json.dumps(simplex_pts, indent=2), encoding="utf-8")

    with open(out_dir / "benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bench[0].keys()))
        w.writeheader()
        w.writerows(bench)

    plot_fig1_general_m(theorems, out_dir)
    plot_fig2_scoreboard(bench, out_dir)
    plot_fig3_nist_sans(sans_res, out_dir)
    plot_fig4_simplex(simplex_pts, out_dir)
    write_latex_tables(theorems, bench, sans_res, out_dir)

    print("generate_paper_assets.py complete.")


if __name__ == "__main__":
    main()
