#!/usr/bin/env python3
"""
Frontier Extension: Signed Spectral Balance on H_m & Cross-Polytope Parseval Fusion
Verifies Theorem 4 (3-Eigenvalue Frustration Decomposition) & Theorem 5 (Cross-Polytope Operator)
Dependencies: numpy, scipy, matplotlib
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh, eigvalsh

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


def make_hann(N: int) -> np.ndarray:
    w = np.hanning(N)
    return np.outer(w, w)


def radial_grid(N: int) -> np.ndarray:
    f = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(f, f)
    return np.rint(np.hypot(kx, ky)).astype(np.int64)


def radial_psd(field: np.ndarray, window: np.ndarray, kr: np.ndarray, k_max: int = 96):
    P2 = np.abs(np.fft.fft2((field - np.mean(field)) * window)) ** 2
    spec = np.zeros(k_max, dtype=np.float64)
    for k in range(1, k_max + 1):
        mask = (kr == k)
        if np.any(mask):
            spec[k - 1] = float(np.mean(P2[mask]))
    s = np.sum(spec)
    return spec, (spec / s if s > 0 else np.full(k_max, 1.0 / k_max))


def jsd2(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(p, eps, None); p /= np.sum(p)
    q = np.clip(q, eps, None); q /= np.sum(q)
    m = 0.5 * (p + q)
    return max(0.0, 0.5 * float(np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def corr_windowed(u: np.ndarray, v: np.ndarray, window: np.ndarray) -> float:
    uw = (u - np.mean(u)) * window
    vw = (v - np.mean(v)) * window
    den = float(np.linalg.norm(uw) * np.linalg.norm(vw))
    return float(np.sum(uw * vw) / den) if den > 1e-15 else 0.0


def corr_band_fft(Fu: np.ndarray, Fv: np.ndarray, mask: np.ndarray) -> float:
    num = float(np.sum(np.real(Fu[mask] * np.conj(Fv[mask]))))
    den = math.sqrt(float(np.sum(np.abs(Fu[mask]) ** 2)) * float(np.sum(np.abs(Fv[mask]) ** 2)))
    return num / den if den > 1e-15 else 0.0


def rho_unweighted_Hm(m: int) -> float:
    off = np.array([math.sqrt((m - j) * (j + 1)) for j in range(1, m)], dtype=np.float64)
    return float(eigvalsh(np.diag(off, 1) + np.diag(off, -1))[-1])


def signed_hasse_analysis(fields, window: np.ndarray, kr: np.ndarray, band_mask=None):
    """Compute (|W|, W_signed, W_+) spectral triple + blind singleton polarity recovery."""
    m = len(fields)
    n = (1 << m) - 1
    rho_u = rho_unweighted_Hm(m)
    null_floor = (m - 1.0) / rho_u

    nodes, FFTs, probs = [], [], []
    for mask in range(1, 1 << m):
        idxs = [b for b in range(m) if mask & (1 << b)]
        avg = sum(fields[i] for i in idxs) / len(idxs)
        nodes.append(avg)
        FFTs.append(np.fft.fft2((avg - np.mean(avg)) * window))
        if band_mask is None:
            _, p = radial_psd(avg, window, kr)
            probs.append(p)

    W_sig = np.zeros((n, n), dtype=np.float64)
    W_abs = np.zeros((n, n), dtype=np.float64)
    W_pos = np.zeros((n, n), dtype=np.float64)

    for mask in range(1, 1 << m):
        u = mask - 1
        for bit in range(m):
            if not (mask & (1 << bit)):
                v = (mask | (1 << bit)) - 1
                if band_mask is None:
                    rho_uv = corr_windowed(nodes[u], nodes[v], window)
                    w_mag = math.exp(-math.sqrt(jsd2(probs[u], probs[v])))
                else:
                    rho_uv = corr_band_fft(FFTs[u], FFTs[v], band_mask)
                    w_mag = 1.0
                W_sig[u, v] = W_sig[v, u] = rho_uv * w_mag
                W_abs[u, v] = W_abs[v, u] = abs(rho_uv) * w_mag
                W_pos[u, v] = W_pos[v, u] = max(0.0, rho_uv) * w_mag

    evals_abs = eigvalsh(W_abs)
    evals_sig, evecs_sig = eigh(W_sig)
    evals_pos = eigvalsh(W_pos)

    lam_abs = float(evals_abs[-1])
    lam_sig = float(evals_sig[-1])
    lam_pos = float(evals_pos[-1])

    r_abs = lam_abs / rho_u
    r_abs_exc = max(0.0, (r_abs - null_floor) / (1.0 - null_floor))
    delta_frust = max(0.0, (lam_abs - lam_sig) / rho_u)
    delta_inv = max(0.0, (lam_abs - lam_pos) / rho_u)

    u_max = evecs_sig[:, -1]
    singleton_vals = np.array([u_max[(1 << i) - 1] for i in range(m)], dtype=np.float64)
    anchor = 1.0 if singleton_vals[0] >= 0 else -1.0
    sigma_hat = [1 if (anchor * v) >= 0 else -1 for v in singleton_vals]

    return {
        "R_abs": r_abs,
        "R_abs_exc": r_abs_exc,
        "R_sig": lam_sig / rho_u,
        "R_pos": lam_pos / rho_u,
        "delta_frust": delta_frust,
        "delta_inv": delta_inv,
        "sigma_hat": sigma_hat,
    }


def verify_exact_algebraic_witness():
    rho_u = math.sqrt(7.0)

    def eval_vec_triplet(vecs):
        nodes = []
        for mask in range(1, 8):
            idxs = [b for b in range(3) if mask & (1 << b)]
            nodes.append(sum(vecs[i] for i in idxs) / len(idxs))
        W_sig = np.zeros((7, 7)); W_abs = np.zeros((7, 7)); W_pos = np.zeros((7, 7))
        for mask in range(1, 8):
            u = mask - 1
            for bit in range(3):
                if not (mask & (1 << bit)):
                    v = (mask | (1 << bit)) - 1
                    den = np.linalg.norm(nodes[u]) * np.linalg.norm(nodes[v])
                    r = float(np.dot(nodes[u], nodes[v]) / den) if den > 1e-15 else 0.0
                    W_sig[u, v] = W_sig[v, u] = r
                    W_abs[u, v] = W_abs[v, u] = abs(r)
                    W_pos[u, v] = W_pos[v, u] = max(0.0, r)
        l_abs = float(eigvalsh(W_abs)[-1])
        l_sig, ev = eigh(W_sig)
        l_pos = float(eigvalsh(W_pos)[-1])
        u_max = ev[:, -1]
        s_hat = [1 if u_max[(1 << i) - 1] * (1 if u_max[0] >= 0 else -1) >= 0 else -1 for i in range(3)]
        return {
            "delta_frust": round((l_abs - float(l_sig[-1])) / rho_u, 12),
            "delta_inv": round((l_abs - l_pos) / rho_u, 6),
            "sigma_hat": s_hat,
        }

    rank1 = eval_vec_triplet([np.array([9.414, 0.0]), np.array([8.024, 0.0]), np.array([-1.949, 0.0])])
    rank1_null = eval_vec_triplet([np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([1.0, 0.0])])
    rank2 = eval_vec_triplet([np.array([1.0, 0.0]), np.array([-0.6, 0.8]), np.array([-0.6, -0.8])])
    return {"rank1_sans": rank1, "rank1_exact_null_subset": rank1_null, "rank2_frustrated": rank2}


def gen_fbm(N: int, H: float, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky); k[0, 0] = 1.0
    amp = k ** (-(H + 1.0)); amp[0, 0] = 0.0
    fld = np.real(np.fft.ifft2(amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (N, N)))))
    fld -= np.mean(fld)
    return fld / max(np.std(fld), 1e-15)


def disk_field(N: int, R0: float, a: float, center=(0.0, 0.0)) -> np.ndarray:
    xs = np.linspace(-10.0, 10.0, N, endpoint=False)
    X, Y = np.meshgrid(xs - center[0], xs - center[1])
    rho = 1.0 / (1.0 + np.exp((np.hypot(X, Y) - R0) / a))
    rho -= np.mean(rho)
    return rho / max(np.std(rho), 1e-15)


def iaaft_2d(img: np.ndarray, rng: np.random.Generator, n_iter: int = 30) -> np.ndarray:
    target_mag = np.abs(np.fft.fft2(img))
    sorted_vals = np.sort(img.ravel())
    x = rng.permutation(img.ravel()).reshape(img.shape)
    for _ in range(n_iter):
        y = np.real(np.fft.ifft2(target_mag * np.exp(1j * np.angle(np.fft.fft2(x)))))
        xf = np.empty_like(sorted_vals)
        xf[np.argsort(y.ravel())] = sorted_vals
        x = xf.reshape(img.shape)
    return x


def cross_polytope_fusion_test(fields, true_geom: np.ndarray, window: np.ndarray, kr: np.ndarray,
                               k_max: int = 96, frust_thresh: float = 0.015):
    m = len(fields)
    FFTs = [np.fft.fft2((f - np.mean(f)) * window) for f in fields]
    F_true = np.fft.fft2((true_geom - np.mean(true_geom)) * window)

    guinier = (kr >= 1) & (kr <= 8)
    g_res = signed_hasse_analysis(fields, window, kr, band_mask=guinier)
    sigma_g = np.array(g_res["sigma_hat"], dtype=np.float64)

    F_naive = sum(FFTs) / m
    F_sign = sum(sigma_g[i] * FFTs[i] for i in range(m)) / m
    F_opt = np.zeros_like(FFTs[0])
    frust_curve, inv_curve = [], []

    for k in range(1, k_max + 1):
        mask = (kr == k)
        if not np.any(mask):
            continue
        shell_res = signed_hasse_analysis(fields, window, kr, band_mask=mask)
        frust_curve.append(shell_res["delta_frust"])
        inv_curve.append(shell_res["delta_inv"])

        S = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                val = float(np.mean(np.real(FFTs[i][mask] * np.conj(FFTs[j][mask]))))
                S[i, j] = S[j, i] = val
        _, vecs = eigh(S)
        w = vecs[:, -1]
        if w[0] < 0:
            w = -w
        w = w / max(np.sum(np.abs(w)), 1e-15)
        F_opt[mask] = sum(w[i] * FFTs[i][mask] for i in range(m))

    def low_k_corr(F_est):
        return abs(corr_band_fft(F_est, F_true, guinier))

    def low_k_power_ratio(F_est):
        p_est = float(np.sum(np.abs(F_est[guinier]) ** 2))
        p_in = sum(float(np.sum(np.abs(F[guinier]) ** 2)) for F in FFTs) / m
        return p_est / max(p_in, 1e-15)

    return {
        "sigma_hat_guinier": g_res["sigma_hat"],
        "guinier_delta_frust": g_res["delta_frust"],
        "guinier_delta_inv": g_res["delta_inv"],
        "naive_lowk_corr": low_k_corr(F_naive),
        "sign_lowk_corr": low_k_corr(F_sign),
        "opt_lowk_corr": low_k_corr(F_opt),
        "naive_lowk_power_ratio": low_k_power_ratio(F_naive),
        "sign_lowk_power_ratio": low_k_power_ratio(F_sign),
        "opt_lowk_power_ratio": low_k_power_ratio(F_opt),
        "frust_curve": frust_curve,
        "inv_curve": inv_curve,
        "flagged_frustrated_shells": int(sum(1 for v in frust_curve[:32] if v > frust_thresh)),
    }


def run_frontier_suite(N: int = 256, n_trials: int = 8, seed: int = 20261207):
    rng = np.random.default_rng(seed)
    window = make_hann(N)
    kr = radial_grid(N)
    guinier = (kr >= 1) & (kr <= 8)

    g_core = disk_field(N, 4.5, 0.45, center=(0.0, 0.0))
    g_phase2 = disk_field(N, 4.5, 0.45, center=(5.2, 0.0)) - disk_field(N, 4.5, 0.45, center=(-5.2, 0.0))
    g_phase2 /= max(np.std(g_phase2), 1e-15)

    scenarios = [
        ("I. Coherent SANS (Fe/Cr/Ni)", "coh_sans", [+1, +1, +1]),
        ("IIa. Signed SANS (Ni/Fe/Ti)", "inv_sans", [+1, +1, -1]),
        ("IIb. Null-Matrix (Al/Ti/Ni)", "null_mat", [+1, -1, +1]),
        ("IIIa. Rank-2 Multi-Phase Conflict", "rank2_mp", None),
        ("IIIb. Misregistered Multi-Sensor", "misreg", None),
        ("IV. 2D IAAFT Null Surrogate", "iaaft", None),
    ]

    summary = []
    curve_data = {}

    for label, key, true_signs in scenarios:
        trials = []
        sign_hits = 0
        for t in range(n_trials):
            noises = [gen_fbm(N, 0.55, rng) for _ in range(3)]
            if key == "coh_sans":
                slds = [8.024, 3.027, 9.414]
                flds = [s * g_core + 1.8 * n for s, n in zip(slds, noises)]
            elif key == "inv_sans":
                slds = [9.414, 8.024, -1.949]
                flds = [s * g_core + 0.9 * n for s, n in zip(slds, noises)]
            elif key == "null_mat":
                slds = [2.078, -1.949, 9.414]
                flds = [s * g_core + 0.6 * n for s, n in zip(slds, noises)]
            elif key == "rank2_mp":
                coeffs = [(1.0, 0.0), (-0.6, 0.8), (-0.6, -0.8)]
                flds = [a * g_core + b * g_phase2 + 0.25 * n for (a, b), n in zip(coeffs, noises)]
            elif key == "misreg":
                flds = [
                    disk_field(N, 4.5, 0.45, center=(0.0, 0.0)) + 0.35 * noises[0],
                    -0.85 * disk_field(N, 4.5, 0.45, center=(4.2, 2.8)) + 0.35 * noises[1],
                    -0.85 * disk_field(N, 4.5, 0.45, center=(-4.2, 2.8)) + 0.35 * noises[2],
                ]
            else:
                base = [8.024 * g_core + 1.8 * n for n in noises]
                flds = [iaaft_2d(b, rng, n_iter=30) for b in base]

            res = signed_hasse_analysis(flds, window, kr, band_mask=guinier)
            if true_signs is not None and res["sigma_hat"] == true_signs:
                sign_hits += 1
            trials.append(res)

            if t == 0 and key in ("inv_sans", "null_mat", "rank2_mp", "iaaft"):
                curve_data[key] = cross_polytope_fusion_test(flds, g_core, window, kr)

        row = {
            "scenario": label,
            "key": key,
            "R_abs_exc_mean": float(np.mean([r["R_abs_exc"] for r in trials])),
            "delta_inv_mean": float(np.mean([r["delta_inv"] for r in trials])),
            "delta_inv_std": float(np.std([r["delta_inv"] for r in trials], ddof=1)),
            "delta_frust_mean": float(np.mean([r["delta_frust"] for r in trials])),
            "delta_frust_std": float(np.std([r["delta_frust"] for r in trials], ddof=1)),
            "blind_sign_acc": f"{sign_hits}/{n_trials}" if true_signs is not None else "N/A",
        }
        summary.append(row)

    return summary, curve_data


def plot_fig5_phase_diagram(summary, out_dir: Path):
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    palette = {
        "coh_sans": ("#1b6ca8", "o"),
        "inv_sans": ("#0f766e", "D"),
        "null_mat": ("#14b8a6", "s"),
        "rank2_mp": ("#d97706", "^"),
        "misreg": ("#ea580c", "v"),
        "iaaft": ("#b91c1c", "X"),
    }

    for r in summary:
        c, mk = palette[r["key"]]
        ax.errorbar(
            r["delta_inv_mean"], r["delta_frust_mean"],
            xerr=r["delta_inv_std"], yerr=r["delta_frust_std"],
            fmt=mk, color=c, ecolor="#64748b", capsize=3, ms=9,
            markeredgecolor="#0f172a", markeredgewidth=0.7,
            label=f"{r['scenario']} ($R_{{abs}}^{{exc}}$={r['R_abs_exc_mean']:.2f})"
        )

    ax.axhline(0.015, color="#b45309", ls="--", lw=1.1, alpha=0.8)
    ax.text(0.004, 0.0165, "Rank-2 Geometric Frustration Gate ($\\Delta_{\\mathrm{frust}} > 0.015$)",
            fontsize=8.5, color="#92400e")
    ax.set_xlabel(r"Polarity Inversion Gap $\Delta_{\mathrm{inv}} = (\lambda_{\max}(|W|) - \lambda_{\max}(W_+))/\rho(H_m)$")
    ax.set_ylabel(r"Spectral Frustration Gap $\Delta_{\mathrm{frust}}$")
    ax.set_title("Signed Hasse Spectral Phase Diagram: Contrast Inversion vs. Multi-Phase Conflict")
    ax.set_xlim(-0.008, max(0.115, max(r["delta_inv_mean"] for r in summary) + 0.030))
    ax.set_ylim(-0.004, max(0.046, max(r["delta_frust_mean"] for r in summary) + 0.016))
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_signed_frustration_phase_diagram.pdf")
    fig.savefig(out_dir / "fig5_signed_frustration_phase_diagram.png", dpi=300)
    plt.close(fig)


def plot_fig6_cross_polytope(curve_data, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    groups = [("NIST SANS\n(Ni/Fe/Ti)", "inv_sans"), ("Null-Matrix\n(Al/Ti/Ni)", "null_mat")]
    x = np.arange(len(groups))
    w = 0.25
    naive = [curve_data[k]["naive_lowk_power_ratio"] for _, k in groups]
    sign = [curve_data[k]["sign_lowk_power_ratio"] for _, k in groups]
    opt = [curve_data[k]["opt_lowk_power_ratio"] for _, k in groups]

    ax1.bar(x - w, naive, width=w, color="#94a3b8", label="Naive Uniform ($\\Delta_{m-1}$)")
    ax1.bar(x, sign, width=w, color="#0f766e", label="Blind Sign-Aligned ($\\diamond_{m-1}$)")
    ax1.bar(x + w, opt, width=w, color="#1d4ed8", label="Matched-Filter ($\\diamond_{m-1}$)")
    for i in range(len(groups)):
        ax1.text(i - w, naive[i] + 0.04, f"{naive[i]:.2f}", ha="center", fontsize=8)
        ax1.text(i, sign[i] + 0.04, f"{sign[i]:.2f}", ha="center", fontsize=8)
        ax1.text(i + w, opt[i] + 0.04, f"{opt[i]:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax1.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("Guinier Output-to-Mean-Input Power Ratio")
    ax1.set_title("(a) Cross-Polytope Power Recovery of Signed SANS")
    ax1.set_ylim(0, max(opt) + 0.35)
    ax1.legend(loc="upper left", frameon=False, fontsize=8)

    ks = np.arange(1, 33)
    ax2.plot(ks, curve_data["rank2_mp"]["frust_curve"][:32], "o-", color="#d97706", lw=1.8, ms=4,
             label="Rank-2 Multi-Phase Conflict")
    ax2.plot(ks, curve_data["inv_sans"]["frust_curve"][:32], "s-", color="#0f766e", lw=1.8, ms=4,
             label="Balanced Signed SANS (Ni/Fe/Ti)")
    ax2.axhline(0.015, color="#b45309", ls="--", lw=1.0, label="Frustration Gate ($0.015$)")
    ax2.set_xlabel("Radial Wavenumber Shell $k$")
    ax2.set_ylabel(r"Shell Frustration Gap $\Delta_{\mathrm{frust}}(k)$")
    ax2.set_title("(b) Scale-Resolved Multi-Phase Frustration")
    ax2.legend(loc="upper right", frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_cross_polytope_fusion_recovery.pdf")
    fig.savefig(out_dir / "fig6_cross_polytope_fusion_recovery.png", dpi=300)
    plt.close(fig)


def write_frontier_table(summary, out_dir: Path):
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Signed Hasse spectral balance diagnostics in the Guinier band ($k\in[1,8]$, 8 Monte Carlo trials per regime, seed \texttt{20261207}): separating balanced contrast inversion ($\Delta_{\mathrm{inv}}>0,\;\Delta_{\mathrm{frust}}\approx 0$) from rank-$\ge 2$ geometric conflict ($\Delta_{\mathrm{frust}}>0$), symmetric misregistration decoherence ($R_{\mathrm{PF},|W|}^{\mathrm{exc}}=0$), and incoherent nulls.}",
        r"\label{tab:frontier_regimes}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Regime / Scenario & $R_{\mathrm{PF},|W|}^{\mathrm{exc}}$ & $\Delta_{\mathrm{inv}}$ & $\Delta_{\mathrm{frust}}$ & Blind Sign Acc. \\",
        r"\midrule",
    ]
    for r in summary:
        lines.append(
            f"{r['scenario']} & {r['R_abs_exc_mean']:.4f} & "
            f"{r['delta_inv_mean']:.4f} & {r['delta_frust_mean']:.4f} & {r['blind_sign_acc']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table_frontier_regimes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    out_dir = Path("paper_assets")
    out_dir.mkdir(exist_ok=True)

    alg = verify_exact_algebraic_witness()
    summary, curve_data = run_frontier_suite(N=256, n_trials=8, seed=20261207)
    (out_dir / "frontier_summary.json").write_text(
        json.dumps({"algebraic_witness": alg, "regimes": summary, "trial0_fusion": {
            k: {kk: vv for kk, vv in d.items() if kk not in ("frust_curve", "inv_curve")}
            for k, d in curve_data.items()
        }}, indent=2),
        encoding="utf-8",
    )
    plot_fig5_phase_diagram(summary, out_dir)
    plot_fig6_cross_polytope(curve_data, out_dir)
    write_frontier_table(summary, out_dir)
    print("frontier_signed_consensus.py complete.")


if __name__ == "__main__":
    main()
