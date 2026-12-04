"""Train the NPE for the full-length balancing model (two flux processes) on collect_full.py's npz; check; apply.

    E=/home/ssmall/miniforge3/envs/balanus-npe
    LD_LIBRARY_PATH=$E/lib CUDA_VISIBLE_DEVICES=1 $E/bin/python illex/abc/npe/train_full.py \
        --npz results/illex/npe_full/npe_B_full.npz \
        --ref ../msinv_pboot_wt/results/illex/npe_karyofix/f1/posterior_samples.csv \
        --out results/illex/npe_full/fit --device cuda

Same flows, ensemble, calibration and misfit as train_npe.py (msinv_pboot_wt copy, device-safe). Differences:
- 8 parameters: the 6 of the 40-kb fit (c capped at 1e-6) plus log10_c_long and log10_l_long.
- The comparison is a reference posterior in natural units (the 40-kb NPE), not SMC particles.
- Correction for unfinished rows. Slow, high-memory rows near the c cap finished less often, so the training rows
  sample c below its uniform prior density near 1e-6. NPE then learns the posterior under that sampling density
  p~(c). Draws are reweighted by p(c)/p~(c), with p~ from the training rows in 0.1-dex bins, and resampled
  (posterior_samples_reweighted.csv, rows "NPE-rw" in summary.csv). Valid when completion depends on theta only
  through c, which the rows support (the deficit is the same across s).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LABEL = {"t_inv": "$t_\\mathrm{inv}$ (kgen)", "u_sel": "$t_\\mathrm{sel}/t_\\mathrm{inv}$", "log10_p0": "$\\log_{10} p_0$",
         "log10_s": "$\\log_{10} s$", "p_star": "$p^*$", "log10_gamma": "$\\log_{10}$ gene flux",
         "log10_c_long": "$\\log_{10} c_\\mathrm{long}$", "log10_l_long": "$\\log_{10} l_\\mathrm{long}$"}


def natural(theta, names):
    d = dict(zip(names, theta.T))
    out = {"t_inv": d["t_inv"], "t_sel": d["u_sel"] * d["t_inv"], "p0": 10 ** d["log10_p0"],
           "s": 10 ** d["log10_s"], "p_star": d["p_star"]}
    for k in ("gamma", "c_long", "l_long"):
        if f"log10_{k}" in d:
            out[k] = 10 ** d[f"log10_{k}"]
    return pd.DataFrame(out)


def ref_box(path, names):
    """Reference posterior (natural units) in box coordinates; parameters it lacks are NaN."""
    s = pd.read_csv(path)
    f = lambda k: pd.to_numeric(s[k], errors="coerce").to_numpy(float) if k in s else np.full(len(s), np.nan)  # noqa: E731
    gam = f("gamma") if "gamma" in s else f("gamma_eff")
    cols = {"t_inv": f("t_inv"), "u_sel": f("t_sel") / f("t_inv"), "log10_p0": np.log10(f("p0")),
            "log10_s": np.log10(f("s")), "p_star": f("p_star"), "log10_gamma": np.log10(gam),
            "log10_c_long": np.log10(f("c_long")), "log10_l_long": np.log10(f("l_long"))}
    return np.column_stack([cols[n] for n in names])


def c_weights(theta_train, draws, j, lo, hi, width=0.1):
    """p(c)/p~(c) per draw: uniform prior density over the training rows' density in bins of `width` dex."""
    edges = np.arange(lo, hi + width / 2, width)
    h, _ = np.histogram(theta_train[:, j], bins=edges)
    ratio = (len(theta_train) / len(h)) / np.maximum(h, 1)
    b = np.clip(np.digitize(draws[:, j], edges) - 1, 0, len(h) - 1)
    return ratio[b], pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "rows": h, "weight": ratio})


def sample_inbox(post, xo, n, lo, hi, chunk=5000, max_raw=2_000_000):
    """Equal-weight ensemble draws truncated to the prior box, by per-flow rejection on raw flow samples.

    Replaces sbi's sampler, which stalls (and can hit an nflows spline assertion) when a flow puts most of its
    mass outside the box at x_obs. A chunk that raises the assertion is skipped and counted. Returns the draws and
    a per-flow table of the in-box fraction (the leakage diagnostic)."""
    flows = getattr(post, "posteriors", [post])
    per = int(np.ceil(n / len(flows)))
    keep, rows = [], []
    for i, p in enumerate(flows):
        got, raw, bad = [], 0, 0
        while sum(len(g) for g in got) < per and raw < max_raw:
            try:
                s = p.posterior_estimator.sample((chunk,), condition=xo).reshape(chunk, -1).detach().cpu().numpy()
            except AssertionError:
                bad += 1
                raw += chunk
                continue
            raw += chunk
            got.append(s[np.isfinite(s).all(1) & ((s >= lo) & (s <= hi)).all(1)])
        g = np.concatenate(got) if got else np.empty((0, len(lo)))
        rows.append({"flow": i, "raw": raw, "in_box": len(g), "frac_in_box": len(g) / max(raw, 1),
                     "failed_chunks": bad})
        keep.append(g[:per])
    return np.concatenate(keep), pd.DataFrame(rows)


def train(theta, x, prior, n_ens, device, seed, max_epochs=2**31 - 1):
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    posts = []
    for e in range(n_ens):
        torch.manual_seed(seed + e)
        net = posterior_nn(model="nsf", hidden_features=64, num_transforms=5)
        inf = NPE(prior=prior, density_estimator=net, device=device)
        est = inf.append_simulations(torch.as_tensor(theta, dtype=torch.float32),
                                     torch.as_tensor(x, dtype=torch.float32)).train(
            training_batch_size=256, validation_fraction=0.1, stop_after_epochs=30, max_num_epochs=max_epochs,
            show_train_summary=False)
        print(f"  flow {e}: best validation loss {inf._summary['best_validation_loss'][-1]:.4f}, "
              f"{inf._summary['epochs_trained'][-1]} epochs", flush=True)
        posts.append(inf.build_posterior(est))
    if n_ens == 1:
        return posts[0]
    from sbi.inference.posteriors import EnsemblePosterior
    return EnsemblePosterior(posts)


def calibrate(post, prior, theta_t, x_t, names, out, n_post, device):
    from sbi.diagnostics import check_sbc, run_sbc, run_tarp
    import matplotlib.pyplot as plt
    th = torch.as_tensor(theta_t, dtype=torch.float32, device=device)
    xx = torch.as_tensor(x_t, dtype=torch.float32, device=device)
    ranks, dap = run_sbc(th, xx, post, num_posterior_samples=n_post, use_batched_sampling=True)
    chk = check_sbc(ranks, th, dap, num_posterior_samples=n_post)
    ks = chk["ks_pvals"].cpu().numpy()
    ecp, alpha = run_tarp(th, xx, post, num_posterior_samples=n_post, use_batched_sampling=True)
    ecp, alpha = ecp.cpu().numpy(), alpha.cpu().numpy()
    r = ranks.cpu().numpy()
    # per-parameter central-interval coverage from the ranks: the true value is inside the central c interval when
    # its normalised rank lies in [(1-c)/2, (1+c)/2]
    u = r / n_post
    cov = {c: ((u >= (1 - c) / 2) & (u <= (1 + c) / 2)).mean(axis=0) for c in (0.5, 0.9, 0.95)}
    pd.DataFrame({"parameter": names, "sbc_ks_p": ks, "cov50": cov[0.5], "cov90": cov[0.9], "cov95": cov[0.95]}
                 ).to_csv(out / "calibration.csv", index=False, float_format="%.3f")
    fig, axs = plt.subplots(1, len(names), figsize=(2.2 * len(names), 2.2))
    for j, ax in enumerate(axs):
        ax.hist(r[:, j], bins=20, color="#999999")
        ax.axhline(len(r) / 20, color="k", lw=0.8, ls="--")
        ax.set_title(LABEL[names[j]], fontsize=9)
        ax.set_yticks([])
    fig.suptitle(f"SBC ranks, {len(r)} held-out rows (flat = calibrated)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sbc_ranks.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.plot(alpha, ecp, color="#CC79A7", lw=1.8)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("credibility level")
    ax.set_ylabel("expected coverage")
    ax.set_title("TARP (joint)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tarp.png", dpi=200)
    plt.close(fig)
    print("calibration: SBC KS p", dict(zip(names, np.round(ks, 3))), "| 95% coverage",
          dict(zip(names, np.round(cov[0.95], 3))), flush=True)


def misfit(x, x_obs, names, out):
    q = (x < x_obs).mean(axis=0)
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0) * 1.4826
    # a statistic with a point mass at its median (e.g. shared polymorphism at 0 without gene flux) has MAD 0
    mad = np.where(mad > 0, mad, x.std(axis=0))
    z = (x - med) / mad
    zo = (x_obs - med) / mad
    cov = np.cov(z, rowvar=False)
    ic = np.linalg.pinv(cov)
    d = np.einsum("ij,jk,ik->i", z, ic, z)
    do = float(zo @ ic @ zo)
    df = pd.DataFrame({"statistic": names, "quantile_in_training": q})
    df.loc[len(df)] = ["MAHALANOBIS(all)", float((d < do).mean())]
    df.to_csv(out / "misfit.csv", index=False, float_format="%.4f")
    ext = df[(df.quantile_in_training < 0.01) | (df.quantile_in_training > 0.99)]
    print(f"misfit: Mahalanobis quantile of x_obs {float((d < do).mean()):.3f}; statistics outside 1-99%:",
          ext.statistic.tolist(), flush=True)


def corner(npe, smc, names, lo, hi, out):
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    k = len(names)
    tf = [(lambda v: v / 1e3) if n == "t_inv" else (lambda v: v) for n in names]
    fig, axs = plt.subplots(k, k, figsize=(2.0 * k, 2.0 * k))
    for i in range(k):
        for j in range(k):
            ax = axs[i, j]
            if j > i:
                ax.axis("off")
                continue
            xi, xj = tf[i](npe[:, i]), tf[j](npe[:, j])
            si, sj = tf[i](smc[:, i]), tf[j](smc[:, j])
            if i == j:
                b = np.linspace(tf[i](lo[i]), tf[i](hi[i]), 40)
                ax.hist(xi, bins=b, density=True, histtype="step", color="#CC79A7", lw=1.5, label="NPE")
                if np.isfinite(si).any():
                    ax.hist(si[np.isfinite(si)], bins=b, density=True, histtype="step", color="#0072B2", lw=1.2,
                            label="40-kb NPE")
                ax.set_yticks([])
            else:
                m = np.isfinite(si) & np.isfinite(sj)
                sub_r = np.random.default_rng(1).permutation(np.flatnonzero(m))[:3000]
                ax.scatter(sj[sub_r], si[sub_r], s=2, lw=0, color="#0072B2", alpha=0.35, rasterized=True)
                sub = np.random.default_rng(0).choice(len(xi), min(5000, len(xi)), replace=False)
                kde = gaussian_kde(np.vstack([xj[sub], xi[sub]]))
                gx, gy = np.meshgrid(np.linspace(tf[j](lo[j]), tf[j](hi[j]), 80),
                                     np.linspace(tf[i](lo[i]), tf[i](hi[i]), 80))
                zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
                lv = np.quantile(zz, [0.80, 0.95, 0.99])
                ax.contour(gx, gy, zz, levels=np.unique(lv), colors="#CC79A7", linewidths=1.0)
            ax.set_xlim(tf[j](lo[j]), tf[j](hi[j]))
            if i != j:
                ax.set_ylim(tf[i](lo[i]), tf[i](hi[i]))
            ax.tick_params(labelsize=7)
            if i == k - 1:
                ax.set_xlabel(LABEL[names[j]], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(LABEL[names[i]], fontsize=9)
            elif j != i:
                ax.set_yticklabels([])
    axs[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Full-length NPE posterior (contours, reweighted) and the 40-kb NPE posterior (points)", fontsize=11)
    fig.subplots_adjust(wspace=0.08, hspace=0.08)
    fig.savefig(out / "corner_full_vs_40kb.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ref", required=True, help="reference posterior_samples.csv in natural units (comparison only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ens", type=int, default=5)
    ap.add_argument("--n-test", type=int, default=2000, help="held-out rows for SBC / TARP")
    ap.add_argument("--n-post", type=int, default=20000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--load", action="store_true", help="reuse posterior.pt in --out instead of training")
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test: use only this many rows")
    ap.add_argument("--max-epochs", type=int, default=2**31 - 1, help="smoke test: cap epochs per flow")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from sbi.utils import BoxUniform

    z = np.load(a.npz, allow_pickle=False)
    theta, x, x_obs = z["theta"], z["x"], z["x_obs"]
    names, xnames, lo, hi = list(z["theta_names"]), list(z["x_names"]), z["lo"], z["hi"]
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(theta))
    if a.max_rows:
        idx = idx[:a.max_rows]
    te, tr = idx[:a.n_test], idx[a.n_test:]
    print(f"{a.npz}: {len(theta)} rows ({len(tr)} train, {len(te)} held out), {len(names)} parameters, "
          f"{x.shape[1]} statistics", flush=True)
    prior = BoxUniform(low=torch.as_tensor(lo, dtype=torch.float32), high=torch.as_tensor(hi, dtype=torch.float32),
                       device=a.device)
    misfit(x[tr], x_obs, xnames, out)
    if a.load:
        post = torch.load(out / "posterior.pt", weights_only=False)
    else:
        post = train(theta[tr], x[tr], prior, a.n_ens, a.device, a.seed, a.max_epochs)
        torch.save(post, out / "posterior.pt")
    calibrate(post, prior, theta[te], x[te], names, out, n_post=1000, device=a.device)

    xo = torch.as_tensor(x_obs, dtype=torch.float32, device=a.device).unsqueeze(0)
    draws, leak = sample_inbox(post, xo, a.n_post, lo, hi)
    leak.to_csv(out / "leakage.csv", index=False, float_format="%.4g")
    print("in-box mass at x_obs per flow:\n" + leak.to_string(index=False), flush=True)
    if len(draws) < 1000:
        print(f"only {len(draws)} in-box draws: stopping before the summaries", flush=True)
        return
    nat = natural(draws, names)
    nat.to_csv(out / "posterior_samples.csv", index=False, float_format="%.6g")
    from scipy.stats import spearmanr
    rho = spearmanr(draws).statistic
    pd.DataFrame(rho, index=names, columns=names).to_csv(out / "spearman.csv", float_format="%.3f")
    if "w" in z.files:   # extended box (collect_full --extend): proposal correction, prior / proposal per region
        reg, zw = z["region"], z["w"]
        w_old, w_ext = float(zw[reg == 0][0]), float(zw[reg == 1][0])
        j = {n: names.index(n) for n in ("log10_p0", "log10_gamma", "log10_c_long", "log10_l_long")}
        outside = ((draws[:, j["log10_p0"]] > -1) | (draws[:, j["log10_gamma"]] < -9)
                   | (draws[:, j["log10_c_long"]] > -6) | (draws[:, j["log10_l_long"]] < 4))
        w = np.where(outside, w_ext, w_old)
        pd.DataFrame({"region": ["old box", "extension"], "weight": [w_old, w_ext],
                      "draws": [int((~outside).sum()), int(outside.sum())]}).to_csv(out / "region_weights.csv",
                                                                                     index=False)
        print(f"proposal correction: {outside.mean():.3f} of draws in the extension region, weights old {w_old:.3f} "
              f"extension {w_ext:.3f}", flush=True)
    else:
        jc = names.index("log10_gamma")
        w, wtab = c_weights(theta[tr], draws, jc, lo[jc], hi[jc])
        wtab.to_csv(out / "c_weights.csv", index=False, float_format="%.4g")
    pick = np.random.default_rng(a.seed + 7).choice(len(draws), size=len(draws), replace=True, p=w / w.sum())
    draws_rw = draws[pick]
    nat_rw = natural(draws_rw, names)
    nat_rw.to_csv(out / "posterior_samples_reweighted.csv", index=False, float_format="%.6g")
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    print(f"reweighting: effective sample size {ess:.0f} of {len(w)}, max weight {w.max():.2f}", flush=True)
    ref = ref_box(a.ref, names)
    ref_nat = natural(ref, names)
    rows = []
    for c in nat.columns:
        for lab, v in (("NPE", nat[c].to_numpy()), ("NPE-rw", nat_rw[c].to_numpy()), ("40kb", ref_nat[c].to_numpy())):
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            q = np.quantile(v, [0.025, 0.5, 0.975])
            rows.append({"parameter": c, "method": lab, "q025": q[0], "median": q[1], "q975": q[2]})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False, float_format="%.4g")
    print(summ.to_string(index=False), flush=True)
    corner(draws_rw, ref, names, lo, hi, out)
    json.dump({"npz": a.npz, "ref": a.ref, "c_reweight_ess": ess, "n_draws": int(len(draws)), "frac_in_box": leak["frac_in_box"].round(4).tolist(), "n_train": int(len(tr)), "n_test": int(len(te)), "n_ens": a.n_ens, "seed": a.seed,
               "flow": "nsf, 64 hidden, 5 transforms", "names": names}, open(out / "run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
