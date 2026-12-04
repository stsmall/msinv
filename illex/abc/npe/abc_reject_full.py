"""Rejection ABC (+ local-linear adjustment, Beaumont 2002) on the full-length NPE table.
Statistics scaled by MAD (as in R abc). Rows reweighted for the uneven log10_gamma coverage
(prior density / empirical density, 0.1-dex bins). Cross-validation on held-out simulations."""
import argparse, json
import numpy as np, pandas as pd
from pathlib import Path

def gamma_w(g, lo, hi, width=0.1):
    edges = np.arange(lo, hi + width / 2, width)
    cnt, _ = np.histogram(g, edges)
    b = np.clip(np.digitize(g, edges) - 1, 0, len(cnt) - 1)
    return (len(g) / len(cnt)) / np.maximum(cnt[b], 1)

def logit(t, lo, hi):
    u = np.clip((t - lo) / (hi - lo), 1e-6, 1 - 1e-6); return np.log(u / (1 - u))

def expit(z, lo, hi): return lo + (hi - lo) / (1 + np.exp(-z))

def abc(theta, xs, xo_s, w0, lo, hi, tol, adjust):
    d = np.sqrt(((xs - xo_s) ** 2).sum(1))
    k = max(int(round(tol * len(d))), 20)
    o = np.argpartition(d, k)[:k]; h = d[o].max()
    kw = 1 - (d[o] / h) ** 2                       # Epanechnikov
    w = w0[o] * (kw if adjust else np.ones_like(kw))
    t = theta[o].copy()
    if adjust:
        X = np.c_[np.ones(k), xs[o] - xo_s]
        sw = np.sqrt(w)[:, None]
        A = (X * sw).T @ (X * sw) + 1e-3 * np.eye(X.shape[1]) * np.r_[0, np.ones(X.shape[1] - 1)]
        for j in range(t.shape[1]):
            z = logit(t[:, j], lo[j], hi[j])
            b = np.linalg.solve(A, (X * sw).T @ (z * sw[:, 0]))
            t[:, j] = expit(z - (xs[o] - xo_s) @ b[1:], lo[j], hi[j])
    return t, w / w.sum(), d[o]

def wq(v, w, qs):
    i = np.argsort(v); c = np.cumsum(w[i]); return np.interp(qs, c / c[-1], v[i])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tols", default="0.0025,0.005,0.01,0.02"); ap.add_argument("--n-cv", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.npz, allow_pickle=False)
    theta, x, xo = z["theta"].astype(float), z["x"].astype(float), z["x_obs"].astype(float)
    names, lo, hi = list(z["theta_names"]), z["lo"].astype(float), z["hi"].astype(float)
    med = np.median(x, 0); mad = 1.4826 * np.median(np.abs(x - med), 0); mad[mad == 0] = x.std(0)[mad == 0]
    xs, xo_s = (x - med) / mad, (xo - med) / mad
    if "w" in z.files:   # extended box: prior / proposal weight per region (collect_full --extend)
        w0 = z["w"].astype(float)
    else:
        jg = names.index("log10_gamma"); w0 = gamma_w(theta[:, jg], lo[jg], hi[jg])
    print(f"{len(theta)} rows, {len(names)} params, {x.shape[1]} stats; row weight range {w0.min():.2f}-{w0.max():.2f}")
    rows = []
    for tol in map(float, a.tols.split(",")):
        for adj in (False, True):
            t, w, d = abc(theta, xs, xo_s, w0, lo, hi, tol, adj)
            meth = "loclinear" if adj else "rejection"
            if tol == 0.01: pd.DataFrame(t, columns=names).assign(weight=w).to_csv(out / f"posterior_{meth}_tol0.01.csv", index=False)
            for j, n in enumerate(names):
                q = wq(t[:, j], w, [0.025, 0.5, 0.975])
                rows.append(dict(method=meth, tol=tol, n_acc=len(t), max_dist=d.max(), parameter=n,
                                 q025=q[0], median=q[1], q975=q[2], ci_width_over_prior=(q[2] - q[0]) / (hi[j] - lo[j])))
    summ = pd.DataFrame(rows); summ.to_csv(out / "summary.csv", index=False)
    # cross-validation: held-out sims as pseudo-observed (excluded from reference table)
    rng = np.random.default_rng(a.seed); cv = rng.choice(len(theta), a.n_cv, replace=False)
    keep = np.ones(len(theta), bool); keep[cv] = False
    err = {m: np.zeros((a.n_cv, len(names))) for m in ("rejection", "loclinear")}
    cover = {m: np.zeros((a.n_cv, len(names))) for m in err}
    for i, r in enumerate(cv):
        for adj, m in ((False, "rejection"), (True, "loclinear")):
            t, w, _ = abc(theta[keep], xs[keep], xs[r], w0[keep], lo, hi, 0.01, adj)
            for j in range(len(names)):
                q = wq(t[:, j], w, [0.025, 0.5, 0.975])
                err[m][i, j] = q[1] - theta[r, j]; cover[m][i, j] = q[0] <= theta[r, j] <= q[2]
    pv = theta[cv].var(0)
    cvdf = pd.DataFrame([dict(method=m, parameter=n, pred_error=(err[m][:, j] ** 2).mean() / pv[j], cov95=cover[m][:, j].mean())
                         for m in err for j, n in enumerate(names)])
    cvdf.to_csv(out / "cv.csv", index=False)
    json.dump(dict(npz=a.npz, n_rows=len(theta), tols=a.tols, n_cv=a.n_cv, scale="MAD",
                   weights="region (prior/proposal)" if "w" in z.files else "gamma 0.1-dex bins"),
              open(out / "run.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(summ[summ.tol == 0.01].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(cvdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

if __name__ == "__main__": main()
