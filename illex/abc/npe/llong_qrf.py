"""Quantile-regression-forest posterior (Meinshausen 2006 / ABC-RF style) for log10 l_long and log10 c_long at x_obs,
with region importance weights (old 0.391, extension 2.153, collect_full --extend on the final table). Also coverage and width on
held-out sims with c_long > 10^-6.5. An optional third argument is a directory for qrf_posterior.csv (the training
rows' log10 c_long and log10 l_long with their QRF weights at x_obs, per target).

    python illex/abc/npe/llong_qrf.py results/illex/npe_full/ext_v1/ld_ext.npz results/illex/abc_observed_ctl2_karyofix.json
"""
import sys
import json, numpy as np
from sklearn.ensemble import RandomForestRegressor
from illex.abc.npe.collect_full import MODEL_KEYS
z = np.load(sys.argv[1]); th, x, ext = z["theta"], z["x"], z["extend"]
keep = np.isfinite(th).all(1) & np.isfinite(x).all(1) & ((ext == 1) | (th[:, 5] <= -6.5))
th, x, ext = th[keep], x[keep], ext[keep]
rw = np.where(ext == 1, 2.153, 0.391)   # region weights of collect_full --extend on the final table
st = json.load(open(sys.argv[2]))["stats"]
xo = np.array([[float(st[k]) for k in MODEL_KEYS]])
rng = np.random.default_rng(3); te = rng.choice(len(x), 2000, replace=False); tr = np.setdiff1d(np.arange(len(x)), te)
def qrf_w(rf, Xtr, xq):
    Ltr, Lq = rf.apply(Xtr), rf.apply(xq)          # (n, T), (m, T)
    W = np.zeros((len(xq), len(Xtr)))
    for t in range(Ltr.shape[1]):
        for i in range(len(xq)):
            m = Ltr[:, t] == Lq[i, t]; W[i, m] += 1.0 / m.sum()
    return W
def wq(v, w, ps=(0.025, 0.5, 0.975)):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum(); return [v[o][min(np.searchsorted(c, p), len(v) - 1)] for p in ps]
out = {}
for j, name in ((7, "l_long"), (6, "c_long")):
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=16, random_state=1).fit(x[tr], th[tr, j])
    W = qrf_w(rf, x[tr], xo)[0] * rw[tr]
    q = wq(th[tr, j], W)
    out[f"w_{name}"] = W / W.sum()
    print(f"x_obs {name}: 10^{np.round(q,2)}  = {[f'{10**v:.3g}' for v in q]}", flush=True)
    if j == 7:
        hi = te[th[te, 6] > -6.5][:300]
        Wt = qrf_w(rf, x[tr], x[hi])
        cov = np.mean([wq(th[tr, 7], Wt[i])[0] <= th[k, 7] <= wq(th[tr, 7], Wt[i])[2] for i, k in enumerate(hi)])
        width = np.mean([np.diff(wq(th[tr, 7], Wt[i], (0.025, 0.975)))[0] for i in range(len(hi))])
        print(f"  check on {len(hi)} held-out sims with c_long>1e-6.5: 95% coverage {cov:.2f}, mean width {width:.2f} decades (prior 3.70)")
        # x_obs l_long conditional on c_long>1e-7 (joint leaf weights)
        m = th[tr, 6] > -7
        print("  x_obs l_long | c_long>1e-7:", [f"{10**v:.3g}" for v in wq(th[tr][m, 7], W[m])], f"mass {W[m].sum()/W.sum():.2f}")
if len(sys.argv) > 3:
    import pandas as pd
    from pathlib import Path
    pd.DataFrame({"log10_c_long": th[tr, 6], "log10_l_long": th[tr, 7], **out}).query("w_l_long > 0 or w_c_long > 0") \
        .to_csv(Path(sys.argv[3]) / "qrf_posterior.csv", index=False, float_format="%.6g")
