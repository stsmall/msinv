"""Out-of-bag error (39 statistics) for log10 c_long, l_long and two combinations (events per generation, c*l).

    python illex/abc/npe/llong_derived.py results/illex/npe_full/ext_v1/ld_ext.npz
"""
import sys, numpy as np
from sklearn.ensemble import RandomForestRegressor
z = np.load(sys.argv[1]); th, x, ext = z["theta"], z["x"], z["extend"]
keep = np.isfinite(th).all(1) & np.isfinite(x).all(1) & ((ext == 1) | (th[:, 5] <= -6.5))
th, x = th[keep], x[keep]
c, l = th[:, 6], th[:, 7]
L = np.log10(18.96e6)
T = {"log10 c_long": c, "log10 l_long": l, "log10 events/gen (c L / l)": c + L - l, "log10 c*l": c + l}
for n, y in T.items():
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, oob_score=True,
                               n_jobs=16, random_state=1).fit(x, y)
    p = rf.oob_prediction_
    print(f"{n:28s} all {np.mean((p-y)**2)/np.var(y):.3f}  c>1e-7 {np.mean((p[c>-7]-y[c>-7])**2)/np.var(y[c>-7]):.3f}", flush=True)
