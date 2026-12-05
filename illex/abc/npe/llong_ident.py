"""Is l_long identified? Random-forest out-of-bag error of log10 l_long divided by its variance (1 = no information),
for the 39 statistics with and without the body/control fine and long LD ratios, overall and by c_long.

    python illex/abc/npe/llong_ident.py results/illex/npe_full/ext_v1/ld_ext.npz
"""
import sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor

z = np.load(sys.argv[1])
th, x, ld, ctl, ci, ext = z["theta"], z["x"], z["ld"], z["ctl"], z["ctl_idx"], z["extend"]
# layout per key: [sums, counts]; fine 12 bins, long 6 bins
sizes = {"ld_fine_I": 12, "ld_fine_S": 12, "ld_long_I": 6, "ld_long_S": 6, "ld_fine_noerr_I": 12, "ld_fine_noerr_S": 12}
off, sl = 0, {}
for k in z["keys"]:
    n = sizes[str(k)]; sl[str(k)] = (off, n); off += 2 * n

def ratio(k):
    o, n = sl[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = ld[:, o:o + n] / ld[:, o + n:o + 2 * n]
        c = ctl[ci][:, o:o + n] / ctl[ci][:, o + n:o + 2 * n]
    return b / c

F = {k: ratio(k) for k in ("ld_fine_I", "ld_fine_S", "ld_long_I", "ld_long_S")}
keep = (np.isfinite(th).all(1) & np.isfinite(x).all(1) & ((ext == 1) | (th[:, 5] <= -6.5))
        & np.all([np.isfinite(v).all(1) for v in F.values()], axis=0))
print("rows", len(th), "kept", keep.sum(), "(ext", int((ext[keep] == 1).sum()), ")")
y = th[keep, 7]
sets = {"39 stats": x[keep],
        "39 + fine LD": np.hstack([x[keep], F["ld_fine_I"][keep], F["ld_fine_S"][keep]]),
        "39 + fine + long LD": np.hstack([x[keep]] + [F[k][keep] for k in F]),
        "fine + long LD only": np.hstack([F[k][keep] for k in F])}
cl = th[keep, 6]
for name, X in sets.items():
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, oob_score=True,
                               n_jobs=16, random_state=1).fit(X, y)
    pred = rf.oob_prediction_
    out = [f"{name:22s} all: {np.mean((pred - y) ** 2) / np.var(y):.3f}"]
    for lo in (-8, -7, -6.5):
        m = cl > lo
        out.append(f"c_long>1e{lo}: {np.mean((pred[m] - y[m]) ** 2) / np.var(y[m]):.3f} (n={m.sum()})")
    print("  ".join(out), flush=True)
