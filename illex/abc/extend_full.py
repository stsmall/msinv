"""Extended prior box for the full-length NPE table (second batch of Talapas rows).

The 41k-row fit (old box) sat in a corner: the flows and the local-linear ABC adjustment both pushed past
l_long = 10 kb, c (gamma_eff) = 1e-9, p0 = 0.1 and up to c_long = 1e-6, while plain rejection stayed inside.
This batch simulates ONLY the part of the extended box that lies outside the old box, so that

    old rows (truncated to the new box)  +  extension rows

is one table drawn uniformly (in the log/linear coordinates of each prior) over the new box, once the two parts
are mixed in proportion to (volume x acceptance rate); collect_full.py does that from the counts files.

Extended box (log-uniform unless noted); everything else is as in constants.PRIOR:
    p0        1e-3 .. 0.3          (old 1e-3 .. 0.1)
    gamma_eff 1e-10 .. 10**-6.5    (old 1e-9 .. 1e-6; the old rows above 10**-6.5 are dropped, not needed)
    c_long    1e-11 .. 10**-5.5    (old 1e-11 .. 1e-6)
    l_long    1e3 .. 5e6           (old 1e4 .. 5e6)
A draw is kept for simulation only if it lies outside the old box in at least one of the extended directions
(p0 > 0.1, gamma_eff < 1e-9, c_long > 1e-6, l_long < 1e4). gamma_eff in (10**-6.5, 1e-6] is outside the new box.
"""
from __future__ import annotations

import math

import numpy as np

from illex.abc.constants import GAMMA_MAX, GAMMA_MIN, PRIOR
from illex.abc.fulllen import LONG_PRIOR

EXT_TAG = 20261130   # SeedSequence tag for extension tasks (FULL_TAG is 20261116), so seeds never collide
OLD = dict(p0=PRIOR["p0"], gamma_eff=(GAMMA_MIN, GAMMA_MAX), c_long=LONG_PRIOR["c_long"], l_long=LONG_PRIOR["l_long"])
NEW = dict(p0=(1e-3, 0.3), gamma_eff=(1e-10, 10 ** -6.5), c_long=(1e-11, 10 ** -5.5), l_long=(1e3, 5e6))


def _logu(rng, lo, hi, n):
    return np.exp(rng.uniform(math.log(lo), math.log(hi), n))


def in_old(p0, g, c, l):
    """True where a draw of the NEW box also lies inside the OLD box (so it is already covered by old rows)."""
    return ((p0 <= OLD["p0"][1]) & (g >= OLD["gamma_eff"][0]) & (c <= OLD["c_long"][1]) & (l >= OLD["l_long"][0]))


def log_volume(box, keys=("p0", "gamma_eff", "c_long", "l_long")):
    """Product of log10 widths of the extended dimensions (the others are common to both boxes)."""
    return float(np.prod([math.log10(box[k][1] / box[k][0]) for k in keys]))


def frac_outside_old():
    """Fraction of the NEW box (extended dimensions) outside the OLD box: the extension's share of volume."""
    inter = 1.0
    for k in NEW:
        lo, hi = max(NEW[k][0], OLD[k][0]), min(NEW[k][1], OLD[k][1])
        inter *= math.log10(hi / lo) / math.log10(NEW[k][1] / NEW[k][0])
    return 1.0 - inter


def draw_ext(rng, n: int):
    """n soft-start balancing+flux draws from the NEW box, filtered to the region outside the OLD box.

    Returns (prm, long) where prm is a trajectory.draw_prior-style dict for the kept draws and long maps each kept
    draw's t_inv (a continuous uniform, unique in practice) to its (c_long, l_long). n_pre = n draws before the filter.
    """
    from illex.abc.trajectory import draw_prior
    prm = draw_prior("B", True, rng, n, "soft")
    prm["p0"] = _logu(rng, *NEW["p0"], n)
    prm["gamma_eff"] = _logu(rng, *NEW["gamma_eff"], n)
    c = _logu(rng, *NEW["c_long"], n)
    l = _logu(rng, *NEW["l_long"], n)
    keep = ~in_old(prm["p0"], prm["gamma_eff"], c, l)
    out = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in prm.items()}
    long = {float(t): (float(ci), float(li)) for t, ci, li in zip(out["t_inv"], c[keep], l[keep])}
    return out, long


def _accept_batch(seed: int, n: int = 20000):
    """One batch for accept_rates: n draws from the NEW box -> (drawn_O, acc_O, drawn_E, acc_E)."""
    from illex.abc.trajectory import draw_prior, simulate_paths
    rng = np.random.default_rng(np.random.SeedSequence([EXT_TAG, 999, int(seed)]))
    prm = draw_prior("B", True, rng, n, "soft")
    prm["p0"] = _logu(rng, *NEW["p0"], n)
    prm["gamma_eff"] = _logu(rng, *NEW["gamma_eff"], n)
    c, l = _logu(rng, *NEW["c_long"], n), _logu(rng, *NEW["l_long"], n)
    old = in_old(prm["p0"], prm["gamma_eff"], c, l)
    region = dict(zip(prm["t_inv"].tolist(), old.tolist()))
    paths, _ = simulate_paths(prm, rng, condition_on_establishment=True)
    a_old = sum(region[float(p.params["t_inv"])] for p in paths)
    return int(old.sum()), int(a_old), int((~old).sum()), int(len(paths) - a_old)


def accept_rates(n_batches: int = 100, workers: int = 16):
    """Acceptance rate (present-frequency filter) of NEW-box draws inside (Z_O) and outside (Z_E) the old box.

    collect_full.py --extend weights rows by region with w ∝ volume_share x Z / N_rows (prior / proposal)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        r = np.array(list(ex.map(_accept_batch, range(n_batches))))
    dO, aO, dE, aE = r.sum(0)
    return dict(drawn_O=int(dO), acc_O=int(aO), Z_O=aO / dO, drawn_E=int(dE), acc_E=int(aE), Z_E=aE / dE,
                se_ratio=float(np.sqrt(1 / aO + 1 / aE)))


if __name__ == "__main__":
    import json, sys
    print(json.dumps(accept_rates(int(sys.argv[1]) if len(sys.argv) > 1 else 100), indent=1))
