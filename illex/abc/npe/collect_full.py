"""Collect the full-length NPE training rows (run_full.py) into one npz (run on the box, msinv venv).

    PYTHONNOUSERSITE=1 PYTHONPATH=$PWD python illex/abc/npe/collect_full.py \
        --table results/illex/npe_full/table --observed results/illex/abc_observed_ctl2_karyofix.json \
        --out results/illex/npe_full/npe_B_full.npz

Reads B_full_*.jsonl.gz. Parameters go to the coordinates in which the prior is uniform, so the NPE prior is a box:

  t_inv          U(1e5, 1.5e6)
  u_sel          t_sel / t_inv, U(0, 1)
  log10_p0       U(-3, -1)
  log10_s        U(-6, -1)
  p_star         U(0.3, 0.95)
  log10_gamma    U(-9, -6)           short gene conversion, capped at 1e-6 for the full-length run (df40bbe)
  log10_c_long   U(-11, -6)          long-tract exchange rate (fulllen.LONG_PRIOR)
  log10_l_long   U(4, log10 5e6)     long-tract mean length

Rows from before the cap (9be20ad, prior to 1e-5) are kept only if c <= 1e-6, which leaves them uniform on the
capped box. x = the 39 MODEL_KEYS of the 40-kb fits (same functions). Rows with any non-finite x are dropped.
--extend: old (B_full) rows truncated to c <= 10^-6.5 plus extension (Bx_full) rows, on the extended box of
extend_full.NEW (log10_p0 U(-3, log10 0.3), log10_gamma U(-10, -6.5), log10_c_long U(-11, -5.5), log10_l_long U(3,
log10 5e6)). The pooled rows come from a two-region proposal (old box inside, extension outside), so each row gets
an importance weight w = prior / proposal, constant per region: w ∝ volume share x acceptance rate / rows in region,
with the acceptance rates from extend_full.accept_rates (--rates JSON). Weights are normalised to mean 1 and saved
as w, with region (0 old, 1 extension). NPE and ABC apply w to their draws / accepted rows.

Also writes the per-row wall time and peak memory, so the effect of unfinished (slow, high-memory) tasks on the
sampled parameter density can be checked.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
from pathlib import Path

import numpy as np

from illex.abc.constants import GAMMA_MAX, GAMMA_MIN, PRIOR
from illex.abc.fulllen import LONG_PRIOR
from illex.abc.statvec import MODEL_KEYS, ROW_PPC_KEYS


def bounds():
    return [("t_inv", *PRIOR["t_inv"]), ("u_sel", 0.0, 1.0),
            ("log10_p0", *np.log10(PRIOR["p0"])), ("log10_s", *np.log10(PRIOR["s"])),
            ("p_star", *PRIOR["p_star"]),
            ("log10_gamma", np.log10(GAMMA_MIN), np.log10(GAMMA_MAX)),
            ("log10_c_long", *np.log10(LONG_PRIOR["c_long"])),
            ("log10_l_long", *np.log10(LONG_PRIOR["l_long"]))]


def bounds_ext():
    from illex.abc.extend_full import NEW
    b = dict((n, (l, h)) for n, l, h in bounds())
    b.update(log10_p0=tuple(np.log10(NEW["p0"])), log10_gamma=tuple(np.log10(NEW["gamma_eff"])),
             log10_c_long=tuple(np.log10(NEW["c_long"])), log10_l_long=tuple(np.log10(NEW["l_long"])))
    return [(n, *b[n]) for n, *_ in bounds()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--observed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extend", action="store_true", help="old (truncated) + extension rows on the extended box")
    ap.add_argument("--rates", help="--extend: accept_rates JSON (Z_O, Z_E) from python -m illex.abc.extend_full")
    a = ap.parse_args()
    if a.extend:
        return main_ext(a)
    assert GAMMA_MAX == 1e-6, "full-length run: GAMMA_MAX must be the 1e-6 cap (df40bbe)"
    st = json.load(open(a.observed))["stats"]
    x_obs = np.array([float(st[k]) for k in MODEL_KEYS])
    assert np.all(np.isfinite(x_obs)), "observed statistics must be finite"
    files = sorted(glob.glob(str(Path(a.table) / "B_full_*.jsonl.gz")),
                   key=lambda f: int(re.search(r"B_full_(\d+)\.jsonl", f).group(1)))
    rows = [json.loads(line) for f in files for line in gzip.open(f, "rt")]
    g = lambda k: np.array([float(r[k]) if r.get(k) is not None else np.nan for r in rows])  # noqa: E731
    b = bounds()
    cols = {"t_inv": g("t_inv"), "u_sel": g("t_sel") / g("t_inv"), "log10_p0": np.log10(g("p0")),
            "log10_s": np.log10(g("s")), "p_star": g("p_star"), "log10_gamma": np.log10(g("gamma_eff")),
            "log10_c_long": np.log10(g("c_long")), "log10_l_long": np.log10(g("l_long"))}
    theta = np.column_stack([cols[n] for n, *_ in b])
    x = np.column_stack([g(k) for k in MODEL_KEYS])
    ppc = np.column_stack([g(k) for k in ROW_PPC_KEYS])
    lo = np.array([v[1] for v in b])
    hi = np.array([v[2] for v in b])
    finite = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(theta), axis=1)
    inside = np.all((theta >= lo - 1e-9) & (theta <= hi + 1e-9), axis=1)
    over_cap = finite & ~inside & (theta[:, 5] > hi[5])
    assert not (finite & ~inside & ~over_cap).any(), "a parameter other than c falls outside its prior box"
    ok = finite & inside
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, theta=theta[ok], theta_names=np.array([n for n, *_ in b]), lo=lo, hi=hi,
                        x=x[ok], x_names=np.array(MODEL_KEYS), x_obs=x_obs,
                        ppc=ppc[ok], ppc_names=np.array(ROW_PPC_KEYS),
                        task_id=g("task_id")[ok], seed=g("seed")[ok], wall_s=g("wall_s")[ok],
                        maxrss_gb=g("maxrss_gb")[ok])
    print(f"{len(files)} files, {len(rows)} rows: {int((~finite).sum())} non-finite, {int(over_cap.sum())} above "
          f"the c cap, {int(ok.sum())} kept -> {out}")




def main_ext(a):
    from illex.abc.extend_full import frac_outside_old, in_old
    rates = json.load(open(a.rates))
    st = json.load(open(a.observed))["stats"]
    x_obs = np.array([float(st[k]) for k in MODEL_KEYS])
    assert np.all(np.isfinite(x_obs)), "observed statistics must be finite"
    num = lambda f: int(re.search(r"_full_(\d+)\.jsonl", f).group(1))  # noqa: E731
    fo = sorted(glob.glob(str(Path(a.table) / "B_full_*.jsonl.gz")), key=num)
    fe = sorted(glob.glob(str(Path(a.table) / "Bx_full_*.jsonl.gz")), key=num)
    rows = [json.loads(line) for f in fo for line in gzip.open(f, "rt")]
    n_old_rows = len(rows)
    rows += [json.loads(line) for f in fe for line in gzip.open(f, "rt")]
    g = lambda k: np.array([float(r[k]) if r.get(k) is not None else np.nan for r in rows])  # noqa: E731
    ext = np.array([bool(r.get("extend", 0)) for r in rows])
    assert not ext[:n_old_rows].any() and ext[n_old_rows:].all()
    b = bounds_ext()
    cols = {"t_inv": g("t_inv"), "u_sel": g("t_sel") / g("t_inv"), "log10_p0": np.log10(g("p0")),
            "log10_s": np.log10(g("s")), "p_star": g("p_star"), "log10_gamma": np.log10(g("gamma_eff")),
            "log10_c_long": np.log10(g("c_long")), "log10_l_long": np.log10(g("l_long"))}
    theta = np.column_stack([cols[n] for n, *_ in b])
    x = np.column_stack([g(k) for k in MODEL_KEYS])
    ppc = np.column_stack([g(k) for k in ROW_PPC_KEYS])
    lo, hi = np.array([v[1] for v in b]), np.array([v[2] for v in b])
    finite = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(theta), axis=1)
    inside = np.all((theta >= lo - 1e-9) & (theta <= hi + 1e-9), axis=1)
    old_r = in_old(g("p0"), g("gamma_eff"), g("c_long"), g("l_long"))
    above = finite & ~inside & ~ext & (theta[:, 5] > hi[5])          # old rows with c > 10^-6.5: truncated away
    assert not (finite & ~inside & ~above).any(), "a row falls outside the extended box other than by c"
    ok = finite & inside
    assert (old_r[ok & ~ext]).all(), "an old row lies outside the old box"
    assert not (old_r[ok & ext]).any(), "an extension row lies inside the old box"
    region = ext.astype(int)
    share_e = frac_outside_old()
    n_o, n_e = int((ok & ~ext).sum()), int((ok & ext).sum())
    w_o, w_e = (1 - share_e) * rates["Z_O"] / n_o, share_e * rates["Z_E"] / n_e
    w = np.where(ext, w_e, w_o)[ok]
    w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, theta=theta[ok], theta_names=np.array([n for n, *_ in b]), lo=lo, hi=hi,
                        x=x[ok], x_names=np.array(MODEL_KEYS), x_obs=x_obs,
                        ppc=ppc[ok], ppc_names=np.array(ROW_PPC_KEYS), w=w, region=region[ok],
                        task_id=g("task_id")[ok], seed=g("seed")[ok], wall_s=g("wall_s")[ok],
                        maxrss_gb=g("maxrss_gb")[ok])
    print(f"{len(fo)} old + {len(fe)} extension files, {len(rows)} rows: {int((~finite).sum())} non-finite, "
          f"{int(above.sum())} old rows above c 10^-6.5 dropped; kept {n_o} old + {n_e} extension; "
          f"weights old {w[region[ok] == 0][0]:.3f} extension {w[region[ok] == 1][0]:.3f}, ESS {ess:.0f} -> {out}")


if __name__ == "__main__":
    main()
