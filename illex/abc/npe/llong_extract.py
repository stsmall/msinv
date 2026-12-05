"""Extract the fine (100 bp - 20 kb) and long (20 kb - 2 Mb) LD material, parameters and the 39 model statistics
from every B_full / Bx_full row, plus the matching bank-control LD, into one small npz (streaming, 8 workers).

    python illex/abc/npe/llong_extract.py results/illex/npe_full/ext_v1/ld_ext.npz
"""
import glob, gzip, json, sys
from multiprocessing import Pool
import numpy as np
from illex.abc.npe.collect_full import MODEL_KEYS

T = "results/illex/npe_full/table"
KEYS = ("ld_fine_I", "ld_fine_S", "ld_long_I", "ld_long_S", "ld_fine_noerr_I", "ld_fine_noerr_S")

def one(f):
    out = []
    try:
        fh = gzip.open(f, "rt")
        for line in fh:
            r = json.loads(line)
            x = r.get("x") or {}
            if not all(k in x for k in KEYS):
                continue
            th = [r["t_inv"], r["t_sel"] / r["t_inv"], np.log10(r["p0"]), np.log10(r["s"]), r["p_star"],
                  np.log10(r["gamma_eff"]), np.log10(r["c_long"]), np.log10(r["l_long"])]
            st = [float(r[k]) if r.get(k) is not None else np.nan for k in MODEL_KEYS]
            ld = np.concatenate([np.ravel(x[k]) for k in KEYS])
            out.append((int(r.get("extend", 0)), int(r["ctl_idx"]), th, st, ld))
    except Exception as e:  # truncated file
        print("skip", f, e, file=sys.stderr)
    return out

if __name__ == "__main__":
    files = sorted(glob.glob(f"{T}/B_full_*.jsonl.gz")) + sorted(glob.glob(f"{T}/Bx_full_*.jsonl.gz"))
    with Pool(8) as p:
        rows = [r for part in p.imap_unordered(one, files, chunksize=50) for r in part]
    from illex.abc.control_bank import load_bank
    bank = load_bank("results/illex/npe_full/bank")
    ctl = np.array([np.concatenate([np.ravel(e["x"][k]) for k in KEYS]) for e in bank])
    np.savez_compressed(sys.argv[1], extend=np.array([r[0] for r in rows]), ctl_idx=np.array([r[1] for r in rows]),
                        theta=np.array([r[2] for r in rows]), x=np.array([r[3] for r in rows]),
                        ld=np.array([r[4] for r in rows]), ctl=ctl, keys=np.array(KEYS), x_names=np.array(MODEL_KEYS))
    print(len(files), "files", len(rows), "rows", "bank", len(bank))
