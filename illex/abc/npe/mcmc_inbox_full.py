"""Diagnostic: each NPE flow's density at x_obs, restricted to the prior box (uniform prior),
sampled by vectorised random-walk Metropolis on GPU. Chains start from in-box rejection-ABC draws.
Also the ensemble (mixture of flows)."""
import argparse, json
import numpy as np, pandas as pd, torch
from pathlib import Path

def logp_fn(flows, xo, mix):
    def f(t):
        lps = []
        for p in flows:
            lp = p.posterior_estimator.log_prob(t.unsqueeze(0), condition=xo).reshape(-1)
            lps.append(lp)
        L = torch.stack(lps)
        return torch.logsumexp(L, 0) - np.log(len(flows)) if mix else L[0]
    return f

def rwm(logp, init, lo, hi, n_burn, n_keep, thin):
    t = init.clone(); lp = logp(t)
    scale = (hi - lo) * 0.02 * torch.ones_like(t)
    keep, acc_hist = [], []
    for it in range(n_burn + n_keep):
        prop = t + scale * torch.randn_like(t)
        inb = ((prop >= lo) & (prop <= hi)).all(1)
        lpp = torch.full_like(lp, -float("inf"))
        if inb.any(): lpp[inb] = logp(prop[inb])
        a = torch.log(torch.rand_like(lp)) < (lpp - lp)
        t[a], lp[a] = prop[a], lpp[a]
        if it < n_burn and it % 50 == 49:          # per-chain scale adaptation toward ~25% acceptance
            r = torch.stack(acc_hist[-50:]).float().mean(0)
            scale *= torch.exp((r - 0.25))[:, None]
        acc_hist.append(a)
        if it >= n_burn and (it - n_burn) % thin == 0: keep.append(t.clone())
    acc = torch.stack(acc_hist[n_burn:]).float().mean().item()
    return torch.stack(keep), acc   # (n_draw, chains, dim)

def rhat(s):  # s: (n, chains) split-Rhat
    n = s.shape[0] // 2; c = np.concatenate([s[:n], s[n:2*n]], 1)
    W = c.var(0, ddof=1).mean(); B = n * c.mean(0).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--posterior", required=True)
    ap.add_argument("--init", required=True, help="in-box draws (csv with theta columns)")
    ap.add_argument("--out", required=True); ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--burn", type=int, default=3000); ap.add_argument("--keep", type=int, default=4000)
    ap.add_argument("--thin", type=int, default=10); ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); dev = "cuda"
    z = np.load(a.npz); names = list(z["theta_names"])
    lo = torch.as_tensor(z["lo"], dtype=torch.float32, device=dev); hi = torch.as_tensor(z["hi"], dtype=torch.float32, device=dev)
    xo = torch.as_tensor(z["x_obs"], dtype=torch.float32, device=dev).unsqueeze(0)
    post = torch.load(a.posterior, weights_only=False, map_location=dev)
    flows = getattr(post, "posteriors", [post])
    init_all = torch.as_tensor(pd.read_csv(a.init)[names].values, dtype=torch.float32, device=dev)
    span = (hi - lo).cpu().numpy(); lo_n, hi_n = z["lo"], z["hi"]
    rows, draws = [], {}
    targets = [(f"flow{i}", [p], False) for i, p in enumerate(flows)] + [("ensemble", flows, True)]
    for name, fl, mix in targets:
        logp = logp_fn(fl, xo, mix)
        init = init_all[torch.randint(len(init_all), (a.chains,), device=dev)]
        with torch.no_grad():
            s, acc = rwm(logp, init, lo, hi, a.burn, a.keep, a.thin)
            lp_init = logp(init).cpu().numpy()
            flat = s.reshape(-1, s.shape[-1]); lp_end = logp(s[-1]).cpu().numpy()
        S = s.cpu().numpy(); F = S.reshape(-1, S.shape[-1]); draws[name] = F
        print(f"\n{name}: acceptance {acc:.3f}; logp at ABC init median {np.median(lp_init):.1f} -> final {np.median(lp_end):.1f}")
        for j, n in enumerate(names):
            q = np.percentile(F[:, j], [2.5, 50, 97.5])
            near_lo = (F[:, j] < lo_n[j] + 0.02 * span[j]).mean(); near_hi = (F[:, j] > hi_n[j] - 0.02 * span[j]).mean()
            r = rhat(S[:, :, j])
            rows.append(dict(target=name, parameter=n, q025=q[0], median=q[1], q975=q[2], frac_lowest2pct=near_lo,
                             frac_highest2pct=near_hi, rhat=r, acceptance=acc))
            print(f"  {n:14s} {q[1]:10.4g} [{q[0]:10.4g}, {q[2]:10.4g}]  at-lo {near_lo:.2f} at-hi {near_hi:.2f}  Rhat {r:.2f}")
    pd.DataFrame(rows).to_csv(out / "mcmc_summary.csv", index=False)
    pd.DataFrame(draws["ensemble"], columns=names).to_csv(out / "mcmc_ensemble_draws.csv", index=False)
    json.dump(vars(a), open(out / "run.json", "w"), indent=1)

if __name__ == "__main__": main()
