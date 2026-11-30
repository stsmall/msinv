# Full-length NPE: extension batch (extended prior box) and high-gamma triage

Branch `illex/fulllength`. Pull this before doing anything below. No msinv rebuild is needed: the change is pure
Python in `illex/abc/` (msinv itself is unchanged), so the existing `illex_full` env works as is.

```
cd $REPO && git pull --ff-only && git log --oneline -3
```

## Why

On the box, the 41k-row table (B_full_*) was fit three ways (2026-11-29/30):

* NPE (5 flows) puts **no** posterior mass inside the prior at the observed data. All flows sit just outside one
  corner: l_long ~ 7-8 kb (floor 10 kb), c (gamma_eff) ~ 10^-9.1 (floor 1e-9), c_long ~ 10^-6.1 (cap 1e-6),
  p0 ~ 0.1 (cap 0.1).
* Rejection ABC stays inside the box and agrees with the 40-kb NPE (t_inv ~ 410 ka, p* ~ 0.60), but the
  local-linear adjustment heads to the same corner. The 97.5% quantile of log10 c is -6.7.
* Cross-validation: l_long is not identified by the 39 statistics inside the old box.

So the high-c rows are not needed, and the corner needs testing. Two actions follow.

## 1. Stop spending on high gamma (c)

The new prior truncates c at 10^-6.5. Rows with log10 c > -6.5 are dropped at collect, so the slow outstanding
retries whose draws are all above -6.5 can be skipped.

To see what a retry would simulate, run the cheap path stage for each outstanding task. It takes seconds, needs
no bank, and simulates nothing:

```
python -m illex.abc.run_full --task-id N --n-accept 2 --bank /dev/null --out /tmp/x --paths-only
# -> one JSON line per row: task_id, j, log10_gamma, log10_p0, s, ...
```

* **Skip** a task if every line has `log10_gamma > -6.5`.
* **Keep** a task that has at least one row at or below -6.5. Its high row is dropped later.

A retry runs the current code. Tasks first run before df40bbe (the 1e-6 cap) drew c on U(-9, -5), so their
original rows can differ from `--paths-only` output in c. Only c changes, and `--paths-only` reports what the
retry will actually produce.

Write the skipped task ids to `$FULL_OUTROOT/table/SKIPPED_HIGH_GAMMA.txt`, one per line, so the box knows they
are deliberate.

## 2. Extension batch

`--extend` (env `EXTEND=1` for the sbatch) draws from an extended box and keeps **only** draws outside the old
box. Implementation: `illex/abc/extend_full.py`. Seeds come from a separate tag (EXT_TAG 20261130), so extension
task ids never collide with the B_full tasks.

| parameter | old box | new box |
|---|---|---|
| p0 | 1e-3 .. 0.1 | 1e-3 .. 0.3 |
| c (gamma_eff) | 1e-9 .. 1e-6 | 1e-10 .. 10^-6.5 |
| c_long | 1e-11 .. 1e-6 | 1e-11 .. 10^-5.5 |
| l_long | 1e4 .. 5e6 | 1e3 .. 5e6 |

All other parameters keep their old priors. A draw is simulated only if p0 > 0.1, or c < 1e-9, or c_long > 1e-6,
or l_long < 1e4. That region is 62% of the new box's volume.

* **Output:** `Bx_full_{task}.jsonl.gz` plus `Bx_full_{task}_counts.json`, in the same `table/` directory. The
  old collect only reads `B_full_*`, so the two batches do not mix by accident.
* **Counts file:** gains `meta.extend`, `meta.n_pre` (draws before the outside-old-box filter) and `meta.box`.
* **Row fields:** each row has `"extend": 1`, and its `c_long` and `l_long` are the extension draws.

The box combines old and extension rows with exact importance weights (prior/proposal, constant within each
region). Matching the old row density is therefore **not** required, and any number of extension rows is valid.
More rows simply give a larger effective sample. Full density matching would take about 2.7 extension rows per
kept old row (~94k), which is not worth it.

### Pilot first (cost risk)

msinv's long-flux initiation rate scales roughly as c_long / l_long^2. In the 21.6k B_full rows, cost does not
depend on it: median wall 0.15 h and p90 about 1 h in every decade of c_long / l_long^2 from 1e-25 to 1e-15. The
slow and 200G rows come from high c and strong selection. The new corner (10^-5.5, 1 kb) reaches c_long / l_long^2
of about 3e-12, roughly 3.5 decades beyond the old maximum. So check it with a small pilot:

```
EXTEND=1 STAGE=rows ROW_TASKS=40 ROW_OFFSET=0 MAX_CONCURRENT=40 bash illex/abc/npe/submit_full.sh
```

Report, per row: wall_s and maxrss_gb against c_long, l_long and c_long/l_long (all in the jsonl).

* If the slowest corner rows exceed 24 h or 200G, say so before production. The cap would be pulled in, e.g.
  c_long to 1e-6 with the l_long floor alone extended.
* Do not change `NEW` in extend_full.py on Talapas. Ask, so that the box and Talapas agree on the box.

### Production

```
EXTEND=1 STAGE=rows ROW_TASKS=10000 ROW_OFFSET=40 bash illex/abc/npe/submit_full.sh
```

That gives 10,000 tasks x 2 = 20,000 rows. ROW_OFFSET=40 continues after the pilot; any non-overlapping offsets
work. Size it to the allocation: 20k is a good target and 10k is useful. Submit in arrays of up to 10,000, as for
B_full. Tasks are resumable as before, and the file check uses the `Bx_` prefix.

Give the B_full retries that remain after the triage priority over the extension: they complete the old part of
the box.

## Report back (STATUS.txt)

* the number of skipped high-c tasks and the file of ids
* the pilot timing table, and whether production was submitted
* counts of `Bx_full_*.jsonl.gz` files and rows

Bring `table/` (B_full and Bx_full) back to poppy at `msinv_full/results/illex/npe_full/table/` as before.
