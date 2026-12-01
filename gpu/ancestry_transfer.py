"""A11: does a model trained without an ancestry transfer to it?

Frozen in PREREGISTRATION.md A11 (2026-11-28) before any result existed.

For every ancestry group g the same people are scored twice:
  IN   five-fold split stratified by group over everyone; each member of g is scored by
       the fold model that did not train on them (but did train on other members of g);
  OUT  one model trained and validated only on people not in g.
Every run's training set is subsampled to one common size, so IN and OUT differ only in
whether g's ancestry was seen. Rows: cov+PC, +SNP-screen, ORACLE. The planted effects are
identical in every group by construction, so a loss from IN to OUT can only come from
allele-frequency and linkage differences.

    python -m gpu.ancestry_transfer --config config/kg.yaml --out gpu/ancestry_transfer_kg.json
    python -m gpu.ancestry_transfer --config config/kg.yaml --hide-causal \
        --out gpu/ancestry_transfer_kg_hidden.json
    # A18: the same with a per-run training-frequency filter (fixes the AFR defect of A17)
    python -m gpu.ancestry_transfer --config config/kg.yaml --min-train-maf 0.01 \
        --out gpu/ancestry_transfer_kg_maf01.json

Simulated faces throughout: every number is a property of the pipeline.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

ROWS = ["cov+PC", "+SNP-screen", "ORACLE"]
N_FOLDS = 5
VAL_FRAC = 0.15


def _names(cfg, groups):
    src = cfg["data"].get("genotype_source")
    if src:
        from gpu.controls import ROOT
        p = src if os.path.isabs(src) else os.path.join(ROOT, src)
        K = np.load(p, allow_pickle=True)
        if "superpop_names" in K:
            nm = list(K["superpop_names"])
            return {int(g): str(nm[g]) for g in groups}
    return {int(g): f"group{int(g)}" for g in groups}


def _split_val(rng, idx):
    idx = rng.permutation(idx)
    nv = int(round(VAL_FRAC * len(idx)))
    return np.sort(idx[nv:]), np.sort(idx[:nv])


def plan_splits(anc, seed):
    """IN folds and OUT runs, all with one common training size. Returns lists of (tr, va, te, tag)."""
    rng = np.random.default_rng(seed)
    groups = np.unique(anc)
    fold = np.empty(len(anc), int)
    for g in groups:                                     # stratified by group
        m = np.where(anc == g)[0]
        fold[rng.permutation(m)] = np.arange(len(m)) % N_FOLDS
    runs = []
    for f in range(N_FOLDS):
        tr, va = _split_val(rng, np.where(fold != f)[0])
        runs.append([tr, va, np.where(fold == f)[0], ("IN", f)])
    for g in groups:
        tr, va = _split_val(rng, np.where(anc != g)[0])
        runs.append([tr, va, np.where(anc == g)[0], ("OUT", int(g))])
    n_tr = min(len(r[0]) for r in runs)
    for r in runs:                                       # match training size by subsampling
        r[0] = np.sort(rng.choice(r[0], n_tr, replace=False))
    return runs, n_tr


def maf_filter(G, causal, tr, min_maf):
    """A18: keep SNPs whose minor-allele frequency on the training rows is >= min_maf.

    Returns (kept column indices, causal indices remapped into the kept columns).
    A causal SNP that fails the rule is dropped: its weight cannot be estimated.
    """
    p = G[tr].mean(0) / 2.0
    keep = np.where(np.minimum(p, 1.0 - p) >= min_maf)[0]
    pos = -np.ones(G.shape[1], int)
    pos[keep] = np.arange(len(keep))
    c = pos[np.asarray(causal)]
    return keep, c[c >= 0]


def main():
    from gpu.controls import load_config, make_data, ladder, r2, boot_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--hide-causal", action="store_true")
    ap.add_argument("--min-train-maf", type=float, default=None,
                    help="A18: per run, keep SNPs with training-row MAF >= this (default: no filter)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = [int(cfg["seed"]) + i for i in range(a.seeds)]
    per = {}                                              # (seed, g) -> metrics
    dropped = {}                                          # A18: (seed, kind, key) -> (SNPs, causal SNPs)
    t0 = time.time()
    names = None
    for s in seeds:
        D = make_data(cfg, s)
        anc = D["anc"]
        groups = np.unique(anc)
        names = names or _names(cfg, groups)
        runs, n_tr = plan_splits(anc, s)
        pin = {r: np.zeros_like(D["B"]) for r in ROWS}
        pout, pperm = {}, {}
        for tr, va, te, (kind, key) in runs:
            Dx = dict(D, tr=tr, va=va, te=te)
            if a.min_train_maf is not None:                   # A18
                keep, ckept = maf_filter(D["G"], D["causal"], tr, a.min_train_maf)
                Dx.update(G=D["G"][:, keep], causal=ckept)
                dropped[(s, kind, key)] = (int(D["G"].shape[1] - len(keep)),
                                           int(len(D["causal"]) - len(ckept)))
            P, _, _ = ladder(Dx, do_pca256=False, hide_causal=a.hide_causal)
            if kind == "IN":
                for r in ROWS:
                    pin[r][te] = P[r]
            else:
                pout[key] = P
                Pp, _, _ = ladder(Dx, do_pca256=False, permute_seed=s, hide_causal=a.hide_causal)
                pperm[key] = Pp
            extra = ""
            if (s, kind, key) in dropped:
                extra = f"  dropped {dropped[(s, kind, key)][0]} SNPs, {dropped[(s, kind, key)][1]} causal"
            print(f"seed {s} {kind} {names[key] if kind == 'OUT' else key} ({time.time()-t0:.0f}s){extra}",
                  flush=True)
            del Dx
        for g in groups:
            m = np.where(anc == g)[0]
            bt = D["B"][m]
            i_ = {r: pin[r][m] for r in ROWS}
            o_ = pout[int(g)]
            rec = {"n": int(len(m)), "n_train": int(n_tr)}
            for r in ROWS:                                    # A20: absolute within-group R2
                rec[f"abs_in_{r}"] = r2(bt, i_[r])
                rec[f"abs_out_{r}"] = r2(bt, o_[r])
            for r in ("+SNP-screen", "ORACLE"):
                rec[f"in_{r}"] = r2(bt, i_[r]) - r2(bt, i_["cov+PC"])
                rec[f"out_{r}"] = r2(bt, o_[r]) - r2(bt, o_["cov+PC"])
                rec[f"in_{r}_ci"] = boot_ci(bt, i_[r], i_["cov+PC"], seed=s)
            rec["out_permuted_screen"] = r2(bt, pperm[int(g)]["+SNP-screen"]) - r2(bt, pperm[int(g)]["cov+PC"])
            per[(s, int(g))] = rec

    groups = sorted({g for _, g in per})
    summary, checks = {}, {}
    for g in groups:
        recs = [per[(s, g)] for s in seeds]
        mean = lambda k: float(np.mean([r[k] for r in recs]))
        estimable = all(r["in_+SNP-screen_ci"][0] > 0 for r in recs)
        row = {"name": names[g], "n": recs[0]["n"], "estimable": estimable,
               **{k: mean(k) for k in ("in_+SNP-screen", "out_+SNP-screen", "in_ORACLE",
                                       "out_ORACLE", "out_permuted_screen")}}
        for r in ROWS:                                        # A20
            row[f"abs_in_{r}"] = mean(f"abs_in_{r}")
            row[f"abs_out_{r}"] = mean(f"abs_out_{r}")
        row["abs_portability_screen"] = row["abs_out_+SNP-screen"] / row["abs_in_+SNP-screen"]
        row["abs_portability_oracle"] = row["abs_out_ORACLE"] / row["abs_in_ORACLE"]
        row["portability_screen"] = (row["out_+SNP-screen"] / row["in_+SNP-screen"]) if estimable else None
        row["portability_oracle"] = row["out_ORACLE"] / row["in_ORACLE"] if row["in_ORACLE"] > 0 else None
        summary[names[g]] = row
        checks[f"T1 {names[g]}: OUT permuted |mean screen gain| <= 0.005"] = bool(abs(row["out_permuted_screen"]) <= 0.005)
        checks[f"T2 {names[g]}: IN ORACLE CI above 0 in every seed"] = bool(all(r["in_ORACLE_ci"][0] > 0 for r in recs))

    print(f"\n{a.config}  hide_causal={a.hide_causal}  min_train_maf={a.min_train_maf}  seeds={seeds}  common n_train={per[(seeds[0], groups[0])]['n_train']}")
    print(f"  {'group':7s} {'n':>5s} {'screen IN':>10s} {'OUT':>8s} {'port':>6s} {'oracle IN':>10s} {'OUT':>8s} {'port':>6s} {'perm OUT':>9s}")
    for nm, r in summary.items():
        ps = f"{r['portability_screen']:.2f}" if r["portability_screen"] is not None else "n.e."
        po = f"{r['portability_oracle']:.2f}" if r["portability_oracle"] is not None else "n.e."
        print(f"  {nm:7s} {r['n']:5d} {r['in_+SNP-screen']:+10.4f} {r['out_+SNP-screen']:+8.4f} {ps:>6s} "
              f"{r['in_ORACLE']:+10.4f} {r['out_ORACLE']:+8.4f} {po:>6s} {r['out_permuted_screen']:+9.4f}")
    print("  absolute within-group R2 (A20):")
    print(f"  {'group':7s} {'cov+PC IN':>10s} {'OUT':>7s} {'screen IN':>10s} {'OUT':>7s} {'abs port':>9s} {'oracle IN':>10s} {'OUT':>7s} {'abs port':>9s}")
    for nm, r in summary.items():
        print(f"  {nm:7s} {r['abs_in_cov+PC']:10.4f} {r['abs_out_cov+PC']:7.4f} {r['abs_in_+SNP-screen']:10.4f} "
              f"{r['abs_out_+SNP-screen']:7.4f} {r['abs_portability_screen']:9.2f} {r['abs_in_ORACLE']:10.4f} "
              f"{r['abs_out_ORACLE']:7.4f} {r['abs_portability_oracle']:9.2f}")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL':5s} {k}")
    out = {"config": a.config, "seeds": seeds, "hide_causal": a.hide_causal,
           "min_train_maf": a.min_train_maf,
           "dropped_snps_causal": {f"{s}:{k}:{names[g] if k == 'OUT' else g}": v
                                   for (s, k, g), v in dropped.items()},
           "preregistration": "PREREGISTRATION.md A11",
           "summary": summary, "per_seed": {f"{s}:{names[g]}": v for (s, g), v in per.items()},
           "checks": checks}
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"saved {a.out}")
    return 0 if all(checks.values()) else 1     # like gpu.controls: a failed check is exit 1


if __name__ == "__main__":
    sys.path.insert(0, ".")
    sys.exit(main())
