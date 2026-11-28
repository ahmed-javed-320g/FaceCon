"""A9: a two-stage screen that finds interacting SNP pairs without being told them.

Frozen in PREREGISTRATION.md A9 (2026-11-28) before any result existed.

Stage 1 keeps the top K1 SNPs of the existing 1-df screen. Stage 2 scores every pair
among them on the training split by the sum over shape dimensions of corr^2(product,
shape residual) and keeps the top P_MAX pairs. The row `+SNP-screen-PAIR` is ridge on
[the +SNP-screen-NA columns, then the top p pair products]; k, p and alpha are chosen on
validation, and p = 0 nests +SNP-screen-NA. Both stages are inside the permutation and
null-share controls, because `ladder` calls this with its own permuted matrices.

    python -m gpu.pair_screen --config config/na_epi.yaml --out gpu/pair_screen_epi.json

Simulated faces throughout: every number is a property of the pipeline.
"""
from __future__ import annotations

import argparse, json, sys, time
import numpy as np

K1 = 300                          # SNPs kept by stage 1
P_MAX = 300                       # pairs kept by stage 2
P_GRID = [0, 25, 75, 150, 300]    # pair columns tried on validation
N_TOP_PRECISION = 75              # precision is measured on the top 75 pairs (75 are planted)


def _std(X, tr):
    return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9)


def score_pairs(A, Yn):
    """All pairs among the columns of A (train rows): sum_d corr^2(a_i * a_j, y_d)."""
    n, m = A.shape
    A = (A - A.mean(0)) / (A.std(0) + 1e-9)
    I, J, S = [], [], []
    for i in range(m - 1):
        Pm = A[:, i:i + 1] * A[:, i + 1:]
        Pm = (Pm - Pm.mean(0)) / (Pm.std(0) + 1e-9)
        S.append((((Pm.T @ Yn) / n) ** 2).sum(1))
        I.append(np.full(m - 1 - i, i)); J.append(np.arange(i + 1, m))
    return np.concatenate(I), np.concatenate(J), np.concatenate(S)


def pair_row(Zr, Rb, Yn, base, B, tr, va, te, score, Xna, perm, resid_snps, D, hide_causal):
    from gpu.controls import ALPHAS, KS_NA, r2
    top1 = np.asarray(score[:K1])
    I, J, S = score_pairs(Zr[tr][:, top1], Yn)
    order = np.argsort(-S)[:P_MAX]
    sel = np.stack([top1[I[order]], top1[J[order]]], 1)      # SNP indices, best pair first

    # features: products of the real people's residualised dosages, residualised on
    # cov+PC, then permuted with the same rows as every other SNP feature
    # only the selected columns are un-permuted: a full copy of Zr is ~2 GB on 1000 Genomes
    Za, Zb = Zr[:, sel[:, 0]], Zr[:, sel[:, 1]]
    if perm is not None:
        inv = np.argsort(perm)
        Za, Zb = Za[inv], Zb[inv]
    T = Za * Zb
    T = resid_snps(_std(T, tr))
    if perm is not None:
        T = T[perm]

    best = (-1e9, None)
    Ytr = Rb[tr]
    for k in [k for k in KS_NA if k <= Xna.shape[1]]:
        Ka = Xna[:, :k] @ Xna[tr, :k].T                           # all rows x train
        for p in P_GRID:
            Kp = Ka + (T[:, :p] @ T[tr, :p].T if p else 0.0)
            Ktt = Kp[tr]
            for a in ALPHAS:
                A_ = np.linalg.solve(Ktt + a * np.eye(len(tr)), Ytr)
                v = r2(B[va], base[va] + Kp[va] @ A_)
                if v > best[0]:
                    best = (v, (k, p, a))
    k, p, a = best[1]
    Kp = Xna[:, :k] @ Xna[tr, :k].T + (T[:, :p] @ T[tr, :p].T if p else 0.0)
    pred = base[te] + Kp[te] @ np.linalg.solve(Kp[tr] + a * np.eye(len(tr)), Ytr)

    info = {"k": int(k), "p": int(p), "alpha": float(a)}
    causal = np.asarray(D["causal"])
    info["stage1_causal_recall"] = float(np.isin(causal, top1).mean())
    if D.get("pairs") is not None:
        true = {tuple(sorted(x)) for x in causal[np.asarray(D["pairs"])].tolist()}
        both_in = sum(1 for i, j in true if i in set(top1) and j in set(top1))
        found = [tuple(sorted(x)) in true for x in sel[:N_TOP_PRECISION].tolist()]
        info.update({"n_true_pairs": len(true), "true_pairs_reachable": int(both_in),
                     "precision_top75": float(np.mean(found)),
                     "chance_rate": float(len(true) / (K1 * (K1 - 1) / 2))})
    return pred, info


def main():
    from gpu.controls import load_config, make_data, ladder, r2, boot_ci, arch_active
    from scipy import stats
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = [int(cfg["seed"]) + i for i in range(a.seeds)]
    rows = ["cov+PC", "+SNP-screen", "+SNP-screen-NA", "+SNP-screen-PAIR", "ORACLE", "ORACLE-NA"]
    res = {r: [] for r in rows}
    gap, perm_d, infos = [], [], []
    t0 = time.time()
    planted = None
    for s in seeds:
        D = make_data(cfg, s)
        # planted means a non-zero interaction share: DOM stores pairs with zero weight
        planted = D.get("pairs") is not None and float((D.get("arch") or {}).get("epistasis_frac", 0) or 0) > 0
        P, bt, info = ladder(D, do_pca256=False, na_rows=True, pair_rows=True)
        for r in rows:
            res[r].append(r2(bt, P[r]) - r2(bt, P["cov+PC"]))
        lo, hi = boot_ci(bt, P["+SNP-screen-PAIR"], P["+SNP-screen-NA"], seed=s)
        gap.append((res["+SNP-screen-PAIR"][-1] - res["+SNP-screen-NA"][-1], lo, hi))
        infos.append(info["screen_pair"])
        Pp, _, _ = ladder(D, do_pca256=False, permute_seed=s, na_rows=True, pair_rows=True)
        lo, hi = boot_ci(bt, Pp["+SNP-screen-PAIR"], Pp["cov+PC"], seed=s)
        perm_d.append((r2(bt, Pp["+SNP-screen-PAIR"]) - r2(bt, Pp["cov+PC"]), lo, hi))
        print(f"seed {s} ({time.time()-t0:.0f}s) PAIR-NA {gap[-1][0]:+.4f} "
              f"perm {perm_d[-1][0]:+.4f} {info['screen_pair']}", flush=True)
    null = []
    for s in seeds[:3]:
        D = make_data(cfg, s, share=0.0)
        P, bt, _ = ladder(D, do_pca256=False, na_rows=True, pair_rows=True)
        null.append(r2(bt, P["+SNP-screen-PAIR"]) - r2(bt, P["cov+PC"]))

    g = np.array(gap); pdm = np.array(perm_d)
    m, se = g[:, 0].mean(), g[:, 0].std(ddof=1) / np.sqrt(len(g))
    tq = stats.t.ppf(0.975, len(g) - 1)
    t_int = (float(m - tq * se), float(m + tq * se))
    checks = {
        "P1 permuted: no CI above 0 and |mean| <= 0.005":
            bool(np.all(pdm[:, 1] <= 0) and abs(pdm[:, 0].mean()) <= 0.005),
        "P2 null share: |mean| <= 0.01": bool(abs(np.mean(null)) <= 0.01),
    }
    if planted:
        prec = [i["precision_top75"] for i in infos]
        checks["P4 precision of top 75 >= 10x chance in every cohort"] = bool(
            all(p >= 10 * i["chance_rate"] for p, i in zip(prec, infos)))
        checks["Primary: t interval of PAIR - NA above 0 (decisive on EPI)"] = bool(t_int[0] > 0)
    else:
        checks["P3 no pair planted: |mean(PAIR - NA)| <= 0.01"] = bool(abs(m) <= 0.01)

    print(f"\n{a.config}: gain over cov+PC, mean over {len(seeds)} cohorts")
    for r in rows[1:]:
        print(f"  {r:17s} {np.mean(res[r]):+.4f}")
    print(f"  PAIR - NA         {m:+.4f}  t95 [{t_int[0]:+.4f}, {t_int[1]:+.4f}]")
    print(f"  permuted PAIR     {pdm[:,0].mean():+.4f}   null-share PAIR {np.mean(null):+.4f}")
    if planted:
        print(f"  precision top75   {np.mean(prec):.3f}  (chance {infos[0]['chance_rate']:.4f}); "
              f"reachable pairs {np.mean([i['true_pairs_reachable'] for i in infos]):.1f}"
              f"/{infos[0]['n_true_pairs']}")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL':5s} {k}")
    out = {"config": a.config, "seeds": seeds, "preregistration": "PREREGISTRATION.md A9",
           "K1": K1, "P_MAX": P_MAX, "P_GRID": P_GRID, "planted_pairs": bool(planted),
           "gain_mean": {r: float(np.mean(res[r])) for r in rows[1:]},
           "gain_per_cohort": {r: res[r] for r in rows[1:]},
           "pair_minus_na": g.tolist(), "pair_minus_na_mean": float(m), "pair_minus_na_t95": t_int,
           "permuted_pair": pdm.tolist(), "null_share_pair": null, "pair_info": infos,
           "checks": checks, "nonadditive_config": bool(arch_active(cfg))}
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"saved {a.out}")
    return 0 if all(checks.values()) else 1     # like gpu.controls: a failed check is exit 1


if __name__ == "__main__":
    sys.path.insert(0, ".")
    sys.exit(main())
