"""A11 splits: OUT never trains on the held-out group; IN scores everyone once; sizes match."""
import numpy as np

from gpu.ancestry_transfer import plan_splits, N_FOLDS


def test_plan_splits():
    anc = np.repeat([0, 1, 2, 3], [700, 350, 500, 600])
    runs, n_tr = plan_splits(anc, 7)
    ins = [r for r in runs if r[3][0] == "IN"]
    outs = [r for r in runs if r[3][0] == "OUT"]
    assert len(ins) == N_FOLDS and len(outs) == 4
    scored = np.concatenate([r[2] for r in ins])
    assert np.array_equal(np.sort(scored), np.arange(len(anc)))       # everyone scored once
    for tr, va, te, _ in runs:
        assert len(tr) == n_tr
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    for tr, va, te, (_, g) in outs:
        assert (anc[tr] != g).all() and (anc[va] != g).all() and (anc[te] == g).all()


def test_maf_filter_drops_invariant_snps_and_remaps_causal():
    from gpu.ancestry_transfer import maf_filter
    G = np.zeros((10, 6), np.float32)
    G[:, 1] = [0, 1, 0, 2, 1, 0, 1, 0, 0, 1]         # varies in training
    G[8:, 2] = 2                                      # varies only outside training
    G[:, 4] = [1] * 10                                # MAF 0.5
    G[:, 5] = [2] * 9 + [1]                           # MAF 0.05 overall, 0 on the training rows
    tr = np.arange(8)
    keep, c = maf_filter(G, np.array([1, 2, 4, 5]), tr, 0.01)
    assert keep.tolist() == [1, 4]
    assert c.tolist() == [0, 1]                       # causal 1 -> col 0, causal 4 -> col 1
