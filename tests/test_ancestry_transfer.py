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
