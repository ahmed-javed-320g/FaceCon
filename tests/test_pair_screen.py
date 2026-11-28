"""A9 pair screen: the scorer finds a planted product; the row runs and nests the NA row."""
import numpy as np

from gpu.pair_screen import score_pairs, P_GRID


def test_score_pairs_ranks_the_planted_product_first():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(2000, 40))
    y = A[:, 3] * A[:, 17] + 0.5 * rng.normal(size=2000)
    Y = np.c_[y, rng.normal(size=2000)]
    Y = (Y - Y.mean(0)) / Y.std(0)
    I, J, S = score_pairs(A, Y)
    b = int(np.argmax(S))
    assert (I[b], J[b]) == (3, 17)
    assert len(S) == 40 * 39 // 2


def test_pair_grid_nests_the_na_row():
    assert P_GRID[0] == 0


def test_pair_row_runs_on_a_small_epistasis_cohort():
    # smoke run on 400 people: checks plumbing only, its numbers mean nothing
    from gpu.controls import load_config, make_data, ladder
    cfg = load_config("config/na_epi.yaml")
    D = make_data(cfg, 1, n=400)
    P, bt, info = ladder(D, do_pca256=False, na_rows=True, pair_rows=True)
    assert P["+SNP-screen-PAIR"].shape == bt.shape
    i = info["screen_pair"]
    assert i["p"] in P_GRID and 0.0 <= i["precision_top75"] <= 1.0
    Pp, _, _ = ladder(D, do_pca256=False, permute_seed=1, na_rows=True, pair_rows=True)
    assert np.isfinite(Pp["+SNP-screen-PAIR"]).all()
