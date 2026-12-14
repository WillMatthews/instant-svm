import numpy as np

from experiments.v5_candidate import fit_policy, shifts
from experiments.v5_eval import fit_thresholds


def test_policy_round_trip(tmp_path):
    rng = np.random.default_rng(132)
    n = 50
    bg = rng.normal(size=(256, 16))
    w = rng.normal(size=(n, 16))
    b = rng.normal(size=n)
    data = {
        "scores": rng.normal(size=(n, 6)) + b[:, None],
        "labels": np.tile([1, 1, 1, 0, 0, 0], (n, 1)),
        "groups": np.arange(n),
        "weights": w,
        "bias": b,
        "background": w @ bg.T + b[:, None],
        "background_vectors": bg,
    }
    info, expected, _ = fit_thresholds(data, data)
    for method, ref in expected.items():
        rule = fit_policy(data, {**info, "selected": method})
        np.savez(tmp_path / "policy.npz", **rule, intercept=-0.9, slope=1.2)
        with np.load(tmp_path / "policy.npz", allow_pickle=False) as f:
            np.testing.assert_allclose(shifts(f, w, b), ref, atol=1e-6)
