import numpy as np

from ovtas.ovtas_v4_7 import TransductivePrototypes, collect_evidence


def _video(rng, order, length=30, dim=16, centers=None):
    X = np.vstack([centers[k] + 0.05 * rng.standard_normal((length, dim)) for k in order])
    S = np.vstack([np.eye(len(centers))[k] + 0.8 * rng.standard_normal((length, len(centers))) for k in order])
    return X, S


def test_prototypes_fix_noisy_text_scores():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((3, 16))
    videos = [_video(rng, rng.permutation(3), centers=centers) for _ in range(8)]
    ev = [collect_evidence(X, S, [0, 1, 2]) for X, S in videos]
    tp = TransductivePrototypes(ev)
    X, S = videos[0]
    gt = np.concatenate([[k] * 30 for k in np.argmax([[np.dot(x, c) for c in centers] for x in X[::30]], 1)])
    before = np.mean(np.argmax(S, 1) == gt)
    after = np.mean(np.argmax(tp.adapt(X, S, exclude=0), 1) == gt)
    assert after > before


def test_leave_one_out_and_incoherent_labels():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 8)); S = rng.standard_normal((50, 3))
    tp = TransductivePrototypes([collect_evidence(X, S, [0, 1, 2])])
    assert np.allclose(tp.adapt(X, S, exclude=0), S)          # only evidence is its own -> unchanged
    noise = [collect_evidence(rng.standard_normal((50, 8)), rng.standard_normal((50, 3)), [0, 1, 2]) for _ in range(30)]
    out = TransductivePrototypes(noise).adapt(X, S)
    assert np.abs(out - S).mean() < 0.5                        # random evidence -> low coherence, small change
