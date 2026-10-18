import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from saneclip.probes import logreg_fit, ridge_fit_predict


def _data(n=3000, d=64, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = (X @ w + rng.normal(scale=2.0, size=n) > 0).astype(int)
    Y = X @ rng.normal(size=(d, 5)) + rng.normal(scale=0.5, size=(n, 5))
    return X, y, Y


def test_ridge_matches_sklearn():
    X, _, Y = _data()
    ref = Ridge(alpha=3.0).fit(X[:2000], Y[:2000]).predict(X[2000:])
    got = ridge_fit_predict(X[:2000], Y[:2000], X[2000:], alpha=3.0)
    assert np.allclose(ref, got, atol=1e-4)


def test_logreg_matches_sklearn_decision_and_auroc():
    X, y, _ = _data()
    for C in (0.1, 10.0):
        ref = LogisticRegression(C=C, max_iter=5000).fit(X[:2000], y[:2000])
        dec = logreg_fit(X[:2000], y[:2000], C=C)(X[2000:])
        r = ref.decision_function(X[2000:])
        assert np.corrcoef(dec, r)[0, 1] > 0.999
        assert abs(roc_auc_score(y[2000:], dec) - roc_auc_score(y[2000:], r)) < 2e-3
