import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier


@pytest.fixture(scope="session")
def toy_data():
    """Mixed numeric/categorical binary problem with a clean signal."""
    rng = np.random.default_rng(0)
    n = 400
    num0 = rng.normal(50, 10, n)          # feature 0: numeric
    num1 = rng.uniform(0, 1, n)           # feature 1: numeric
    cat2 = rng.integers(0, 3, n)          # feature 2: categorical
    cat3 = rng.integers(0, 2, n)          # feature 3: categorical
    logit = 0.08 * (num0 - 50) + 2.0 * num1 + 0.8 * cat3 - 1.0
    y = (logit + rng.normal(0, 0.3, n) > 0).astype(int)
    X = np.c_[num0, num1, cat2, cat3].astype(np.float64)
    return X, y, [2, 3], [0, 1]


@pytest.fixture(scope="session")
def fitted(toy_data):
    X, y, cat_feat, num_feat = toy_data
    model = RandomForestClassifier(n_estimators=60, random_state=0).fit(X, y)
    bounds = {0: (0.0, 100.0), 1: (0.0, 1.0)}
    return dict(
        X=X, y=y, cat_feat=cat_feat, num_feat=num_feat,
        predict_fn=model.predict_proba, bounds=bounds,
    )
