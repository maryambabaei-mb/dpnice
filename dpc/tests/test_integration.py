"""funcdpc as a --cf-method: the contract the three drivers rely on."""
import numpy as np
import pytest

from dataloader import artifacts
from dpc.integration import CF_METHOD, DEFAULT_K, build_explainer, describe


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = np.column_stack([
        rng.integers(0, 3, 60),          # categorical, codes 0-2
        rng.integers(18, 70, 60),        # numeric
        rng.integers(0, 2, 60),          # categorical
        rng.integers(0, 10, 60),         # numeric
    ]).astype(float)
    y = (X[:, 1] + 3 * X[:, 3] > 50).astype(int)

    def predict_fn(Z):
        p = 1 / (1 + np.exp(-(np.asarray(Z)[:, 1] + 3 * np.asarray(Z)[:, 3] - 50) / 5))
        return np.column_stack([1 - p, p])

    return X, y, predict_fn, [0, 2], [1, 3]


def test_label_slots_in_without_touching_artifacts():
    label = artifacts.combination_label(CF_METHOD, 1.0, DEFAULT_K, artifacts.NO_VALUE)
    assert label == "funcdpc_epsilon_1.0_k_8"
    parsed = artifacts.parse_combination_label(label)
    assert parsed == {"cf_method": "funcdpc", "epsilon": "1.0", "k": "8",
                      "epsilon_split": artifacts.NO_VALUE}


def test_build_explainer_spends_the_budget_once(toy):
    X, y, f, cat, num = toy
    ex = build_explainer(f, X, y, cat, num, epsilon=1.0, K=4, seed=0)
    assert ex.privacy["epsilon"] == 1.0
    assert ex.privacy["trust_radius_source"].startswith("a priori")
    assert ex.optimization == "none"           # what LockedExplainer inspects
    cf = ex.explain(X[:1].copy(), target_class="other")   # no budget argument
    assert cf is None or cf.shape == (1, X.shape[1])


def test_describe_records_the_release(toy):
    X, y, f, cat, num = toy
    ex = build_explainer(f, X, y, cat, num, epsilon=0.5, K=4, seed=1)
    info = describe(ex)
    assert info["hidden_width"] == 4
    assert info["trust_radius"] == pytest.approx(1.0 / 2.0)   # 1/sqrt(max(4, 4))
    assert 0.0 <= info["reconstruction_mse"] <= 1.0
    assert info["n_prototypes"] == 2


def test_rejects_a_missing_or_zero_budget(toy):
    X, y, f, cat, num = toy
    for bad in (None, 0.0, -1.0):
        with pytest.raises(ValueError):
            build_explainer(f, X, y, cat, num, epsilon=bad)


def test_y_train_is_optional(toy):
    X, _, f, cat, num = toy
    ex = build_explainer(f, X, None, cat, num, epsilon=1.0, K=4, seed=0)
    assert len(ex.prototypes) == 2


def test_release_round_trips_through_the_artifact(toy, tmp_path):
    from dpc import artifact as store
    X, y, f, cat, num = toy
    ex = build_explainer(f, X, y, cat, num, epsilon=1.0, K=4, seed=0)
    path = store.save(ex, tmp_path / "dpc.joblib")
    back = store.load(path, f)
    # the release is the same object: same noisy coefficients, weights, prototypes
    assert np.allclose(back.noisy_coefficients.hess, ex.noisy_coefficients.hess)
    assert np.allclose(back.ae.W, ex.ae.W)
    assert back.signature() == ex.signature()
    assert back.privacy == ex.privacy
    # and it explains again -- predict_fn and the metric were reattached
    q = X[:1].copy()
    assert back.distance_metric is not None
    cf = back.explain(q)
    assert cf is None or cf.shape == (1, X.shape[1])


def test_obtain_loads_the_saved_release_and_refuses_a_mismatch(toy, tmp_path):
    from dpc.integration import obtain_explainer
    X, y, f, cat, num = toy
    common = dict(dataset="toy", model_name="RF", seed=0, predict_fn=f, X_train=X,
                  y_train=y, cat_feat=cat, num_feat=num, artifact_dir=tmp_path)
    ex1, src1 = obtain_explainer(epsilon=1.0, K=4, **common)
    ex2, src2 = obtain_explainer(epsilon=1.0, K=4, **common)
    assert (src1, src2) == ("fitted+saved", "loaded")
    assert np.allclose(ex1.ae.W, ex2.ae.W)
    # a different K is a different release: its own file, not a substitution
    _, src3 = obtain_explainer(epsilon=1.0, K=3, **common)
    assert src3 == "fitted+saved"
    # a file whose contents disagree with the request is refused
    from dpc import artifact as store
    path = store.dpc_path("toy", "RF", 0, 1.0, 4, tmp_path)
    store.save(build_explainer(f, X[:30], y[:30], cat, num, epsilon=1.0, K=4, seed=0), path)
    with pytest.raises(RuntimeError, match="n_train"):
        obtain_explainer(epsilon=1.0, K=4, **common)


# -- version 2: corrected sensitivity, noisy prototypes ---------------------
def test_budget_is_split_and_adds_up(toy):
    X, y, f, cat, num = toy
    ex = build_explainer(f, X, y, cat, num, epsilon=2.0, K=4, seed=0)
    p = ex.privacy
    assert p["mechanism_version"] == 2
    assert p["epsilon_autoencoder"] + p["epsilon_prototypes"] == pytest.approx(2.0)
    assert p["epsilon_prototypes"] == pytest.approx(0.5)          # default share 0.25
    from dpc.functional import sensitivity
    assert p["sensitivity_autoencoder"] == pytest.approx(sensitivity(X.shape[1], 4))
    assert p["sensitivity_prototypes"] == pytest.approx(2 * 4 + 2)


def test_prototypes_are_noisy_not_the_exact_class_means(toy):
    """Eq. 14's exact mean of training encodings is a non-private statistic."""
    X, y, f, cat, num = toy
    ex = build_explainer(f, X, y, cat, num, epsilon=1.0, K=4, seed=0)
    H = ex.ae.encode(ex.scaler.transform(X))
    for s, proto in ex.prototypes.items():
        exact = H[y == s].mean(axis=0)
        assert not np.allclose(proto, exact)
        assert np.all((proto >= 0) & (proto <= 1))


def test_prototype_classes_come_from_the_model_not_the_data(toy):
    """Every class the model outputs gets a prototype, even one absent from D."""
    X, _, f, cat, num = toy

    def three(Z):
        p = f(Z)
        return np.column_stack([p, np.zeros(len(p))])          # class 2 never predicted

    ex = build_explainer(three, X, None, cat, num, epsilon=1.0, K=4, seed=0)
    assert sorted(ex.prototypes) == [0, 1, 2]


def test_bad_proto_share_is_refused(toy):
    X, y, f, cat, num = toy
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            build_explainer(f, X, y, cat, num, epsilon=1.0, K=4, seed=0, proto_share=bad)


def test_a_version_1_release_is_never_loaded(toy, tmp_path):
    """Old (non-private) artifacts: different file name, and refused if found."""
    from dpc import artifact as store
    from dpc.integration import obtain_explainer
    X, y, f, cat, num = toy
    assert store.dpc_path("toy", "RF", 0, 1.0, 4, tmp_path).name.startswith("dpc2_")
    old = build_explainer(f, X, y, cat, num, epsilon=1.0, K=4, seed=0)
    old.privacy.pop("mechanism_version")                 # what a v1 file looks like
    store.save(old, store.dpc_path("toy", "RF", 0, 1.0, 4, tmp_path))
    with pytest.raises(RuntimeError, match="mechanism_version"):
        obtain_explainer(dataset="toy", model_name="RF", seed=0, predict_fn=f, X_train=X,
                         y_train=y, cat_feat=cat, num_feat=num, artifact_dir=tmp_path,
                         epsilon=1.0, K=4)
