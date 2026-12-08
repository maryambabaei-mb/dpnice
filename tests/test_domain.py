"""The public domain: declared bounds, the projection, and who consumes them."""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from dataloader.domain import PublicDomain, is_numeric_declaration, public_domain_for


def fake_dataset(X, cat_feat, num_feat, categories, names, name="toy"):
    return SimpleNamespace(
        name=name, X_train=np.asarray(X, dtype=float), cat_feat=list(cat_feat),
        num_feat=list(num_feat), categories=categories, feature_names=list(names),
    )


@pytest.fixture
def toy():
    # col 0: categorical codes 0-2 (levels "a","b","c"); col 1: integer numeric;
    # col 2: continuous ratio
    rng = np.random.default_rng(0)
    X = np.column_stack([
        rng.integers(0, 3, 40), rng.integers(0, 10, 40), rng.uniform(0, 1, 40)
    ]).astype(float)
    return fake_dataset(X, [0], [1, 2], {0: ["a", "b", "c"]}, ["kind", "count", "ratio"])


DECL = {"kind": ("a", "b", "c"), "count": ("int", 0, 20), "ratio": ("float", 0.0, 1.0)}


def test_declaration_shapes():
    assert is_numeric_declaration(("int", 0, 5))
    assert is_numeric_declaration(("float", 0.0, 1.0))
    assert not is_numeric_declaration(("a", "b", "c"))
    assert not is_numeric_declaration(("1", "2", "3"))   # a level list, not a range


def test_declared_bounds_are_used_not_observed(toy):
    dom = public_domain_for(toy, DECL, warn=False)
    assert dom.all_declared()
    assert dom.num_bounds()[1] == (0.0, 20.0)          # declared 20, observed max is 9
    assert dom.num_sensitivity()[1] == 20.0
    assert dom.integer[1] and not dom.integer[2]
    assert list(dom.cat_domain()[0]) == [0.0, 1.0, 2.0]


def test_undeclared_columns_fall_back_and_say_so(toy):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dom = public_domain_for(toy, {"count": ("int", 0, 20)})
    assert not dom.all_declared()
    assert set(dom.describe()["observed_fallback"]) == {"kind", "ratio"}
    assert dom.num_bounds()[2] == (float(toy.X_train[:, 2].min()), float(toy.X_train[:, 2].max()))
    assert any("no public domain declared" in str(m.message) for m in w)


def test_declared_level_missing_from_codebook_is_reported(toy):
    decl = dict(DECL, kind=("a", "b", "c", "d"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dom = public_domain_for(toy, decl)
    assert dom.unrepresentable == {"kind": ["d"]}
    assert not dom.all_declared()
    assert any("rebuild the dataset artifact" in str(m.message) for m in w)


def test_a_wrong_declaration_is_flagged_not_clipped(toy):
    decl = dict(DECL, count=("int", 0, 5))              # data goes to 9
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dom = public_domain_for(toy, decl)
    assert any("declaration is wrong" in str(m.message) for m in w)
    # the domain still carries the declared bound; nothing about X was touched
    assert dom.high[1] == 5.0


def test_projection_clips_rounds_and_snaps(toy):
    dom = public_domain_for(toy, DECL, warn=False)
    raw = np.array([[1.4, 23.7, 1.7], [-0.3, -2.2, -0.1], [2.6, 4.49, 0.5]])
    out = dom.project(raw)
    assert out.tolist() == [[1.0, 20.0, 1.0], [0.0, 0.0, 0.0], [2.0, 4.0, 0.5]]
    # the continuous column is clipped but never rounded
    assert dom.project(np.array([[0.0, 3.0, 0.37]]))[0, 2] == pytest.approx(0.37)


def test_projection_leaves_in_domain_records_alone(toy):
    dom = public_domain_for(toy, DECL, warn=False)
    assert np.allclose(dom.project(toy.X_train), toy.X_train)


def test_dpnice_takes_the_public_bounds(toy):
    dpnice = pytest.importorskip("dpnice")
    dom = public_domain_for(toy, DECL, warn=False)
    y = (toy.X_train[:, 1] > 4).astype(int)

    def f(Z):
        p = 1 / (1 + np.exp(-(np.asarray(Z)[:, 1] - 4.5)))
        return np.column_stack([1 - p, p])

    ex = dpnice.NICE(f, toy.X_train.copy(), [0], [1, 2], y, optimization="sparsity",
                     random_state=0, public_domain=dom)
    opt = ex.privatiser
    assert opt.public_bounds
    assert opt.num_sensitivity[1] == 20.0                 # declared range, not 9
    assert opt.num_bounds[1] == (0.0, 20.0)
    assert list(opt.cat_domain[0]) == [0.0, 1.0, 2.0]
    # HEOM's numeric scale is the declared span
    assert np.allclose(ex.distance_metric.numeric_distance.scale, [20.0, 1.0])
    # the post-DP clip targets the declared bounds
    hi = max(opt.laplace(19.0, 1, 1e-6) for _ in range(20))
    assert hi <= 20.0


def test_dpc_scaler_takes_the_public_bounds(toy):
    from dpc.scaling import Scaler
    dom = public_domain_for(toy, DECL, warn=False)
    sc = Scaler.fit(toy.X_train, [0], public_domain=dom)
    assert sc.low[1] == 0.0 and sc.span[1] == 20.0        # declared, not observed
    assert sc.low[2] == 0.0 and sc.span[2] == 1.0
    assert list(sc.categories[0]) == [0.0, 1.0, 2.0]
    # round trip of an in-domain record is exact up to the categorical snap
    Z = sc.transform(toy.X_train[:3])
    assert np.allclose(sc.inverse(Z), toy.X_train[:3])


def test_projected_explainer_wraps_and_forwards(toy):
    from aia import ProjectedExplainer
    dom = public_domain_for(toy, DECL, warn=False)

    class Raw:
        optimization = "none"
        optimizer = "the-optimizer"
        def explain(self, X, target_class="other", **kw):
            return np.array([[1.4, 23.7, 0.5]])

    pe = ProjectedExplainer(Raw(), dom)
    out = pe.explain(np.zeros((1, 3)))
    assert out.tolist() == [[1.0, 20.0, 0.5]]
    assert pe.n_projected == 1
    assert pe.optimization == "none" and pe.optimizer == "the-optimizer"
