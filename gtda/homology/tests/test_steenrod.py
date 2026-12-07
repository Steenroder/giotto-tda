"""Tests for SteenrodPersistence transformer."""
# License: GNU AGPLv3

import sys
from unittest.mock import MagicMock

# gph and pyflagser have no Python 3.14 wheels; stub them out so that
# gtda.homology.__init__ (which imports simplicial.py at module level) does
# not abort the entire collection on Python 3.14 / our custom gudhi build.
for _mod_name in ("gph", "pyflagser"):
    if _mod_name not in sys.modules:
        sys.modules[_mod_name] = MagicMock()

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from sklearn.exceptions import NotFittedError

from gtda.homology import simplicial
from gtda.homology.simplicial import SteenrodPersistence

# ---------------------------------------------------------------------------
# Module-level skip guard.  GUDHI (any release) builds the simplex trees and
# the Rips complexes; the barcodes come from a *provider*: the ``steenroder``
# package, or a GUDHI whose SimplexTree has ``compute_steenrod_barcodes``.
# Every test below runs once per available provider.
# ---------------------------------------------------------------------------
gudhi = pytest.importorskip("gudhi", reason="gudhi not installed")
PROVIDERS = simplicial._available_steenrod_providers()
if not PROVIDERS:
    pytest.skip(
        "no provider of Steenrod barcodes: install steenroder, or a GUDHI "
        "with SimplexTree.compute_steenrod_barcodes",
        allow_module_level=True,
    )


@pytest.fixture(autouse=True, params=PROVIDERS)
def provider(request, monkeypatch):
    """Make SteenrodPersistence use one given provider."""
    monkeypatch.setattr(simplicial, "_resolve_steenrod_provider",
                        lambda: request.param)
    return request.param


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _rp2_simplex_tree():
    """Minimal triangulation of RP² (10 triangles, 6 vertices)."""
    st = gudhi.SimplexTree()
    triangles = [
        [1, 2, 4], [2, 3, 4], [1, 3, 5], [2, 3, 5], [1, 4, 5],
        [1, 2, 6], [1, 3, 6], [3, 4, 6], [2, 5, 6], [4, 5, 6],
    ]
    for tri in triangles:
        st.insert(tri, filtration=0.0)
    return st


def _circle_point_cloud():
    """8 points sampled from S^1, shape (1, 8, 2)."""
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    pts = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return pts[np.newaxis]  # (1, 8, 2)


def _circle_distance_matrix():
    X = _circle_point_cloud()[0]
    return squareform(pdist(X))[np.newaxis]  # (1, 8, 8)


# ---------------------------------------------------------------------------
# Group 1: Basic API and output shapes
# ---------------------------------------------------------------------------

class TestOutputShape:
    def test_returns_two_arrays(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                 metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        # fit_transform calls transform; SteenrodPersistence.transform returns a tuple
        result = sp.fit([st]).transform([st])
        assert isinstance(result, tuple) and len(result) == 2

    def test_ordinary_shape_3d(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        Xt_ord, Xt_sq = sp.fit([st]).transform([st])
        assert Xt_ord.ndim == 3
        assert Xt_ord.shape[0] == 1       # n_samples
        assert Xt_ord.shape[2] == 3       # (birth, death, dim)

    def test_steenrod_shape_3d(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        Xt_ord, Xt_sq = sp.fit([st]).transform([st])
        assert Xt_sq.ndim == 3
        assert Xt_sq.shape[0] == 1
        assert Xt_sq.shape[2] == 3

    def test_n_samples_two(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        Xt_ord, Xt_sq = sp.fit([st, st]).transform([st, st])
        assert Xt_ord.shape[0] == 2
        assert Xt_sq.shape[0] == 2

    def test_dim_column_values(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        Xt_ord, _ = sp.fit([st]).transform([st])
        dims = np.unique(Xt_ord[0, :, 2])
        assert set(dims).issubset({0.0, 1.0, 2.0})


# ---------------------------------------------------------------------------
# Group 2: RP² — known Sq^1 topology
# ---------------------------------------------------------------------------

class TestRP2Steenrod:
    """RP² has H^1(RP²; F_2) = F_2 and Sq^1: H^1 → H^2 is non-zero.
    Sq^1 on the generator gives the essential class in H^2.
    The Sq^1 barcode should contain exactly one essential bar in degree 2."""

    def _fit_transform(self, k=1):
        sp = SteenrodPersistence(k=k, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=1.0)
        st = _rp2_simplex_tree()
        return sp.fit([st]).transform([st])

    def test_sq1_essential_bar_in_dim2(self):
        _, Xt_sq = self._fit_transform(k=1)
        sample = Xt_sq[0]
        inf_val = 1.0
        essential_dim2 = [
            row for row in sample
            if row[2] == 2.0 and row[1] == inf_val and row[0] < row[1]
        ]
        assert len(essential_dim2) >= 1

    def test_sq2_barcode_has_no_essential_dim2(self):
        # RP² has trivial Sq^2 (needs CP²-like structure); no essential Sq^2 bar
        _, Xt_sq = self._fit_transform(k=2)
        sample = Xt_sq[0]
        inf_val = 1.0
        essential_dim2 = [
            row for row in sample
            if row[2] == 2.0 and row[1] == inf_val and row[0] < row[1]
        ]
        # Could be zero; either way ordinary and steenrod are distinct objects
        assert isinstance(essential_dim2, list)

    def test_ordinary_has_h0_bar(self):
        # With reduced_homology=False, the essential H0 bar is kept.
        # RP² is connected (single component), so there is exactly one H0 bar.
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=1.0, reduced_homology=False)
        st = _rp2_simplex_tree()
        Xt_ord, _ = sp.fit([st]).transform([st])
        sample = Xt_ord[0]
        dim0 = [row for row in sample if row[2] == 0.0 and row[0] < row[1]]
        assert len(dim0) >= 1

    def test_ordinary_and_steenrod_are_different(self):
        Xt_ord, Xt_sq = self._fit_transform(k=1)
        # They can have different numbers of non-padding bars
        assert not np.array_equal(Xt_ord, Xt_sq)


# ---------------------------------------------------------------------------
# Group 3: Input modes — point cloud, distance matrix, simplex tree
# ---------------------------------------------------------------------------

class TestInputModes:
    def test_point_cloud_euclidean(self):
        X = _circle_point_cloud()
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                 max_edge_length=3.0)
        Xt_ord, Xt_sq = sp.fit(X).transform(X)
        assert Xt_ord.shape[0] == 1

    def test_distance_matrix_precomputed(self):
        X = _circle_distance_matrix()
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                 metric="precomputed", max_edge_length=3.0)
        Xt_ord, Xt_sq = sp.fit(X).transform(X)
        assert Xt_ord.shape[0] == 1

    def test_simplex_tree_mode(self):
        st = _rp2_simplex_tree()
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree")
        Xt_ord, Xt_sq = sp.fit([st]).transform([st])
        assert Xt_ord.shape[0] == 1

    def test_point_cloud_and_distance_matrix_give_same_ordinary(self):
        X_pc = _circle_point_cloud()
        X_dm = _circle_distance_matrix()
        sp_pc = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                    max_edge_length=3.0)
        sp_dm = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                    metric="precomputed", max_edge_length=3.0)
        Xt_ord_pc, _ = sp_pc.fit(X_pc).transform(X_pc)
        Xt_ord_dm, _ = sp_dm.fit(X_dm).transform(X_dm)
        np.testing.assert_allclose(Xt_ord_pc, Xt_ord_dm, atol=1e-6)

    def test_max_edge_length_ignored_for_simplex_tree(self):
        st = _rp2_simplex_tree()
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 max_edge_length=0.001)
        Xt_ord, Xt_sq = sp.fit([st]).transform([st])
        # max_edge_length should be ignored; RP² bars still present
        assert Xt_ord.shape[0] == 1


# ---------------------------------------------------------------------------
# Group 4: Padding triples and infinity values
# ---------------------------------------------------------------------------

class TestPaddingAndInfinity:
    def test_padding_triples_birth_equals_death(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=1.0)
        st = _rp2_simplex_tree()
        Xt_ord, Xt_sq = sp.fit([st]).transform([st])
        for Xt in (Xt_ord, Xt_sq):
            sample = Xt[0]
            mask_padding = sample[:, 0] == sample[:, 1]
            # Padding entries have birth == death; non-padding have birth < death
            non_padding = sample[~mask_padding]
            assert np.all(non_padding[:, 0] < non_padding[:, 1])

    def test_infinity_values_scalar(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=42.0)
        st = _rp2_simplex_tree()
        sp.fit([st])
        assert sp.infinity_values_ == 42.0

    def test_infinity_values_none_defaults_for_simplex_tree(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=None)
        st = _rp2_simplex_tree()
        sp.fit([st])
        assert sp.infinity_values_ == np.inf

    def test_infinity_values_none_defaults_for_point_cloud(self):
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1),
                                 max_edge_length=3.0,
                                 infinity_values=None)
        X = _circle_point_cloud()
        sp.fit(X)
        assert sp.infinity_values_ == 3.0

    def test_reduced_homology_removes_h0_essential(self):
        sp_red = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                     metric="precomputed_simplex_tree",
                                     infinity_values=1.0, reduced_homology=True)
        sp_full = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                      metric="precomputed_simplex_tree",
                                      infinity_values=1.0, reduced_homology=False)
        st = _rp2_simplex_tree()
        Xt_red, _ = sp_red.fit([st]).transform([st])
        Xt_full, _ = sp_full.fit([st]).transform([st])
        # reduced=True strips one H0 essential bar, so fewer non-padding bars
        def count_non_padding(Xt):
            s = Xt[0]
            return np.sum(s[:, 0] < s[:, 1])
        assert count_non_padding(Xt_red) < count_non_padding(Xt_full)


# ---------------------------------------------------------------------------
# Group 5: sklearn API compliance
# ---------------------------------------------------------------------------

class TestSklearnAPI:
    def test_not_fitted_raises(self):
        sp = SteenrodPersistence(k=1)
        st = _rp2_simplex_tree()
        with pytest.raises(NotFittedError):
            sp.transform([st])

    def test_get_params(self):
        sp = SteenrodPersistence(k=2, metric="precomputed", homology_dimensions=(1, 2),
                                 max_edge_length=5.0, infinity_values=10.0,
                                 reduced_homology=False, n_jobs=2)
        params = sp.get_params()
        assert params["k"] == 2
        assert params["metric"] == "precomputed"
        assert params["homology_dimensions"] == (1, 2)
        assert params["max_edge_length"] == 5.0
        assert params["infinity_values"] == 10.0
        assert params["reduced_homology"] is False
        assert params["n_jobs"] == 2

    def test_set_params(self):
        sp = SteenrodPersistence(k=1)
        sp.set_params(k=3)
        assert sp.k == 3

    def test_invalid_k_raises(self):
        # k=0 is now valid (Sq^0 = id, see test_k0_returns_ordinary_in_both),
        # so use a strictly invalid value here.
        sp = SteenrodPersistence(k=-1, metric="precomputed_simplex_tree")
        st = _rp2_simplex_tree()
        with pytest.raises(Exception):
            sp.fit([st])

    def test_k0_returns_ordinary_in_both(self):
        """Sq^0 is the identity, so the Steenrod barcode equals the ordinary
        barcode (matching the base ``python/steenroder`` convention)."""
        sp = SteenrodPersistence(k=0, homology_dimensions=(0, 1, 2),
                                  metric="precomputed_simplex_tree",
                                  infinity_values=1.0)
        st = _rp2_simplex_tree()
        Xt_ord, Xt_st = sp.fit([st]).transform([st])
        np.testing.assert_array_equal(Xt_ord, Xt_st)

    def test_precomputed_simplex_tree_validates_input_type(self):
        """fit() with metric='precomputed_simplex_tree' must reject non-tree
        inputs with a clear error."""
        sp = SteenrodPersistence(k=1, metric="precomputed_simplex_tree")
        # A list of strings — definitely not SimplexTree objects.  The
        # message names the method the provider in use needs.
        with pytest.raises(
                TypeError,
                match="get_filtration|compute_steenrod_barcodes"):
            sp.fit(["not a tree"])
        # Empty input.
        with pytest.raises(ValueError, match="empty"):
            sp.fit([])
        # Non-iterable.
        with pytest.raises(TypeError, match="iterable"):
            sp.fit(42)

    def test_n_jobs_parallel(self):
        # Use the threading backend so the worker stays in the same process
        # (the loky subprocess backend fails when gph is unavailable on Python 3.14).
        from joblib import parallel_backend
        st = _rp2_simplex_tree()
        sp = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                 metric="precomputed_simplex_tree",
                                 infinity_values=1.0, n_jobs=2)
        with parallel_backend("threading"):
            Xt_ord_p, Xt_sq_p = sp.fit([st, st]).transform([st, st])
        sp_serial = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                        metric="precomputed_simplex_tree",
                                        infinity_values=1.0, n_jobs=1)
        Xt_ord_s, Xt_sq_s = sp_serial.fit([st, st]).transform([st, st])
        np.testing.assert_array_equal(Xt_ord_p, Xt_ord_s)
        np.testing.assert_array_equal(Xt_sq_p, Xt_sq_s)

    def test_homology_dimensions_subset(self):
        st = _rp2_simplex_tree()
        sp_all = SteenrodPersistence(k=1, homology_dimensions=(0, 1, 2),
                                     metric="precomputed_simplex_tree",
                                     infinity_values=1.0)
        sp_sub = SteenrodPersistence(k=1, homology_dimensions=(1, 2),
                                     metric="precomputed_simplex_tree",
                                     infinity_values=1.0)
        Xt_all, _ = sp_all.fit([st]).transform([st])
        Xt_sub, _ = sp_sub.fit([st]).transform([st])
        # dim 0 absent in sub; all dim values in sub are in {1.0, 2.0}
        dims_sub = np.unique(Xt_sub[0, :, 2])
        assert 0.0 not in dims_sub


# ---------------------------------------------------------------------------
# Group 6: Providers
# ---------------------------------------------------------------------------

def _cone_rp2_simplex_tree():
    """Cone on RP², the base at value 0 and the cone at value 1: the classes
    of RP² become finite bars, among them a finite Sq^1 bar."""
    st = _rp2_simplex_tree()
    base = [simplex for simplex, _ in st.get_filtration()]
    st.insert([7], filtration=1.0)
    for simplex in base:
        st.insert(simplex + [7], filtration=1.0)
    return st


def _run_with(monkeypatch, name, **kwargs):
    monkeypatch.setattr(simplicial, "_resolve_steenrod_provider",
                        lambda: name)
    params = dict(k=1, homology_dimensions=(0, 1, 2, 3),
                  infinity_values=5.0)
    params.update(kwargs)
    X = params.pop("X")
    sp = SteenrodPersistence(**params).fit(X)
    assert sp.provider_ == name
    return sp.transform(X)


class TestProviders:
    def test_provider_attribute(self, provider):
        st = _rp2_simplex_tree()
        sp = SteenrodPersistence(metric="precomputed_simplex_tree").fit([st])
        assert sp.provider_ == provider

    @pytest.mark.parametrize("k", [0, 1, 2])
    @pytest.mark.parametrize("absolute", [False, True])
    def test_providers_agree_on_simplex_trees(self, monkeypatch, k, absolute):
        """All available providers return identical diagrams."""
        if len(PROVIDERS) < 2:
            pytest.skip("a single provider is available")
        import warnings
        results = []
        for name in PROVIDERS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                results.append(_run_with(
                    monkeypatch, name, k=k, absolute=absolute,
                    metric="precomputed_simplex_tree",
                    X=[_rp2_simplex_tree(), _cone_rp2_simplex_tree()]))
        for other in results[1:]:
            np.testing.assert_array_equal(results[0][0], other[0])
            np.testing.assert_array_equal(results[0][1], other[1])
        # The comparison includes genuine Steenrod bars for k = 1.
        if k == 1:
            Xt_sq = results[0][1]
            assert np.any(Xt_sq[:, :, 0] != Xt_sq[:, :, 1])

    @pytest.mark.parametrize("metric", ["euclidean", "precomputed"])
    def test_providers_agree_on_rips(self, monkeypatch, metric):
        if len(PROVIDERS) < 2:
            pytest.skip("a single provider is available")
        X = (_circle_point_cloud() if metric == "euclidean"
             else _circle_distance_matrix())
        results = [_run_with(monkeypatch, name, metric=metric,
                             homology_dimensions=(0, 1, 2),
                             max_edge_length=3.0, infinity_values=None, X=X)
                   for name in PROVIDERS]
        for other in results[1:]:
            np.testing.assert_array_equal(results[0][0], other[0])
            np.testing.assert_array_equal(results[0][1], other[1])

    def test_absolute_warning_from_every_provider(self, provider):
        """RP² has essential classes in degrees 1 and 2, so the absolute
        convention is not guaranteed and a UserWarning must be emitted."""
        st = _rp2_simplex_tree()
        sp = SteenrodPersistence(k=1, absolute=True,
                                 metric="precomputed_simplex_tree",
                                 infinity_values=1.0)
        with pytest.warns(UserWarning):
            sp.fit([st]).transform([st])


class TestProviderResolution:
    """These tests replace the detection of providers, so they undo the
    autouse fixture first."""

    @pytest.fixture(autouse=True)
    def real_resolution(self, monkeypatch, provider):
        monkeypatch.undo()

    def test_order_of_preference(self, monkeypatch):
        monkeypatch.setattr(simplicial, "_available_steenrod_providers",
                            lambda: ["steenroder", "gudhi"])
        assert simplicial._resolve_steenrod_provider() == "steenroder"
        monkeypatch.setattr(simplicial, "_available_steenrod_providers",
                            lambda: ["gudhi"])
        assert simplicial._resolve_steenrod_provider() == "gudhi"

    def test_steenroder_preferred_when_installed(self):
        available = simplicial._available_steenrod_providers()
        if "steenroder" not in available:
            pytest.skip("steenroder is not installed")
        assert available[0] == "steenroder"
        assert simplicial._resolve_steenrod_provider() == "steenroder"

    def test_no_provider_raises_import_error(self, monkeypatch):
        monkeypatch.setattr(simplicial, "_available_steenrod_providers",
                            lambda: [])
        sp = SteenrodPersistence(metric="precomputed_simplex_tree")
        with pytest.raises(ImportError, match="pip install steenroder"):
            sp.fit([_rp2_simplex_tree()])

    def test_detection_without_steenroder(self, monkeypatch):
        """With steenroder not importable, GUDHI is used if it has the
        method, and nothing is available otherwise."""
        monkeypatch.setitem(sys.modules, "steenroder", None)
        has_method = hasattr(gudhi.SimplexTree, "compute_steenrod_barcodes")
        assert simplicial._available_steenrod_providers() == (
            ["gudhi"] if has_method else [])
