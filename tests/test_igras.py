import unittest
import warnings
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from tmpinvi import tmpinvi
from igras import igras, gras, IGRASInputError


def check(g, rows, cols, expected):
    assert_allclose(g.x, expected, atol=1e-10, rtol=0)
    def gaps(lines, targets):
        return np.array([float(abs(sum(map(Fraction, line)) - Fraction(b)))
                         for line, b in zip(lines, targets)])
    dr = gaps(g.x, rows)
    dc = gaps(g.x.T, cols)
    # No fixed cell in these examples exceeds its targets or free cells.
    cells = abs(g.x)
    size_r = np.maximum(1, np.maximum(np.abs(rows), cells.max(1)))
    size_c = np.maximum(1, np.maximum(np.abs(cols), cells.max(0)))
    scaled = max(max(dr / size_r), max(dc / size_c))
    assert g.converged and scaled <= 1e-12
    assert_allclose([g.error, g.row_error, g.col_error],
                    [scaled, max(dr), max(dc)])
    return np.max(abs(g.x - expected)), max(max(dr), max(dc)), scaled


class TestBalance(unittest.TestCase):
    def test_reference(self):
        examples = [
            ([[4, -1, 3], [1, -5, -2]], [13.75, -8.5], [8.5, -5.25, 2],
             [[8, -.25, 6], [.5, -5, -4]]),
            ([[4, -1, 3], [1, 5, -2]], [13.75, 1.5], [8.5, 4.75, 2],
             [[8, -.25, 6], [.5, 5, -4]]),
            ([[1, 0, 2], [3, 4, 0]], [4, 15], [5, 12, 2],
             [[2, 0, 2], [3, 12, 0]])]
        a, r, c, x = examples[0]
        examples.append((np.transpose(a), c, r, np.transpose(x)))
        gaps = []
        with patch("igras.estimator.tmpinvi", side_effect=AssertionError):
            for a, r, c, x in examples:
                seed = np.array(a, dtype=float)
                g = gras(seed, r, c, 1e-12)
                assert_array_equal(seed, a)
                gaps.append(check(g, r, c, x))
                self.assertEqual(gras(x, r, c).iterations, 0)
        print("Standalone max cell, margin, scaled:", np.max(gaps, axis=0))

    def test_support(self):
        g = gras([[1, -2], [-3, 4]], [0, 0], [0, 0], 1e-12)
        k = 24**.25
        check(g, [0, 0], [0, 0], [[k, -k], [-k, k]])
        bounds = [(None, None)]*6
        bounds[2] = (5, 5)
        check(gras(np.ones((2, 3)), [9, 5], [3, 3, 8], 1e-12, bounds=bounds),
              [9, 5], [3, 3, 8], [[2, 2, 5], [1, 1, 3]])
        check(gras([[1, 2], [3, 4]], [4, 6], [6, 4], zero_diagonal="exact"),
              [4, 6], [6, 4], [[0, 4], [6, 0]])
        a = gras([[1e200, -1e200]], [-1.5e200], [5e199, -2e200])
        assert_allclose(a.x, [[5e199, -2e200]], rtol=1e-14)

    def test_cancellation(self):
        for large in (2.**55, 2.**200):
            a = np.array([[large, 5, -large], [-large, -5, large]])
            b = [(v, v) if abs(v) == large else (None, None) for v in a.flat]
            g = gras(a, [8, -8], [0]*3, bounds=b)
            self.assertEqual((g.iterations, g.seed_error), (1, .375))
            check(g, [8, -8], [0]*3, [[large, 8, -large], [-large, -8, large]])
            a[:, 1] = [1, -1]
            g = gras(np.c_[a, [-.5, .5]], [-.5, .5], [0]*4,
                     bounds=b[:3] + [(None, None)] + b[3:] + [(None, None)])
            self.assertEqual((g.iterations, g.seed_error), (1, 1))
            assert_allclose(g.x[:, [1, 3]], [[.5, -1], [-.5, 1]], rtol=1e-14)
            self.assertEqual(gras(a.T, [0]*3, [1, -1]).iterations, 0)
            g = gras([[large, 1, -1]], [large], [large, 1, -1],
                     bounds=[(large, large), (1, 1), (None, None)])
            self.assertEqual(g.iterations, 0)
            g = gras([[large, 1]], [large], [large, 1])
            self.assertEqual((g.row_error, g.error), (1, 1 / large))
        with self.assertRaisesRegex(IGRASInputError, "grand totals"):
            gras([[2.**55, 1]], [2.**55], [2.**55, 1], tolerance=2.**-60)

    def test_exact_projections_and_range(self):
        # A rounded column multiplier used to undo the exact row solution.
        for a, b in [(150000., 300000.), (524288., np.nextafter(2.**20, 0.))]:
            g = gras([[a], [-a]], [b, -b], [0], iterations=1)
            self.assertEqual((g.iterations, g.error), (1, 0))
            np.testing.assert_array_equal(g.x, [[b], [-b]])

        # Both the positive mass and a naive partial sum exceed float64.
        v = 3. * 2.**1021
        x = np.array([[v, v, v, -v, -v]])
        for a in (x, x[:, ::-1]):
            self.assertEqual(gras(a, [v], a[0]).iterations, 0)
            g = gras(a, [v/2], a[0]/2, iterations=1)
            np.testing.assert_array_equal(g.x, a/2)
        # The required multiplier is 2**1025, but all cells are finite.
        tiny = 2.**-1023
        for a, b in [(tiny, 4.), (-4., -tiny)]:
            g = gras(np.full((2, 2), a), [2*b]*2, [2*b]*2, iterations=1)
            np.testing.assert_array_equal(g.x, np.full((2, 2), b))
        # A redundant 1/4 multiplier would erase the smallest positive cell.
        t = np.nextafter(0., 1.)
        g = gras([[4,t,-t,0], [0,0,0,1], [0,0,0,2]],
                 [1,2,3], [1,t,-t,5], iterations=1)
        np.testing.assert_array_equal(g.x, [[1,t,-t,0], [0,0,0,2], [0,0,0,3]])

    def test_shared_zero_margins_and_forced_subnormals(self):
        # A double-rounded geometric mean used to stall at one ULP.
        a = np.array([[300000., -1200000.], [-600000., 0.]])
        b = [0, -600000]
        x = [[600000, -600000], [-600000, 0]]
        for seed in (a, a.T):
            # Below the spacing of the cells only the exact table passes.
            g = gras(seed, b, b, 1e-17)
            self.assertEqual(g.error, 0)
            np.testing.assert_array_equal(g.x, x)
            assert_allclose(gras(seed, b, b).x, x, rtol=1e-9)
        self.assertEqual(gras(a, b, b, 1e-17, iterations=1).iterations, 1)
        # A cycle with no singleton edges, three cells per row.
        g = gras([[74954.5, 74954.5, -599636], [74954, 74954, -599632]],
                 [0, 0], [299817, 299817, -599634], iterations=1)
        np.testing.assert_array_equal(g.x, [[149909, 149909, -299818],
                                            [149908, 149908, -299816]])
        t = np.nextafter(0., 1.)
        for s in (t, -t):
            g = gras([[4*np.sign(s), s], [s, 0]], [2*s, s], [2*s, s],
                     iterations=1)
            np.testing.assert_array_equal(g.x, [[s, s], [s, 0]])
        g = gras([[4,t,-t], [0,-t,t]], [1,0], [1,0,0], iterations=1)
        np.testing.assert_array_equal(g.x, [[1,t,-t], [0,-t,t]])

    def test_strict_boundary(self):
        t = 2.**-33
        x, b = t + 2.**-85, 3 * 2.**-87
        self.assertEqual(Fraction(x) - Fraction(b) - Fraction(t), 2.**-87)
        g = gras([[x]], [b], [b], t)
        self.assertEqual((g.seed_error, g.iterations, g.error), (t, 1, 0))
        with self.assertRaisesRegex(IGRASInputError, "grand totals"):
            gras([[x]], [x], [b], t)
        with self.assertRaisesRegex(IGRASInputError, "empty support"):
            gras([[x]], [b], [b], t, bounds=(x, x))
        # 5 times the binary64 value of .3 lies just below 1.5.
        self.assertEqual(gras([[-3.5]], [-5], [-5], .3).iterations, 1)
        self.assertEqual(gras([[5.5]], [5], [5], .1).iterations, 0)
        t = 2.**-46
        a = 65 * (1 + t)
        self.assertEqual(gras([[a], [-a]], [65, -65], [0], t).iterations, 0)

    def test_tolerance_scale(self):
        # A zero-net row of cells near 2**21 cannot meet an absolute 1e-10:
        # the spacing of its cells is larger. The tolerance is relative to
        # the largest of one, the target and the free cells of the margin.
        a = np.array([[.5, -.5], [.5, 14.]])
        runs = [gras(s*a, [0, 8*s], [2*s, 6*s])
                for s in (1., 2.**21, 2.**25, -2.**21)]
        for s, g in zip((1., 2.**21, 2.**25, -2.**21), runs):
            assert_allclose(g.x / s, [[1, -1], [1, 7]], rtol=1e-9)
            self.assertLessEqual(g.error, 1e-10)
            self.assertEqual(g.iterations, runs[0].iterations)
        assert_array_equal(runs[1].x / 2.**21, runs[2].x / 2.**25)
        # Fixed cells are constants and do not loosen the test.
        big = 2.**40
        g = gras([[big, 5, -big]], [8], [big, 8, -big],
                 bounds=[(big, big), (None, None), (-big, -big)])
        self.assertEqual((g.iterations, g.seed_error, g.x[0, 1]), (1, .375, 8))

    def test_failures(self):
        complex_cell = np.complex128(1+2j)
        for a, r, c in [([[np.nan]], [1], [1]), ([[np.inf]], [1], [1]),
                        (np.array([[complex_cell]], dtype=object), [1], [1]),
                        ([[1]], [1], [2]), ([[1]], [1, 2], [3]),
                        ([[1e-14]], [0], [0]), ([[-1]], [1], [1]),
                        ([[0]], [1], [1]), ([[1]], [np.nan], [1])]:
            with self.assertRaises(IGRASInputError):
                gras(a, r, c)
        for opts in (dict(tolerance=0), dict(tolerance=np.inf),
                     dict(iterations=0), dict(iterations=1.5),
                     dict(bounds=(0, 1)), dict(bounds=(2, 1)),
                     dict(bounds=(complex_cell, None)),
                     dict(bounds=("1", "2"))):
            with self.assertRaises(IGRASInputError):
                gras([[1]], [2], [2], **opts)
        with self.assertRaisesRegex(RuntimeError,
                                    "in 1 sweeps at tolerance 1e-10"):
            gras([[1, 0, 2], [3, 4, 0]], [4, 15], [5, 12, 2], iterations=1)


class TestEstimator(unittest.TestCase):
    args = dict(b_row=[8.9, -6.2], b_col=[5.4, -6, 3.3], r=1, alpha=1,
                ival=np.array([[2.59, -2.53, 3.59], [np.nan, -4.91, np.nan]]))

    def test_analytic(self):
        d = self.args
        seed = [[4, -1.21, 5], [1.1, -5, -2]]
        x = [[4.4, -1, 5.5], [1, -5, -2.2]]
        with patch("igras.estimator.tmpinvi", wraps=tmpinvi) as stage1, \
                patch("igras.estimator.gras", wraps=gras) as stage2:
            f = igras(**d, update=True, gras_tolerance=1e-12)
            stage1.assert_called_once()
            stage2.assert_called_once()
        assert_allclose(f.x_seed, seed, atol=1e-10, rtol=0)
        assert_allclose(f.x_seed, tmpinvi(**d).x)
        assert_allclose(f.x, gras(f.x_seed, d["b_row"], d["b_col"], 1e-12).x)
        print("Analytic seed, cell, margin, scaled:",
              np.max(abs(f.x_seed - seed)),
              *check(f.gras, d["b_row"], d["b_col"], x))
        assert_allclose(f.data, np.where(np.isnan(d["ival"]), x, d["ival"]))
        self.assertIn("before balancing", f.summary())
        self.assertGreater(f.gras.seed_error, .1)

    def test_reduced(self):
        d = dict(b_row=[1]*4, b_col=[1]*4, ival=[[.4]*4]+[[np.nan]*4]*3,
                 r=1, alpha=1, reduced=(3, 3))
        log = []
        with self.assertWarns(RuntimeWarning):
            base = tmpinvi(**d)
            f = igras(**d, postestimation=lambda m, i: log.append(i))
        self.assertEqual(log, list(range(len(base.model))))
        self.assertEqual(f.sweeps, base.sweeps)
        self.assertGreater(f.gras.iterations, 0)
        assert_allclose(f.x_seed, base.x)
        assert_allclose(f.x, gras(base.x, [1]*4, [1]*4).x)
        assert_array_equal(f.data, f.x)

    def test_hooks_bounds_and_completion(self):
        log = []

        def pre(v):
            log.append("pre")
            v[0, 0] = .4

        def limits(v):
            log.append(v[0, 0])
            return [(None, None), (.3, .3), (None, None), (None, None)]

        f = igras([1, 1], [1, 1], np.full((2, 2), .2), update=True, alpha=1,
                  preestimation=pre, ibounds=limits, bounds=(5, 6),
                  postestimation=lambda m: log.append("post"))
        self.assertEqual(log, ["pre", .4, "post"])
        self.assertEqual(f.data[0, 0], .4)
        self.assertEqual(f.x[0, 1], .3)
        z = igras([1]*3, [1]*3, alpha=1, zero_diagonal="exact")
        assert_array_equal(z.x.diagonal(), np.zeros(3))

    def test_rejections(self):
        for opts in (dict(symmetric=True), dict(i=2), dict(j=2),
                     dict(S=np.eye(5)),
                     dict(Z=np.eye(6)), dict(gras_iterations=-1)):
            with self.assertRaises(IGRASInputError):
                igras(**self.args, **opts)
        fit = tmpinvi(**self.args)
        fit.replaced[0, 0] = True
        with patch("igras.estimator.tmpinvi", return_value=fit):
            with self.assertRaisesRegex(IGRASInputError, "replaced"):
                igras(**self.args)


class PrecisionWarningTest(unittest.TestCase):
    def test_small_total_of_large_cells(self):
        s = 1e9
        a = [[s, -s + .0625], [-s, s - .0625]]
        with self.assertWarnsRegex(RuntimeWarning,
                                   "row 1 misses its target -0.01 by 0.0725"
                                   ".*size: 2"):
            g = gras(a, [-.01, .01], [0, 0])
        assert_array_equal(g.x, a)
        self.assertEqual((g.iterations, g.row_error), (0, .0725))
        with self.assertWarns(RuntimeWarning):
            igras([-.01, .01], [0, 0], a, impute=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = gras(a, [-.01, .01], [0, 0], 1e-12)
            gras(a, [0, 0], [0, 0])  # a zero target has no size of its own
        self.assertLess(g.row_error, 1e-6)


class PureGRASTest(unittest.TestCase):
    def test_without_imputation(self):
        a, r, c = [[4, -1, 3], [1, -5, -2]], [13.75, -8.5], [8.5, -5.25, 2]
        f = igras(r, c, a, impute=False, gras_tolerance=1e-12)
        g = gras(a, r, c, 1e-12)
        np.testing.assert_array_equal(f.x, g.x)
        np.testing.assert_array_equal(f.data, g.x)
        np.testing.assert_array_equal(f.x_seed, a)
        np.testing.assert_allclose(f.x, [[8, -.25, 6], [.5, -5, -4]],
                                   atol=1e-10)
        self.assertEqual(f.gras.iterations, g.iterations)
        for name in ("fit", "full", "model", "replaced", "sweeps",
                     "converged", "check"):
            self.assertIsNone(getattr(f, name))
        self.assertIn("no imputation", f.summary())
        seen = []
        f = igras([1, 1], [1, 1], [[5, 1], [1, 5]], impute=False,
                  zero_diagonal="exact",
                  ibounds=lambda v: seen.append(v) or (0, 2))
        np.testing.assert_array_equal(f.x, [[0, 1], [1, 0]])
        self.assertEqual(len(seen), 1)

    def test_rejected_options(self):
        a, r, c = [[4, -1, 3], [1, -5, -2]], [13.75, -8.5], [8.5, -5.25, 2]
        for bad in (dict(alpha=1), dict(i=1), dict(j=1), dict(update=True),
                    dict(zero_diagonal=True),
                    dict(preestimation=print), dict(postestimation=print)):
            with self.subTest(bad), self.assertRaisesRegex(
                    IGRASInputError, "impute=False accepts"):
                igras(r, c, a, impute=False, **bad)
        for v in (None, [[4, np.nan, 3], [1, -5, -2]]):
            with self.assertRaisesRegex(IGRASInputError, "must be complete"):
                igras(r, c, v, impute=False)
        with self.assertRaisesRegex(IGRASInputError, "True or False"):
            igras(r, c, a, impute="no")


if __name__ == "__main__":
    unittest.main()
