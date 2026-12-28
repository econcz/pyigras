"""Corrections of version 2.0.2, and rules that ``cases.csv`` does not reach.

``cases2.csv`` is shared by all ports: inputs and results of 97 calls made
with the R package, one value per line (k: earlier table, i: row,
j: column).
"""
import csv
import re
import unittest
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from igras import IGRASInputError, gras, igras


def _read():
    lines = defaultdict(lambda: defaultdict(list))
    with open(Path(__file__).with_name("cases2.csv"), newline="") as f:
        for d in csv.DictReader(f):
            lines[d["case"]][d["name"]].append(
                (int(d["k"]), int(d["i"]) - 1, int(d["j"]) - 1,
                 float(d["value"])))

    def table(z):
        m = np.full([max(t[k] for t in z) + 1 for k in (1, 2)], np.nan)
        for _, i, j, v in z:
            m[i, j] = v
        return m

    saved = {}
    for case, names in lines.items():
        args, out = dict(gras_tolerance=1e-12, gras_iterations=20000), {}
        for name, z in names.items():
            if name.startswith("out_"):
                out[name[4:]] = table(z)
            elif name == "gls":
                args["reports"] = "gls"
            elif name == "history":
                args[name] = [table([t for t in z if t[0] == k])
                              for k in sorted({t[0] for t in z})]
            elif name in ("ival", "sub", "bounds"):
                args[name] = table(z)
            else:
                args[name] = table(z).ravel()
        saved[case] = args, out
    return saved


class Corrections(unittest.TestCase):
    saved = _read()

    def near(self, a, b, tol, name, size=1e-3):
        a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), name)
        k = ~np.isnan(b)
        if k.any():
            self.assertLessEqual(abs(a - b)[k].max(),
                                 tol*max(abs(b[k]).max(), size), name)

    def test_more_saved_cases(self):
        self.assertEqual(len(self.saved), 97)
        for case, (args, out) in self.saved.items():
            with self.subTest(case=case), warnings.catch_warnings():
                # The first stage warns if the lines of a table differ by many
                # orders.
                warnings.simplefilter("error")
                warnings.filterwarnings("ignore", "(?s).*differ in scale")
                # NumPy 2.0 on macOS may warn of a division by zero in any
                # product of matrices, also with ordinary numbers.
                warnings.filterwarnings("ignore", ".*encountered in matmul")
                f = igras(**args)
                self.assertEqual(f.reconcile is None,
                                 case.startswith("version1"))
                for name, v in out.items():
                    if name in ("x", "seed"):
                        w = f.x if name == "x" else f.x_seed
                        self.near(w, v, 1e-9, name)
                        # The same cells are zero, and very small cells are
                        # not lost.
                        self.assertTrue((abs(w - v) <= .01*abs(v)).all(), name)
                    elif name in ("se", "lower", "upper"):
                        # The ends are as exact as the standard errors.
                        self.near(getattr(f, name), v, 1e-6, name,
                                  np.nanmax(out["se"], initial=1e-3))
                    elif "_" in name:
                        part, field = name.split("_")
                        self.near(getattr(f.reconcile, part)[field], v, 1e-6,
                                  name)
                    else:
                        self.near(getattr(f.reconcile, name), v, 1e-6, name)

    def test_lines_have_their_own_tolerance(self):
        def run(seed, r, c, tol, fixed=()):
            seed = np.array(seed, float)
            bounds = np.full((seed.size, 2), np.nan)
            for k in fixed:
                bounds[k] = seed.flat[k]
            return gras(seed, r, c, tolerance=tol, bounds=bounds.tolist())

        # A total that is missed by its own size gets a warning, by half of it
        # none.
        with self.assertWarnsRegex(Warning, "misses its target"):
            run([[1000, -1000]], [1], [1000, -1000], .01)
        with self.assertWarnsRegex(Warning, "misses its target"):
            run([[1000], [-1000]], [1000, -1000], [1], .01)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run([[1000, -999.5]], [1], [1000, -999.5], .01)
        # The warning names the line, here the first column.
        with self.assertWarnsRegex(Warning, "column 1 misses its target"):
            gras([[1e-20, 2e-20]], [3e-20], [4e-21, 2.6e-20])
        # Fixed cells do not count in the tolerance of their row and column.
        x = np.array([[1e6, 3, 4], [-1e6, 6, 5], [5.5, 7, 8]])
        r, c = [1e6 + 7.5, -1e6 + 11, 20.5], [6, 16, 17]
        g = run(x, r, c, 1e-6, (0, 3))
        self.assertGreaterEqual(g.iterations, 1)
        self.assertLess(g.col_error, 2e-5)
        g = run(x.T, c, r, 1e-6, (0, 1))
        self.assertGreaterEqual(g.iterations, 1)
        self.assertLess(g.row_error, 2e-5)
        # The errors of the rows and of the columns have their own names.
        x, r, c = [[10, 20], [30, 40]], [30.5, 69.5], [40.2, 59.8]
        for g in (run(x, r, c, .05),
                  igras(r, c, x, impute=False, gras_tolerance=.05).gras):
            self.assertAlmostEqual(g.row_error, .5)
            self.assertAlmostEqual(g.col_error, .2)

    def test_unusual_inputs(self):
        x = np.array([[10, 15, 12, 9], [20, 25, 22, 19], [30, 35, 32, 29],
                      [40, 5, 42, 39.0]])
        r, c = 1.1*x.sum(1), 1.1*x.sum(0)
        older = x*np.array([[.9], [1], [1.1], [1]])
        args = dict(b_row=r, b_col=c, ival=x, se_row=1, se_col=1,
                    history=[older])

        def run(**change):
            return igras(**{**args, **change})

        f = run()
        # One row or one column is a vector.
        for same in (dict(b_row=r[:, None]), dict(b_col=c[None]),
                     dict(level=np.array([[.95]])),
                     dict(b_row=list(r), b_col=tuple(c)),
                     dict(ival=x.tolist(), history=older),
                     dict(history=[older.tolist()]),
                     dict(history=np.stack([older])),
                     dict(update=0, zero_diagonal=0)):
            with self.subTest(same=list(same)):
                np.testing.assert_array_equal(run(**same).x, f.x)
        for s in (1e-100, 1e100):
            self.assertTrue(np.isfinite(run(se_row=s).se).all())
        # With update the known cells of data stay as they are in ival.
        known = x.copy()
        known[1, 2] = np.nan
        part = dict(ival=known, a_row=x.sum(1), a_col=x.sum(0))
        whole, kept = run(**part), run(**part, update=True)
        np.testing.assert_array_equal(kept.x, whole.x)
        np.testing.assert_array_equal(whole.data, whole.x)
        known[1, 2] = whole.x[1, 2]
        np.testing.assert_array_equal(kept.data, known)
        sums = dict(a_row=x.sum(1).reshape(2, 2), a_col=x.sum(0))
        no_row, no_col, no_cell = x.copy(), x.copy(), x.copy()
        no_row[2] = no_col[:, 1] = no_cell[1, 3] = 0
        low, high = np.full((16, 2), np.nan), np.full((16, 2), np.nan)
        low[7, 0], high[7, 1] = 1, -1
        for text, change in (
                # In a matrix with several rows and columns the order of the
                # cells would decide.
                ("b_row must be a vector", dict(b_row=r.reshape(2, 2))),
                ("b_col must be a vector", dict(b_col=c.reshape(2, 2))),
                ("se_row must be a vector", dict(se_row=np.ones((2, 2)))),
                ("a_row must be a vector", sums),
                ("b_row and b_col must not be empty",
                 dict(b_row=[], b_col=[], ival=None, history=None)),
                # Complex numbers and text are no real numbers.
                ("b_row must hold 4 finite numbers", dict(b_row=r + 0j)),
                ("b_row must hold 4 finite numbers",
                 dict(b_row=r.astype(str))),
                ("se_row must hold 4 finite numbers", dict(se_row=["1"]*4)),
                ("ival must be a finite numeric", dict(ival=x + 1j)),
                ("ival must be a finite numeric", dict(ival=x.astype(str))),
                ("history[0] must be a complete", dict(history=[older + 1j])),
                ("history must be a list of matrices", dict(history=123)),
                ("zero_diagonal must be", dict(zero_diagonal="Exact")),
                ("zero_diagonal must be", dict(zero_diagonal=None)),
                ("zero_diagonal must be",
                 dict(zero_diagonal=np.array([True, False]))),
                ("update must be True or False", dict(update="yes")),
                ("update must be True or False", dict(update=None)),
                ("update must be True or False", dict(update=2)),
                ("reports must be", dict(reports="hub")),
                ("conflict must be", dict(conflict="rescal")),
                # The squares of the standard errors have to be numbers.
                ("se_row must be 0 or between 1e-100 and 1e+100",
                 dict(se_row=1e-101)),
                ("se_row must be 0 or between 1e-100 and 1e+100",
                 dict(se_row=1e101)),
                # Also the distances in standard errors.
                ("b_sub must hold 1 finite numbers",
                 dict(b_sub=True, se_sub=1, sub=np.ones((1, 16)))),
                ("b_sub must be between -1e+200 and 1e+200",
                 dict(b_sub=-1e201, se_sub=1, sub=np.ones((1, 16)))),
                ("b_sub must be between -1e+200 and 1e+200",
                 dict(b_sub=1e201, se_sub=1, sub=np.ones((1, 16)))),
                # The messages name the row or the column.
                ("row 3 has no free cell but a nonzero exact total",
                 dict(ival=no_row, history=[no_row], se_row=[1, 1, 0, 1])),
                ("column 2 has no free cell but a nonzero exact total",
                 dict(ival=no_col, history=[no_col], se_col=[1, 0, 1, 1])),
                ("row 3 cannot reach the total",
                 dict(b_row=r + (r[2] + 1)*np.array([0, 0, -1, 1]),
                      se_row=[1, 1, 0, 1])),
                ("column 2 cannot reach the total",
                 dict(b_col=c + (c[1] + 1)*np.array([0, -1, 1, 0]),
                      se_row=0, se_col=[1, 0, 1, 1])),
                ("bounds contradict the sign of a cell",
                 dict(ival=no_cell, history=[no_cell], bounds=low)),
                ("bounds contradict the sign of a cell",
                 dict(ival=no_cell, history=[no_cell], bounds=high)),
                ("need at least one earlier table",
                 dict(history=None, b_sub=[30], se_sub=1,
                      sub=[[1]*2 + [0]*14]))):
            with self.subTest(text=text, change=list(change)):
                with self.assertRaisesRegex(IGRASInputError, re.escape(text)):
                    run(**change)

    def test_wrong_report_beside_an_exact_cell(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            f = igras([200, 200], [200, 200], np.full((2, 2), 100.0),
                      history=[np.array([[106, 94], [94, 106]])],
                      sub=[[1, 0, 0, 0]]*2, b_sub=[1e160, 100],
                      se_sub=[1e-100, 0], reports="gls")
            tiny = np.full((2, 2), 1e-106)
            with self.assertRaisesRegex(IGRASInputError, "no table meets"):
                igras([2e-106]*2, [2e-106]*2, tiny, history=[tiny],
                      sub=[[1, 0, 0, 0]], b_sub=1e200, se_sub=0)
        self.assertAlmostEqual(f.x[0, 0], 100)
        self.assertIn("most of all for subtotal 1:", " ".join(f.reconcile.notes))

    def test_exact_row_with_one_cell_at_its_bound(self):
        mask = np.array([1, 0, 1, 1, 0, 1, 0, 0, 0, 0])
        a = np.array([[100, -100], [100, 100], [100, 100],
                      [100, -100], [100, -100]])
        h = np.array([[105, -95], [95, 105], [105, 95],
                      [105, -95], [95, -105]])
        fit = igras(a.sum(1), a.sum(0), a, history=[h], se_row=[4, 0, 4, 0, 0],
                    sub=[mask, mask, 1-mask], b_sub=[412, 367, 65],
                    se_sub=1e-12, reports="bounded")
        np.testing.assert_allclose(fit.x, [[83.5, -83.5], [100, 100],
                                           [116.5, 83.5], [100, -100],
                                           [100, -100]], rtol=1e-10)

    def test_exact_sums_in_independent_blocks(self):
        L = np.eye(16)[[0, 0, 10]]
        L[0, 10] = 1
        for p in (39, 40, 41, 48, 200):
            u = 2.0**-p
            a = np.kron(np.diag([1, u]), np.ones((2, 2)))
            b = 1.125*np.array([1 + u, 1, u])
            for ix in ([0, 1, 2], [2, 0, 1], [0, 1, 2, 2]):
                fit = igras(a.sum(1), a.sum(0), a, history=[a],
                            sub=L[ix], b_sub=b[ix], se_sub=0)
                self.assertAlmostEqual(fit.x[0, 0], 1.125)
                self.assertAlmostEqual(fit.x[2, 2]/u, 1.125)

    def test_rules_of_the_manual(self):
        # Rules that no saved call reaches.
        x = np.array([[10, 15, 12, 9], [20, 25, 22, 19], [30, 35, 32, 29],
                      [40, 5, 42, 39.0]])
        by = np.array([[.9], [1], [1.1], [1]])
        r, c, nan = 1.1*x.sum(1), 1.1*x.sum(0), np.nan
        args = dict(b_row=r, b_col=c, ival=x, se_row=1, se_col=1,
                    history=[x*by])

        def run(**change):
            return igras(**{**args, **change})

        def limits(*cells):
            # bounds of single cells, which are numbered row by row
            b = np.full((16, 2), nan)
            for k, low, high in cells:
                b[k] = low, high
            return b

        # A bound of zero on the wrong side of a cell leaves no room for it.
        y = x.copy()
        y[1, 3] = -19
        signs = dict(b_row=1.1*y.sum(1), b_col=1.1*y.sum(0), ival=y,
                     history=[y*by])
        right = limits((0, 0, nan), (7, nan, 0))
        np.testing.assert_allclose(run(**signs, bounds=right).x,
                                   run(**signs).x, 1e-12)
        # Without an earlier table the size of the update errors is unknown: a
        # subtotal or a bound that changes cells needs exact numbers.
        sure = dict(history=None, se_row=0, se_col=0, b_sub=[30],
                    sub=[[1]*2 + [0]*14])
        half = dict(history=None, se_row=.5, se_col=.5)
        self.assertAlmostEqual(run(**sure).x[0, :2].sum(), 30)
        f = run(**half, bounds=limits((0, nan, 90)))
        self.assertEqual(f.reconcile.held, 0)
        # A complete row or column must have its older total.
        part = x.copy()
        part[np.ix_([0, 2], [0, 1])] = nan
        f = run(ival=part, a_row=x.sum(1), a_col=x.sum(0))
        self.assertTrue(np.isfinite(f.x).all())
        # The units of a table do not matter, also if the totals are rescaled.
        for old in ([x*by], []):
            one, two = (
                run(b_row=k*r, b_col=1.02*k*c, ival=k*x, se_row=0, se_col=0,
                    history=[k*h for h in old], conflict="rescale").x/k
                for k in (1, 1e-3))
            np.testing.assert_allclose(two, one, 1e-12)
        one, two = (
            run(b_row=k*r, b_col=1.02*k*c, ival=k*part, se_row=0, se_col=0,
                history=None, conflict="rescale").x/k for k in (1, 1e-3))
        np.testing.assert_allclose(two, one, 1e-6)
        # The balancing step ends at 1e-10, after at most 1000 sweeps, if
        # nothing else is said.
        turned = dict(b_row=x.sum(0), b_col=x.sum(1))
        f = run(**turned)
        g = run(**turned, gras_tolerance=1e-10, gras_iterations=1000)
        np.testing.assert_array_equal(g.x, f.x)
        g = run(**turned, gras_tolerance=1e-6)
        self.assertFalse(np.array_equal(g.x, f.x))
        # The notes count the updates and the cells at a limit.
        for text, change in (
                ("rest on 1 earlier update instead of 3", {}),
                ("rest on 2 earlier updates instead of 3",
                 dict(history=[1.02*x*by, x*by])),
                ("1 cell is at a limit", dict(bounds=limits((0, nan, 9)))),
                ("2 cells are at a limit",
                 dict(bounds=limits((0, nan, 9), (10, nan, 31))))):
            with self.subTest(text=text):
                self.assertIn(text, " ".join(run(**change).reconcile.notes))
        # Three are enough, and a table of zeros has no errors to learn from.
        q = run(history=[x, 1.02*x*by, x*by]).reconcile
        self.assertEqual(q.updates, 3)
        self.assertNotIn("instead of 3", " ".join(q.notes))
        zero = np.zeros((2, 2))
        q = igras([0, 0], [0, 0], zero, history=[zero]).reconcile
        self.assertEqual(q.phi, 0)
        self.assertEqual(list(q.notes), ["no earlier update can be judged: "
                                         "no standard errors"])
        # The first column is called column 1.
        small = np.array([[1.0, 2], [3, 4]])
        with self.assertRaisesRegex(IGRASInputError,
                                    "column 1 cannot reach the total -1"):
            igras([3, 3], [-1, 7], small, history=[small])
        # Grand totals of zero have no sign to compare.
        for row, col, y in (([1, -1], [2, -2], [[3, -1], [1, 2]]),
                            ([2, 3], [3, 2], [[3, -1], [1, -3]])):
            with self.assertRaisesRegex(
                    IGRASInputError,
                    "the grand totals of the older table and of the new "
                    "totals must have the same sign"):
                igras(row, col, y, se_row=.1, se_col=.1, history=[y])
        # Totals that differ by less than the tolerance of GRAS are not
        # rescaled.
        for gap in (5e-9, 2e-8):
            q = igras([4, 96], [4, 96 + gap], [[np.nan, 3], [3, 93]],
                      conflict="rescale").reconcile
            self.assertEqual("(rescaled to their mean)" in " ".join(q.notes),
                             gap > 1e-8)
        only = [1, 1, 0, 1]
        y = x*np.array([[1], [1], [-1], [1]])
        gap = .5 - 1.1*y[2].sum()
        for text, change in (
                ("bounds contradict the sign of a cell",
                 dict(signs, bounds=limits((7, 0, nan)))),
                ("bounds contradict the sign of a cell",
                 dict(signs, bounds=limits((0, nan, 0)))),
                ("need at least one earlier table", dict(sure, se_sub=.5)),
                ("need at least one earlier table", dict(sure, **half)),
                ("need at least one earlier table",
                 dict(half, bounds=limits((0, nan, 9)))),
                ("a_row and a_col disagree with the known cells of ival",
                 dict(ival=part, a_row=x.sum(1) + [0, 5, 0, 0],
                      a_col=x.sum(0) + [0, 0, 5, 0])),
                # Cells of one sign cannot add up to zero or to a total of the
                # other sign.
                ("row 3 cannot reach the total 0 with",
                 dict(b_row=r + r[2]*np.array([0, 0, -1, 1]), se_row=only)),
                ("row 3 cannot reach the total 0.5 with",
                 dict(b_row=1.1*y.sum(1) + [0, 0, gap, 0],
                      b_col=1.1*y.sum(0) + gap/4, ival=y, history=[y*by],
                      se_row=only))):
            with self.subTest(text=text, change=list(change)):
                with self.assertRaisesRegex(IGRASInputError, re.escape(text)):
                    run(**change)

    def test_very_precise_information(self):
        # A cell that exact totals determine can miss its limit only by
        # rounding. Then it is put there, and the total is missed by as much.
        def cell(low):
            return igras([1], [1], np.ones((1, 1)), se_row=0,
                         bounds=[(low, None)])

        self.assertAlmostEqual(cell(1 + 5e-10).x[0, 0], 1 + 5e-10,
                               delta=1e-13)
        with self.assertRaisesRegex(
                IGRASInputError,
                "no table meets the exact totals, exact subtotals and bounds"):
            cell(1 + 5e-7)
        # If no cell of the older table is known, the update before it tells
        # the size of the errors; without one it is unknown.
        two, before = [20, 20], np.array([[8.0, 12], [12, 8]])
        blind = dict(b_row=two, b_col=two, ival=np.full((2, 2), np.nan),
                     a_row=two, a_col=two)
        q = igras(**blind, history=[before, np.full((2, 2), 10.0)]).reconcile
        self.assertAlmostEqual(q.phi, .4, delta=1e-12)
        q = igras(**blind, history=[before]).reconcile
        self.assertTrue(np.isnan(q.phi))
        self.assertIn("phi is unknown", " ".join(q.notes))
        with self.assertRaisesRegex(
                IGRASInputError,
                "need a known older cell or one more earlier table"):
            igras(**blind, history=[before], b_sub=[12], se_sub=.1,
                  sub=[[1, 0, 0, 0]])
        q = igras(**blind, history=[before, before]).reconcile
        self.assertIn("an earlier table predicts the next one without error: "
                      "phi was set to its lower limit", " ".join(q.notes))
        # The interval of a level next to 1 is finite.
        f = igras(two, two, np.full((2, 2), 10.0), history=[before],
                  level=1 - 2**-53)
        np.testing.assert_allclose((f.upper - f.x)/f.se, 8.292361075814,
                                   rtol=1e-9)

    def test_total_lost_in_rounding(self):
        x = np.full((3, 3), 1e-3)
        x[0, 0] = 1e13
        with self.assertRaisesRegex(
                IGRASInputError,
                "is lost in the rounding of much larger totals"):
            igras(x.sum(1), x.sum(0), x, se_row=1e-4, se_col=1e-4)


if __name__ == "__main__":
    unittest.main()
