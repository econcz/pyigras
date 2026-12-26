"""Corrections of version 2.0.2, and rules that ``cases.csv`` does not reach.

``cases2.csv`` is shared by all ports: inputs and results of 61 calls made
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

    def near(self, a, b, tol, name):
        a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), name)
        k = ~np.isnan(b)
        if k.any():
            self.assertLessEqual(abs(a - b)[k].max(),
                                 tol*max(abs(b[k]).max(), 1e-3), name)

    def test_more_saved_cases(self):
        self.assertEqual(len(self.saved), 61)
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
                        self.near(getattr(f, name), v, 1e-6, name)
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

    def test_total_lost_in_rounding(self):
        x = np.full((3, 3), 1e-3)
        x[0, 0] = 1e13
        with self.assertRaisesRegex(
                IGRASInputError,
                "is lost in the rounding of much larger totals"):
            igras(x.sum(1), x.sum(0), x, se_row=1e-4, se_col=1e-4)


if __name__ == "__main__":
    unittest.main()
