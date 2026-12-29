"""Version 2.0: older totals, uncertain totals, subtotals, standard errors.

``reconciliation.csv`` contains the inputs and results of 28 calls made
with the R package, one value per line (k: earlier table, i: row,
j: column).
"""
import csv
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from igras import IGRASInputError, Reconciliation, igras
from igras.reconcile import (_covariance, _sources, _standard_errors,
                             _subtotals, _Sums, _totals, _update)

FLAGS = {"gls": {"reports": "gls"}, "bounded": {"reports": "bounded"},
         "rescale": {"conflict": "rescale"},
         "no_impute": {"impute": False},
         "exact_diagonal": {"zero_diagonal": "exact"},
         "tmpinvi_r1_alpha1": {"r": 1, "alpha": 1}}


def _step4(y, cov, phi, L, b, s, lo=-np.inf, hi=np.inf, reports="gls"):
    """Step 4 alone, for the errors phi*w of the update."""
    w, one = abs(y), np.ones(y.size)
    om, miss = phi*w, 1e-15*_Sums(5, 4).of(w)
    return _subtotals(y, cov.totals.line + cov.update(om).line,
                      cov.errors(om, miss), L, b, s, lo*one, hi*one, reports,
                      1e-12*one, 1e-6*one, abs(b) + L @ w)


def _read(name):
    lines = defaultdict(lambda: defaultdict(list))
    with open(Path(__file__).with_name(name), newline="") as f:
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
            if name.startswith(("out_", "note_")):
                out[name.removeprefix("out_")] = table(z)
            elif name in FLAGS:
                args.update(FLAGS[name])
            elif name == "history":
                args[name] = [table([t for t in z if t[0] == k])
                              for k in sorted({t[0] for t in z})]
            elif name == "level":
                args[name] = z[0][3]
            elif name in ("ival", "sub", "bounds"):
                args[name] = table(z)
            else:
                args[name] = table(z).ravel()
        saved[case] = args, out
    return saved


class Reconcile(unittest.TestCase):
    saved = _read("reconciliation.csv")

    def near(self, a, b, tol=1e-9, name=""):
        a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), name)
        k = ~np.isnan(b)
        if k.any():
            self.assertLessEqual(abs(a - b)[k].max(),
                                 tol*max(abs(b[k]).max(), 1e-3), name)

    def test_saved_cases(self):
        self.assertEqual(len(self.saved), 28)
        for case, (args, out) in self.saved.items():
            with self.subTest(case=case):
                f = igras(**args)
                if case.startswith("version1"):
                    self.assertIsNone(f.reconcile)
                    self.assertIsNone(f.se)
                else:
                    self.assertIsInstance(f.reconcile, Reconciliation)
                    np.testing.assert_array_equal(f.x == 0, out["x"] == 0)
                for name, v in out.items():
                    if name in ("x", "se", "lower", "upper"):
                        self.near(getattr(f, name), v, name=name)
                    elif name == "seed":
                        self.near(f.x_seed, v, name=name)
                    elif "_" in name:
                        part, field = name.split("_")
                        self.near(getattr(f.reconcile, part)[field], v, 1e-8,
                                  name)
                    else:
                        self.near(getattr(f.reconcile, name), v, 1e-8, name)

    def test_version_1_calls(self):
        args, _ = self.saved["version1_tmpinvi"]
        f = igras(**args)
        g = igras(**args, reports="gls", level=.5, doubt=True)
        np.testing.assert_array_equal(f.x, g.x)
        self.assertIsNone(g.reconcile)

    def test_rounding_noise_of_the_first_stage(self):
        # Before, its sign decided whether this call was solved.
        args, _ = self.saved["version1_rounding_noise"]
        f = igras(**args)
        np.testing.assert_array_equal(f.x_seed == 0, args["ival"] == 0)
        np.testing.assert_array_equal(f.x == 0, args["ival"] == 0)

    def test_signs_zeros_and_exact_information(self):
        for case in ("negative_cells", "empty_lines", "zero_diagonal",
                     "cell_limit"):
            f = igras(**self.saved[case][0])
            np.testing.assert_array_equal(np.sign(f.x), np.sign(f.x_seed))
        a = self.saved["exact_subtotals"][0]
        f = igras(**a)
        self.near(f.x.sum(1), a["b_row"], 1e-10)
        self.near(f.x.sum(0), a["b_col"], 1e-10)
        self.near(a["sub"] @ f.x.ravel(), a["b_sub"], 1e-10)
        a = self.saved["exact_totals"][0]
        more = self.saved["user_bounds"][0]
        f = igras(**a, **{n: more[n] for n in ("b_sub", "se_sub", "sub")})
        self.near(f.x.sum(1), a["b_row"], 1e-10)
        np.testing.assert_array_equal(f.reconcile.rows["se"], 0)

    def test_small_errors_beside_large_cells(self):
        # Totals and subtotals known up to rounding, cells in the millions
        a = self.saved["rounded_totals"][0]
        q = igras(**a).reconcile
        for part in (q.rows, q.cols, q.subtotals):
            self.assertTrue(((part["se"] > .2) & (part["se"] < .3)).all())
        # With exact totals the first two subtotals determine each other.
        q = igras(**{**a, "se_row": None, "se_col": None}).reconcile
        np.testing.assert_array_equal(q.rows["se"], 0)
        np.testing.assert_array_equal(q.cols["se"], 0)
        self.near(q.subtotals["se"], .29/np.sqrt([2, 2, 1]), 1e-5)

    def test_earlier_tables_without_error(self):
        q = igras(**self.saved["exact_history"][0]).reconcile
        self.assertEqual((q.a, q.b), (0, 0))
        self.assertIn("phi was set to its lower limit", " ".join(q.notes))

    def test_contradictions_of_exact_information(self):
        a = self.saved["exact_subtotals"][0]
        sub, b_sub = a["sub"].copy(), a["b_sub"].copy()
        sub[1], b_sub[1] = np.arange(20) >= 15, 1.1*a["b_row"][3]
        with self.assertRaisesRegex(
                IGRASInputError, "exact subtotal 2 contradicts the totals or "
                                 "the other exact subtotals"):
            igras(**{**a, "sub": sub, "b_sub": b_sub})
        with self.assertRaisesRegex(
                IGRASInputError, "no table meets the exact totals, exact "
                                 "subtotals and bounds"):
            igras([10, 20, 30], [61], [[9], [21], [29]], se_col=1,
                  history=[[[8], [20], [30]]],
                  bounds=[(None, 5), (None, None), (None, None)])

    def test_order_and_units(self):
        a = self.saved["gross_error_huber"][0]
        f, p, q = igras(**a), [2, 0, 3, 1], [4, 1, 0, 3, 2]
        b = dict(a, ival=a["ival"][np.ix_(p, q)],
                 history=[x[np.ix_(p, q)] for x in a["history"]],
                 sub=a["sub"][:, np.arange(20).reshape(4, 5)[
                     np.ix_(p, q)].ravel()])
        b.update({n: a[n][p] for n in ("b_row", "se_row", "a_row")})
        b.update({n: a[n][q] for n in ("b_col", "se_col", "a_col")})
        g = igras(**b)
        self.near(g.x, f.x[np.ix_(p, q)])
        self.near(g.se, f.se[np.ix_(p, q)])
        b = dict(a, history=[1000*x for x in a["history"]])
        b.update({n: 1000*a[n] for n in (
            "ival", "b_row", "b_col", "se_row", "se_col", "a_row", "a_col",
            "b_sub", "se_sub")})
        g = igras(**b)
        self.near(g.x/1000, f.x)
        self.near(g.se/1000, f.se)

    def test_information_never_increases_a_standard_error(self):
        # Only if the standard errors use the variance law of the weights.
        rng, B = np.random.default_rng(4), _Sums(5, 4)
        for _ in range(20):
            z = rng.exponential(size=20)*rng.choice([1, 1, 1, -1], 20)
            b = B.of(z) + rng.normal(0, .05, 9)
            total = _totals(z, b, np.full(9, .05), np.array([.01, .02]), .1,
                            "error", 1e-10, B)
            t = total["estimate"]
            y = _update(z.reshape(5, 4), t[:5], t[5:], 1e-12, 20000).ravel()
            cov = _covariance(abs(y), total, B)
            parts = cov.update(.1*abs(y)), cov.totals
            L = (rng.random((3, 20)) < .3)*1.0
            L[:, 0] = 1
            last = None
            for m in range(4):
                M = L[:m]
                _, K, s1, _, exact, _ = _step4(
                    y, cov, .1, M, M @ y + rng.normal(0, .1, m),
                    np.full(m, .1))
                now = _standard_errors(_sources(parts, M), M, K, s1, B,
                                       exact)
                if last is not None:
                    self.assertTrue((now[0] <= last[0] + 1e-9).all())
                    self.assertTrue((now[1] <= last[1] + 1e-9).all())
                last = now

    def test_huber_weights_solve_their_problem(self):
        # A subtotal in the distance r from the table pulls with the force
        # r/s**2, but at most 1.345/s. The table must follow from these
        # forces, also if precise subtotals contradict each other.
        B = _Sums(5, 4)
        for k in range(40):
            rng = np.random.default_rng(k)
            z = rng.exponential(size=20)
            total = _totals(z, B.of(z), np.full(9, .05), np.array([.01, .02]),
                            .1, "error", 1e-10, B)
            cov = _covariance(z, total, B)
            parts = cov.update(.1*z), cov.totals
            L = (rng.random((8, 20)) < .4)*1.0
            size = L @ z
            b = size*rng.choice([.5, 1, 1.02, 1.6], 8)
            s = 10**-rng.uniform(1, 3, 8)*size
            x, _, s1, rounds, *_ = _step4(z, cov, .1, L, b, s,
                                          reports="huber")
            r = (b - L @ x)/s
            pull = L.T @ (np.clip(r, -1.345, 1.345)/s)
            moved = sum(p.times(pull[:, None]) for p in parts)[:, 0]
            self.near(x, z + moved, 1e-7)
            self.near(s**2/s1, 1.345/np.maximum(abs(r), 1.345), 1e-7)
            self.assertTrue(rounds > 1 or (abs(r) < 1.346).all())

    def test_limits_give_the_nearest_point(self):
        B, none, tau2 = _Sums(5, 4), np.zeros((0, 20)), np.array([.01, .02])
        for k in range(30):
            rng = np.random.default_rng(k)
            z = rng.exponential(size=20) + .1
            total = _totals(z, B.of(z), np.full(9, .05), tau2, .1, "error",
                            1e-10, B)
            cov = _covariance(z, total, B)
            V = cov.update(.1*z).times(np.eye(20)) + cov.totals.times(
                np.eye(20))
            lo = z - .1*rng.exponential(size=20) + .05
            hi = z + .1*rng.exponential(size=20) + .05
            x = _step4(z, cov, .1, none, np.zeros(0), np.zeros(0), lo, hi)[0]
            self.assertTrue(((x >= lo - 1e-9) & (x <= hi + 1e-9)).all())
            # x = z + V nu: nu > 0 at lower, < 0 at upper limits, else 0
            nu = np.linalg.solve(V, x - z)
            low, high = x <= lo + 1e-9, x >= hi - 1e-9
            self.assertTrue((low | high).any())
            self.assertLessEqual(abs(nu[~low & ~high]).max(initial=0),
                                 1e-6*abs(nu).max())
            self.assertTrue((nu[low] > 0).all() and (nu[high] < 0).all())
        # Two cells of a column with an exact total cannot both become larger.
        total = _totals(z, B.of(z), np.zeros(9), tau2, .1, "error", 1e-10, B)
        more = np.full(20, -np.inf)
        more[::4] = z[::4] + [1, 1, -.1, -.1, -.1]
        with self.assertRaisesRegex(IGRASInputError, "no table meets"):
            _step4(z, _covariance(z, total, B), .1, none, np.zeros(0),
                   np.zeros(0), more)

    def test_wrong_inputs(self):
        a = self.saved["gross_error_huber"][0]
        first = a["history"][0]
        for message, new in (
                ("subtotals need b_sub", {"sub": None}),
                ("at least one earlier table",
                 {"history": None, "r": 1, "alpha": 1}),
                ("inconsistent grand totals", {"se_row": 0, "se_col": 0}),
                ("se_sub must not be negative", {"se_sub": -1}),
                ("one row per subtotal", {"sub": a["sub"][:, 1:]}),
                ("level must be a number between 0 and 1", {"level": 95}),
                ("level must be a number between 0 and 1",
                 {"level": (.9, .95)}),
                (r"history\[0\] must be a complete", {"history": [first[1:]]}),
                ("TMPinvi is not used here", {"alpha": 1}),
                ("a_col must hold 5 finite numbers", {"a_col": None}),
                ("cannot be updated to the older", {"a_row": 1.01*a["a_row"]}),
                ("must have the same sign",
                 {"b_row": -a["b_row"], "b_col": -a["b_col"]}),
                ("must be complete", {"impute": False}),
                ("bounds contradict the sign", {"bounds": (None, 0)}),
                ("update=True needs missing cells",
                 {"ival": a["history"][2], "a_row": None, "a_col": None,
                  "update": True}),
                ("reports must be", {"reports": "student"}),
                ("conflict must be", {"conflict": "ignore"})):
            with self.subTest(message=message):
                with self.assertRaisesRegex(IGRASInputError, message):
                    igras(**{**a, **new})
        # Also in a call of version 1.0
        with self.assertRaisesRegex(
                IGRASInputError, "level must be a number between 0 and 1"):
            igras([1, 1], [1, 1], np.ones((2, 2)), impute=False, level=1.5)

    def test_older_totals_of_a_complete_table(self):
        a = self.saved["noisy_totals"][0]
        r, c = a["ival"].sum(1), a["ival"].sum(0)
        np.testing.assert_array_equal(igras(**a).x,
                                      igras(**a, a_row=r, a_col=c).x)
        with self.assertRaisesRegex(IGRASInputError, "its sums differ"):
            igras(**a, a_row=1.1*r, a_col=c)

    def test_a_cell_given_by_a_total_takes_its_sign(self):
        history = self.saved["missing_cells"][0]["history"]
        A = history[2].copy()
        A[1, 2] *= -1
        ival = A.copy()
        ival[1, 2] = np.nan
        f = igras(A.sum(1), A.sum(0), ival, a_row=A.sum(1), a_col=A.sum(0),
                  history=history)
        self.near(f.x_seed, A, 1e-10)

    def test_summary(self):
        f = igras(**self.saved["one_earlier_table"][0])
        text = f.summary(display=False)
        for part in ("Learned from 1 earlier update", "instead of 3",
                     "subtotals", "weight"):
            self.assertIn(part, text)

    def test_printed_text_is_the_same_in_all_packages(self):
        f = igras(**self.saved["gross_error_huber"][0])
        self.assertEqual(str(f.reconcile).split("\n")[:4], [
            "iGRAS: older table completed with an earlier table",
            "Totals: reconciled, largest change 0.748 stated standard errors",
            "Subtotals: 3 (huber), largest change 13.3 stated standard "
            "errors, smallest weight 0.101",
            "Learned from 3 earlier updates: tau 0.0602, 0.0147; phi 0.125; "
            "variance 0.0796|x| + 0.00529 x^2"])


if __name__ == "__main__":
    unittest.main()
