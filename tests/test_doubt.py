"""Version 2.1: doubt, reports="bounded", the message about subtotals that do
not fit, and intervals of the cells cut at the known sign.

``cases3.csv`` is shared by all ports: inputs and results of 71 calls made
with the R package, one value per line (k: earlier table, i: row,
j: column).
"""
import re
import unittest
from itertools import product
from statistics import NormalDist

import numpy as np

import test_reconcile
from igras import IGRASInputError, igras
from igras.reconcile import _covariance, _Sums, _totals


def _named(f, text):
    """The numbers of the subtotals in the note with this text, [0] without.
    A note has to name a subtotal: there is no subtotal 0.
    """
    for note in f.reconcile.notes:
        if text in note:
            k = re.search(r"(?:for subtotal |above 50%\): )([1-9][0-9, ]*)",
                          note)
            return [int(i) for i in k[1].split(",")]
    return [0]


def _far(f):
    return _named(f, "disagree more than the standard errors allow")


def _doubtful(f):
    return _named(f, "doubtful subtotals")


def _hand(value, se=4, **options):
    """A 4 x 4 table of 100, one earlier table, and the sum of a block of 2 x 2
    cells reported once or several times with the standard error se.
    """
    A, b, value = np.full((4, 4), 100.), np.full(4, 400.), np.atleast_1d(value)
    P = (np.outer([1, -1, 1, -1], [1, -1, -1, 1])
         + np.outer([1, 1, -1, -1], [1, 1, -1, -1]))
    block = np.zeros((value.size, 4, 4))
    block[:, :2, :2] = 1
    return igras(b, b, A, history=[A + 6*P], sub=block.reshape(-1, 16),
                 b_sub=value, se_sub=se, **options)


class Doubt(unittest.TestCase):
    saved = test_reconcile._read("cases3.csv")
    near = test_reconcile.Reconcile.near

    def same(self, f, g):
        for name in ("x", "se", "lower", "upper"):
            np.testing.assert_array_equal(getattr(f, name), getattr(g, name))

    def test_saved_cases_of_version_2_1(self):
        self.assertEqual(len(self.saved), 71)
        for case, (args, out) in self.saved.items():
            with self.subTest(case=case):
                f = igras(**args)
                self.near(f.x, out.pop("x"), name="x")
                self.near(f.x_seed, out.pop("seed"), name="seed")
                self.assertEqual(_far(f), out.pop("note_far").ravel().tolist())
                self.assertEqual(_doubtful(f),
                                 out.pop("note_doubtful").ravel().tolist())
                for name, v in out.items():
                    part, _, field = name.partition("_")
                    self.near(getattr(f, name)
                              if name in ("se", "lower", "upper") else
                              getattr(f.reconcile, part)[field]
                              if part in ("rows", "cols", "subtotals") else
                              getattr(f.reconcile, name), v, 1e-6, name)

    def test_doubt_is_the_average_of_its_explanations(self):
        # The variances of the sum, before the subtotal is used: that of the
        # weights from a precise report, that of the errors from a useless one
        z = _hand(401, 1, reports="gls").reconcile.subtotals["estimate"] - 400
        g = float(z[0]/(1 - z[0]))
        wide = _hand(401, 1e7).reconcile.subtotals["se"][0]**2

        def by_hand(value, se, share):
            n, d = value.size, value - 400
            jump = 99*(g + 1/np.mean(1/se**2))
            # Table and report of the same sum are never both wrong.
            flags = np.array([f for f in product((0, 1), repeat=n + 1)
                              if not (f[n] and any(f[:n]))])
            log_w, mean, var = np.zeros((3, len(flags)))
            for i, f in enumerate(flags):
                v, more = se**2 + jump*f[:n], jump*f[n]
                S = g + more + np.diag(v)
                K = (g + more)*np.linalg.inv(S).sum(0)
                p = np.repeat(share, (n, 1))
                log_w[i] = (np.log(np.where(f == 1, p, 1 - p)).sum()
                            - (np.linalg.slogdet(S)[1]
                               + d @ np.linalg.solve(S, d))/2)
                mean[i] = K @ d
                var[i] = (1 - K.sum())**2*(wide + more) + K**2 @ v
            w = np.exp(log_w - log_w.max())
            w /= w.sum()
            return w @ flags, w @ mean, w @ (var + mean**2) - (w @ mean)**2

        for value in (410, 420, 430, 440, 460, 500, (430, 430), (440, 440),
                      (440, 400), (440, 360), (420, 430, 460)):
            value = np.atleast_1d(value)
            for se in (4, 1, (2, 5, 9)[:value.size]):
                se = np.broadcast_to(se, value.shape)
                old = _hand(value, se).reconcile.subtotals
                for share in ((.02, .02), (.2, .2), (.05, .3)):
                    text = f"{value} {se} {share}"
                    p, mean, var = by_hand(value, se, share)
                    f = _hand(value, se, doubt=share).reconcile.subtotals
                    # The table is that of the choice, only the errors change.
                    np.testing.assert_array_equal(f["estimate"],
                                                  old["estimate"], text)
                    self.near(f["se"], np.sqrt(
                        var + (400 + mean - old["estimate"])**2), name=text)
                    self.near(f["p_report"], p[:-1], name=text)
                    self.near(f["p_table"], np.full(value.size, p[-1]),
                              name=text)

    def test_doubt_changes_only_the_standard_errors(self):
        args = dict(self.saved["gross"][0])
        f = igras(**args)
        del args["doubt"]
        g = igras(**args)
        np.testing.assert_array_equal(f.x, g.x)
        self.assertIsNone(g.reconcile.doubt)
        self.assertNotIn("p_report", g.reconcile.subtotals)
        self.assertEqual(f.reconcile.doubt, (.02, .02))
        for name in ("estimate", "change", "weight"):
            np.testing.assert_array_equal(f.reconcile.subtotals[name],
                                          g.reconcile.subtotals[name])
        # True, one share and two shares
        for doubt in (True, .02, (.02, .02), [.02], np.array([.02, .02])):
            self.same(igras(**args, doubt=doubt), f)
        for doubt in (False, None, 0, (0, 0)):
            self.same(igras(**args, doubt=doubt), g)

    def test_a_prior_share_of_zero_rules_an_explanation_out(self):
        q = _hand(500, doubt=(.05, 0)).reconcile.subtotals
        self.assertEqual(q["p_table"][0], 0)
        self.assertGreater(q["p_report"][0], .99)
        q = _hand(500, doubt=(0, .05)).reconcile.subtotals
        self.assertEqual(q["p_report"][0], 0)
        self.assertGreater(q["p_table"][0], .99)
        # Both zero: the option is off.
        f, g = _hand(500, doubt=(0, 0)), _hand(500)
        self.same(f, g)
        self.assertEqual(str(f.reconcile), str(g.reconcile))
        self.assertEqual(list(f.reconcile.subtotals),
                         list(g.reconcile.subtotals))

    def test_wrong_values_are_explained(self):
        args = {k: v for k, v in self.saved["usual"][0].items()
                if k not in ("doubt", "reports")}
        for v in (np.nan, "yes", "0.02", [True, False], -.1, .51,
                  (.1, .1, .1),
                  [], {"a": .1}, (.1, None), np.inf, 1j):
            with self.subTest(doubt=v):
                with self.assertRaisesRegex(
                        IGRASInputError, "doubt must be True, False, or one "
                                         "or two numbers from 0 to 0.5"):
                    igras(**args, doubt=v)
        with self.assertRaisesRegex(
                IGRASInputError, "reports must be 'huber', 'gls' or "
                                 "'bounded'"):
            igras(**args, reports="best")
        with self.assertRaisesRegex(
                IGRASInputError, "more than 10 subtotals report the same sum"):
            _hand([410]*11, doubt=True)
        _hand([410]*10, doubt=True)
        # ... also beside the reports of other sums
        rows = [0]*11 + [1, 2]
        args.update({k: args[k][rows] for k in ("sub", "b_sub", "se_sub")})
        with self.assertRaisesRegex(
                IGRASInputError, "more than 10 subtotals report the same sum"):
            igras(**args, doubt=True)
        # The largest share that is allowed
        self.assertEqual(_hand(410, doubt=.5).reconcile.doubt, (.5, .5))
        # Without an uncertain subtotal there is nothing to doubt.
        for case in ("no_subtotal", "only_exact"):
            with self.subTest(case=case):
                args = {**self.saved[case][0], "doubt": (.05, 0)}
                f = igras(**args).reconcile
                self.assertIn("nothing was changed", " ".join(f.notes))
                self.assertEqual(f.doubt, (.05, 0))

    def test_bounded_weights_solve_their_problem(self):
        # The force of a subtotal is at most min(1.345, 1.96 s sqrt(h))/s,
        # where h is its own element of the inverse of all variances.
        B, smaller = _Sums(5, 4), 0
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
            G = L @ sum(p.times(L.T) for p in parts)
            limit = np.minimum(1.345, 1.96*s*np.sqrt(
                np.diag(np.linalg.inv(G + np.diag(s**2)))))
            smaller += (limit < 1.344).sum()
            x, _, s1, *_ = test_reconcile._step4(z, cov, .1, L, b, s,
                                                 reports="bounded")
            r = (b - L @ x)/s
            pull = L.T @ (np.clip(r, -limit, limit)/s)
            moved = sum(p.times(pull[:, None]) for p in parts)[:, 0]
            self.near(x, z + moved, 1e-7)
            self.near(s**2/s1, np.minimum(1, limit/abs(r)), 1e-7)
        self.assertGreater(smaller, 40)

    def test_the_message_comes_at_its_limit(self):
        # One subtotal: the limit is d^2/(g + s^2) = 3.84.
        z = _hand(401, 1, reports="gls").reconcile.subtotals["estimate"] - 400
        g = z[0]/(1 - z[0])
        edge = np.sqrt(3.84*(g + 16))
        self.assertEqual(_far(_hand(400 + .999*edge)), [0])
        self.assertEqual(_far(_hand(400 + 1.001*edge)), [1])
        self.assertEqual(_far(_hand(400 - 1.001*edge)), [1])
        for v in ("huber", "gls", "bounded"):
            self.assertEqual(_far(_hand((400, 480), reports=v)), [2])
        # An exact subtotal counts, too.
        self.assertEqual(_far(_hand(400 + 1.001*np.sqrt(3.84*g), 0)), [1])

    def test_intervals_of_the_cells_do_not_cross_a_known_sign(self):
        # A table that changed a lot since the earlier one has wide intervals.
        x = np.array([[20, 90, -40], [10, -45, 100], [-4, 12, 15]])
        change = [[.4, 1.6, 1.5], [1.9, .5, .7], [1.8, .6, 1.7]]
        args = dict(b_row=1.1*x.sum(1), b_col=1.1*x.sum(0), ival=x,
                    history=[change*x], level=.9)
        f = igras(**args)
        wide, up = NormalDist().inv_cdf(.95)*f.se, f.x > 0
        self.assertTrue((up & (f.x < wide)).any())
        self.assertTrue((~up & (-f.x < wide)).any())
        self.assertTrue((abs(f.x) > wide).any())
        self.near(f.lower, np.maximum(f.x - wide, np.where(up, 0, -np.inf)),
                  1e-12)
        self.near(f.upper, np.minimum(f.x + wide, np.where(up, np.inf, 0)),
                  1e-12)
        # Totals and subtotals can be of either sign.
        q = f.reconcile.rows
        self.near(q["upper"] - q["estimate"], q["estimate"] - q["lower"],
                  1e-12)
        # The bounds of the user hold as well (row by row, a pair per cell).
        lo, hi = f.x - .5*wide, f.x + .7*wide
        g = igras(**args, bounds=np.column_stack((lo.ravel(), hi.ravel())))
        self.near(g.x, f.x)
        self.near(g.lower, np.maximum(f.lower, lo))
        self.near(g.upper, np.minimum(f.upper, hi))

    def test_the_printed_text_shows_the_doubt(self):
        text = str(_hand(440, doubt=True).reconcile).split("\n")
        self.assertEqual(
            text[3], "Doubt: prior shares 0.02, 0.02; largest probability of "
                     "a wrong report 0.485, of a wrong sum of the table 0.485")
        self.assertTrue(any("doubtful subtotals" in t for t in text))
        self.assertNotIn("Doubt", str(_hand(440).reconcile))


if __name__ == "__main__":
    unittest.main()
