import unittest

import numpy as np

from igras import igras_dynamic


class DynamicTables(unittest.TestCase):
    def test_measurement_gain(self):
        s = [100, 100]
        f = igras_dynamic([[60, 40], [40, 60]], s, s,
                          tables=[[60, 40, 40, 60], [70, 30, 30, 70]], prob=[.6,
                              .4],
                          query=[[1, 0, 0, 0], [0, 1, 0, 1]])
        np.testing.assert_allclose(f.expected_wape, [8, 9.6])
        np.testing.assert_allclose(f.acquisition[:, 2], [8, 0], atol=1e-12)

    def test_dynamic_exports(self):
        import igras
        import igras.dynamic as module
        for name in module.__all__:
            self.assertIs(getattr(module, name), getattr(igras, name))

    def test_extreme_prior(self):
        s = [100, 100]
        a = [[60, 40], [40, 60]]
        tables = [[60, 40, 40, 60], [70, 30, 30, 70]]
        # Equal and opposite log likelihoods restore the initial odds.
        f = igras_dynamic(
            a, s, s, history=[tables[0]], tables=tables, prob=[.6, .4],
            innovation=.25, individual=0, pooled=0, robust=0,
            sub=[[1, 0, 0, 0]], b_sub=70, se_sub=.125, p_bad=0)
        np.testing.assert_allclose(f.weights[:, 3], [.6, .4], rtol=1e-11)
        self.assertAlmostEqual(f.expected_wape[0], 8, places=10)
        g = igras_dynamic(
            a, s, s, history=[tables[0]], tables=tables,
            innovation=1, individual=1e10, pooled=0)
        np.testing.assert_allclose(g.forecast_sd, np.sqrt(2), rtol=1e-11)

    def test_tied_loss(self):
        s = [106] * 6
        raw = ["210010 111001 001111 001201 020101 101020",
               "110011 001021 021100 000211 211000 101101",
               "020101 001120 000022 310000 111100 002101",
               "000112 201010 120100 100021 012001 011200"]
        tables = np.array([[1 + 25 * int(v) for v in z if v != " "]
                           for z in raw])
        for scale in [1, 1000, 10000]:
            f = igras_dynamic(tables[0].reshape(6, 6) / scale, s, s,
                              tables=tables)
            self.assertAlmostEqual(f.expected_wape[0], 42500 / 636, places=10)
            distance = np.sum((f.x.ravel() - tables.mean(0)) ** 2)
            self.assertAlmostEqual(distance, 2827.592329545455, places=8)
