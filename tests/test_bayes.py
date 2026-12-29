import unittest

import numpy as np

from igras import (igras_bayes, igras_reduced, scenario_prior, table_prior,
    source_prior)


class BayesianTables(unittest.TestCase):
    def test_scenarios_and_reduced_prediction(self):
        a = np.array([[60., 40.], [40., 60.]])
        b = np.array([[70., 30.], [30., 70.]])
        s = [100, 100]
        prior = scenario_prior([a, b], [.6, .4], [False, True])
        f = igras_bayes(s, s, a, prior=prior)
        np.testing.assert_allclose(f.x, a)
        np.testing.assert_allclose(f.expected_wape, [8, 9.6])
        a[0, 0] = np.nan
        x = igras_reduced(s, s, a, (3, 3)).x
        self.assertAlmostEqual(x[0, 0], 60.)

    def test_correlated_survey(self):
        s = [100, 100]
        f = igras_bayes(s, s, [[60, 40], [40, 60]], sub=np.eye(4)[[0, 3]],
                        b_sub=[72, 68], se_sub=2, source=["a", "a"],
                        prior=table_prior(sd=4, p_change=.1,
                                          shift=[[10, -10], [-10, 10]],
                                              inflation=2),
                        reliability=source_prior(p_bad=.05, p_bad_change=.15,
                            rho=.6))
        self.assertAlmostEqual(f.x[0, 0], 69.7036624145561)
        self.assertAlmostEqual(f.p_change, .877159200725057)
