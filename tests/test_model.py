# -*- coding: utf-8 -*-
"""回归与定理断言测试（stdlib unittest，无第三方依赖）。"""
import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from info_decision_model import DEFAULTS, compute, analytic, y_at, x_at


class TestBaseline(unittest.TestCase):
    def test_baseline_A(self):
        out = compute(dict(DEFAULTS))
        self.assertAlmostEqual(out['A'], 0.516390, places=6)

    def test_baseline_handcalc(self):
        p = dict(DEFAULTS)
        q = 0.9 * min(6 * 0.7, 7)
        yT = 10 * np.exp(-0.5) + (q / 0.05) * (1 - np.exp(-0.5))
        rho = min(1.0, yT / (0.7 * (30 + 40)))
        E = 0.85 * 0.7 * min(yT + 60, 70)
        s = min(1.0, E / 56)
        A = 0.95 * s * rho
        out = compute(p)
        self.assertAlmostEqual(out['q'], q, places=9)
        self.assertAlmostEqual(out['rho'], rho, places=9)
        self.assertAlmostEqual(out['E'], E, places=9)
        self.assertAlmostEqual(out['s'], s, places=9)
        self.assertAlmostEqual(out['A'], A, places=9)


class TestT1(unittest.TestCase):
    def test_plateau_case(self):
        p = dict(DEFAULTS, b=0.0)
        aa = np.linspace(0.5, 20, 600)
        Av = np.array([compute({**p, 'a': a})['A'] for a in aa])
        self.assertLess(aa[np.argmax(Av)], 9.0)          # 平台起点 < W/r
        self.assertTrue(np.all(np.diff(Av[aa >= 10.5]) < 0))  # 超载严格降

    def test_single_point_case(self):
        p = dict(DEFAULTS, x0=1000.0, b=0.0)
        aa = np.linspace(0.5, 20, 600)
        Av = np.array([compute({**p, 'a': a})['A'] for a in aa])
        self.assertAlmostEqual(aa[np.argmax(Av)], 10.0, delta=0.05)  # argmax=W/r


class TestT4(unittest.TestCase):
    def test_bounds(self):
        for kw, expect in [({}, 0.95 * 41.65 / 56),
                           (dict(D=0.95), 0.95 * 41.65 / 78),
                           (dict(W=4, z=0.6, T=5), 0.95 * 8.4 / 56)]:
            p = dict(DEFAULTS, **kw)
            E_star = p['E0'] * (1 + p['D'])
            E_cap = p['z'] * p['r'] * p['W'] * p['T']
            bound = p['Amax'] * min(1.0, E_cap / E_star)
            self.assertAlmostEqual(bound, expect, places=9)
            self.assertLessEqual(compute(p)['A'], bound + 1e-9)


class TestT5(unittest.TestCase):
    def test_scale_invariance(self):
        for mode in ['exp', 'power', 'expsqrt']:
            p1 = dict(DEFAULTS, decay_mode=mode)
            p2 = dict(p1, x0=60, y0=20, E0=80, W=14, a=12, b=8)
            self.assertAlmostEqual(compute(p1)['A'], compute(p2)['A'], places=9)


class TestDecayModes(unittest.TestCase):
    def test_power_ode_residual(self):
        for b_pw in [0.1, 0.15, 0.5, 1.2]:
            p = dict(DEFAULTS, decay_mode='power', delta_power=b_pw)
            q = p['e'] * min(p['a'] * p['r'], p['W'])
            h = 1e-5
            for t in [0.5, 1.0, 3.0, 10.0, 20.0]:
                dydt = (y_at(p, t + h) - y_at(p, t - h)) / (2 * h)
                rhs = q - b_pw * y_at(p, t) / (t + 1.0)
                self.assertLess(abs(dydt - rhs), 1e-4)

    def test_expsqrt_ode_residual(self):
        p = dict(DEFAULTS, decay_mode='expsqrt', delta_sqrt=0.5)
        q = p['e'] * min(p['a'] * p['r'], p['W'])
        h = 1e-5
        for t in [0.5, 1.0, 3.0, 10.0, 20.0]:
            dydt = (y_at(p, t + h) - y_at(p, t - h)) / (2 * h)
            rhs = q - 0.25 * y_at(p, t) / np.sqrt(t + 1.0)
            self.assertLess(abs(dydt - rhs), 1e-3)


class TestT2family(unittest.TestCase):
    def test_expo_growth_kills_coverage(self):
        for mode in ['exp', 'power', 'expsqrt']:
            p = dict(DEFAULTS, decay_mode=mode, x_mode='expo', x_growth=0.05)
            ks = [min(1.0, y_at(p, t) / (p['r'] * x_at(p, t))) for t in [50, 100, 200]]
            self.assertLess(ks[-1], 0.01)  # ρ(200) → 0

    def test_power_law_bounded_lag(self):
        p = dict(DEFAULTS, decay_mode='power', delta_power=1.2)
        an = analytic(p)
        self.assertGreater(an['rho_inf'], 0.0)
        self.assertLess(abs(an['rho_inf'] - 0.614), 0.01)


class TestGuards(unittest.TestCase):
    def test_guards_raise(self):
        with self.assertRaises(ValueError):
            compute(dict(DEFAULTS, W=0.0))
        with self.assertRaises(ValueError):
            compute(dict(DEFAULTS, t0=0.0, decay_mode='power'))

    def test_delta_zero_analytic_branch(self):
        out = compute(dict(DEFAULTS, delta=0.0))
        self.assertTrue(np.isfinite(out['A']) and 0 <= out['A'] <= 0.95)


if __name__ == "__main__":
    unittest.main(verbosity=2)
