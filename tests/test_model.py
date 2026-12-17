# -*- coding: utf-8 -*-
"""回归与定理断言测试（stdlib unittest，仅依赖 numpy）。
覆盖：基线手算、T1/T3/T4/T5、三种衰减模式、x 增长模式、守卫、
随机参数网格不变量（1000 组）、校准可复现性（β0/α4，多种子）。
"""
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
        self.assertLess(aa[np.argmax(Av)], 9.0)
        self.assertTrue(np.all(np.diff(Av[aa >= 10.5]) < 0))

    def test_single_point_case(self):
        p = dict(DEFAULTS, x0=1000.0, b=0.0)
        aa = np.linspace(0.5, 20, 600)
        Av = np.array([compute({**p, 'a': a})['A'] for a in aa])
        self.assertAlmostEqual(aa[np.argmax(Av)], 10.0, delta=0.05)


class TestT3(unittest.TestCase):
    def test_plateau_interval_exists(self):
        p = dict(DEFAULTS)
        a_opt = p['W'] / p['r']
        TT = np.linspace(0.5, 40, 4000)
        As = np.array([compute({**p, 'a': a_opt, 'T': float(T)})['A'] for T in TT])
        peak = As.max()
        mask = As >= peak - 1e-4
        idx = np.where(mask)[0]
        self.assertAlmostEqual(peak, 0.95, places=6)
        self.assertGreater(TT[idx[-1]] - TT[idx[0]], 5.0)   # 平台宽 > 5
        self.assertLess(As[int(5 / 40 * 3999)], 0.4)        # T=5 显著低于峰值

    def test_double_peak_counterexample(self):
        p = dict(DEFAULTS, a=1.0, b=10.0, D=0.0, delta=0.01)
        TT = np.linspace(0.5, 50, 4000)
        As = np.array([compute({**p, 'T': float(T)})['A'] for T in TT])
        d = np.diff(As)
        n_turns = int(np.sum(np.diff(np.sign(d)) != 0))
        self.assertGreaterEqual(n_turns, 3)                  # 双峰：至少 3 个拐点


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
        for b_pw in [0.1, 0.15, 0.5, 0.8, 1.2]:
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

    def test_mode_continuity_at_t0(self):
        t = 0.0
        for mode in ['exp', 'power', 'expsqrt']:
            p = dict(DEFAULTS, decay_mode=mode)
            self.assertAlmostEqual(y_at(p, t), p['y0'], places=9)


class TestT2family(unittest.TestCase):
    def test_expo_growth_kills_coverage(self):
        for mode in ['exp', 'power', 'expsqrt']:
            p = dict(DEFAULTS, decay_mode=mode, x_mode='expo', x_growth=0.05)
            ks = [min(1.0, y_at(p, t) / (p['r'] * x_at(p, t))) for t in [50, 100, 200]]
            self.assertLess(ks[-1], 0.01)

    def test_power_law_bounded_lag(self):
        # rho_inf = min(1, q/((b+1) r b_gen))：b=0.15 时未截断值 1.17 → 截断为 1.0（第三轮修）
        for b_pw, expect in [(0.15, 1.0), (0.5, 0.90), (1.2, 0.61)]:
            p = dict(DEFAULTS, decay_mode='power', delta_power=b_pw)
            an = analytic(p)
            self.assertGreater(an['rho_inf'], 0.0)
            self.assertLessEqual(an['rho_inf'], 1.0)
            self.assertAlmostEqual(an['rho_inf'], expect, delta=0.05)


class TestGuards(unittest.TestCase):
    def test_guards_raise(self):
        with self.assertRaises(ValueError):
            compute(dict(DEFAULTS, W=0.0))
        with self.assertRaises(ValueError):
            compute(dict(DEFAULTS, t0=0.0, decay_mode='power'))

    def test_delta_zero_analytic_branch(self):
        out = compute(dict(DEFAULTS, delta=0.0))
        self.assertTrue(np.isfinite(out['A']) and 0 <= out['A'] <= 0.95)


class TestInvariantsRandomGrid(unittest.TestCase):
    """1000 组随机参数的不变量检查（加大测试数据量）。"""

    def test_random_grid(self):
        rng = np.random.default_rng(20261215)
        for _ in range(1000):
            p = dict(DEFAULTS)
            p['a'] = float(rng.uniform(0, 25))
            p['b'] = float(rng.uniform(0, 20))
            p['z'] = float(rng.uniform(0.01, 1.0))
            p['r'] = float(rng.uniform(0.01, 1.0))
            p['W'] = float(rng.uniform(0.5, 15))
            p['T'] = float(rng.uniform(0.1, 50))
            p['D'] = float(rng.uniform(0, 1))
            p['e'] = float(rng.uniform(0.01, 1))
            p['delta'] = float(rng.uniform(0, 0.5))
            p['E0'] = float(rng.uniform(0.1, 200))
            p['decay_mode'] = rng.choice(['exp', 'power', 'expsqrt'])
            p['x_mode'] = rng.choice(['linear', 'expo'])
            o = compute(p)
            self.assertTrue(np.isfinite(o['A']))
            self.assertGreaterEqual(o['A'], -1e-9)
            self.assertLessEqual(o['A'], p['Amax'] + 1e-9)
            self.assertGreaterEqual(o['rho'], 0)
            self.assertLessEqual(o['rho'], 1)
            self.assertGreaterEqual(o['F'], 0)
            self.assertLessEqual(o['F'], 1)
            self.assertLessEqual(o['c_pct'], o['d_pct'] + 1e-9)
            self.assertGreaterEqual(o['loss'], -1e-9)


class TestCalibrationReproducibility(unittest.TestCase):
    """P1-5 校准的可复现性：β0*、α4* 在多种子下落在稳定区间。"""

    def _calibrate(self, seed, N=800):
        rng = np.random.default_rng(seed)
        pop = []
        for _ in range(N):
            p = dict(DEFAULTS)
            p['a'] = float(rng.uniform(1.0, 22.0))
            p['b'] = float(rng.uniform(0.0, 12.0))
            p['z'] = float(rng.uniform(0.5, 1.0))
            p['r'] = float(rng.uniform(0.3, 0.9))
            p['D'] = float(rng.uniform(0.0, 0.8))
            pop.append(p)
        Omega = np.array([compute(p)['Omega'] for p in pop])
        A = np.array([compute(p)['A'] for p in pop])
        mask = Omega > 0
        Om, Am = Omega[mask], A[mask]

        def corr_beta(b0):
            AA = np.array([compute({**p, 'beta0': b0})['A'] for p in pop])[mask]
            r = np.corrcoef(Om, AA)[0, 1]
            return 0.5 * np.log((1 + r) / (1 - r))

        lo, hi = 0.01, 5.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if corr_beta(mid) > np.tanh(-0.20):   # 正确目标 r=tanh(z)（v2 修正）
                lo = mid
            else:
                hi = mid
        beta0_star = 0.5 * (lo + hi)

        p0 = dict(DEFAULTS)
        noise_F = np.array([p0['a1'] * (1 - p['z']) + p0['a2'] * (1 - compute(p)['rho'])
                            + p0['a3'] * (min(p['a'], p['b']) / p['W']) * p['sigma'] for p in pop])
        sd_Om, sd_nf = Omega.std(), noise_F.std()
        r_target = np.tanh(0.48)                  # 正确目标 r=tanh(z)（v2 修正）
        alpha4_star = (sd_nf / sd_Om) * r_target / np.sqrt(1 - r_target ** 2)
        return beta0_star, alpha4_star

    def test_calibration_stable_across_seeds(self):
        for seed in [7, 99, 2026]:
            b0, a4 = self._calibrate(seed)
            self.assertGreater(b0, 0.20)
            self.assertLess(b0, 0.40)
            self.assertGreater(a4, 0.08)
            self.assertLess(a4, 0.20)


class TestE5(unittest.TestCase):
    """E5 机器同构律（v2 锚点）——与 examples/e5_llm_ucurve.py 常量耦合（visualize 打桩，无需 PIL）。"""

    @classmethod
    def setUpClass(cls):
        import types
        ex_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples')
        sys.path.insert(0, ex_dir)
        viz = types.ModuleType('visualize')
        for name in ['new_canvas', 'text_c', 'text_l', 'C_INK', 'C_GRAY', 'C_ACCENT',
                     'C_ORANGE', 'C_RED', 'C_GREEN']:
            setattr(viz, name, None)
        sys.modules['visualize'] = viz
        import e5_llm_ucurve as e5m
        cls.e5m = e5m

    def test_anchors_from_implementation(self):
        e5m = self.e5m
        self.assertAlmostEqual(e5m.A_MID / e5m.A_START, 0.7098, places=4)
        self.assertAlmostEqual(e5m.A_START / (1 + (32 / e5m.NC) ** e5m.HILL), 0.127, places=3)
        self.assertAlmostEqual((e5m.A_END - e5m.A_MID) / (e5m.A_START - e5m.A_MID), 0.4273, places=4)

    def test_sensitivity_range(self):
        e5m = self.e5m

        def A_mid_32K(A_edge, A_mid_4K=e5m.A_MID):
            r_min = A_mid_4K / A_edge
            Nc = 4.0 / (1.0 / r_min - 1.0) ** (1 / e5m.HILL)
            return A_edge / (1 + (32 / Nc) ** e5m.HILL)

        vals = [A_mid_32K(e) for e in [e5m.A_START, 0.695, e5m.A_END]]
        self.assertAlmostEqual(vals[0], 0.127, places=3)
        self.assertAlmostEqual(vals[1], 0.153, places=3)
        self.assertAlmostEqual(vals[2], 0.203, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
