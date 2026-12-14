# -*- coding: utf-8 -*-
"""示例：基线计算 + 一个 GO/NO-GO 可行性判定。"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from info_decision_model import DEFAULTS, compute, analytic

p = dict(DEFAULTS)
out = compute(p)
an = analytic(p)
print("基线：A=%.3f  波动 %.1f%%~%.1f%%  ρ=%.3f" % (out['A'], out['c_pct'], out['d_pct'], out['rho']))
print("超载临界 a*=W/r=%.2f；%s" % (an['a_crit'], an['k_note']))

E_star = p['E0'] * (1 + p['D'])
E_cap = p['z'] * p['r'] * p['W'] * p['T']
bound = p['Amax'] * min(1.0, E_cap / E_star)
print("可行性：E*=%.1f vs E_cap=%.1f → %s（上界 %.3f）"
      % (E_star, E_cap, "GO" if E_star <= E_cap else "NO-GO", bound))
