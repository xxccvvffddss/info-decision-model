# -*- coding: utf-8 -*-
"""
P1-5 校准 v2（修正版）：用 Graf & Antoni (2023) 元分析标定模型自由参数。
修正（依据 workbuddy 外部核查，主理人已独立验证）：
  1) Fisher z 误当相关系数 → 目标改用 r = tanh(z)：
     r(回避)=tanh(0.29)=0.2821, r(倦怠)=tanh(0.48)=0.4462,
     r(绩效)=tanh(-0.20)=-0.1974, r(满意度)=tanh(-0.26)=-0.2543；
  2) β0 的校准值依赖人群设计（a 上限）→ 输出稳健性表，不再声称"不是巧合"；
  3) α4 用含协方差的数值求解（noise_F 与 Ω 不完全独立），不再用近似闭式。
"""
import sys
import numpy as np
sys.path.insert(0, r'C:\Users\yangl\Documents\deepseek-harness\default-workspace\info_decision_review')
from model_v3 import DEFAULTS, compute

R_PERF = np.tanh(-0.20)    # -0.1974
R_BURN = np.tanh(0.48)     # 0.4462
R_AVOID = np.tanh(0.29)    # 0.2821
R_SAT = np.tanh(-0.26)     # -0.2543


def make_population(seed, N, a_max):
    rng = np.random.default_rng(seed)
    pop = []
    for _ in range(N):
        p = dict(DEFAULTS)
        p['a'] = float(rng.uniform(1.0, a_max))
        p['b'] = float(rng.uniform(0.0, 12.0))
        p['z'] = float(rng.uniform(0.5, 1.0))
        p['r'] = float(rng.uniform(0.3, 0.9))
        p['D'] = float(rng.uniform(0.0, 0.8))
        pop.append(p)
    return pop


def calibrate_beta0(pop, target):
    Omega = np.array([compute(p)['Omega'] for p in pop])
    mask = Omega > 0
    Om = Omega[mask]

    def corr(b0):
        AA = np.array([compute({**p, 'beta0': b0})['A'] for p in pop])[mask]
        return np.corrcoef(Om, AA)[0, 1]

    lo, hi = 0.01, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if corr(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), corr(0.5 * (lo + hi))


def calibrate_alpha4(pop, target):
    Omega = np.array([compute(p)['Omega'] for p in pop])
    p0 = dict(DEFAULTS)
    noise_F = np.array([p0['a1'] * (1 - p['z']) + p0['a2'] * (1 - compute(p)['rho'])
                        + p0['a3'] * (min(p['a'], p['b']) / p['W']) * p['sigma'] for p in pop])

    def corr(a4):
        F = noise_F + a4 * Omega
        return np.corrcoef(Omega, F)[0, 1]

    lo, hi = 0.001, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if corr(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), corr(0.5 * (lo + hi))


if __name__ == "__main__":
    # 1) β0 稳健性表（人群设计敏感性）
    print("== β0 稳健性（tanh(-0.20)=%.4f） ==" % R_PERF)
    for a_max in [12, 22, 30, 40]:
        pop = make_population(42, 2000, a_max)
        b0, r = calibrate_beta0(pop, R_PERF)
        print("  a上限=%.0f -> β0*=%.4f (达成 r=%.4f)" % (a_max, b0, r))

    # 2) α4（主校准，a上限=22 名义设计）
    pop = make_population(42, 2000, 22)
    a4, r_ach = calibrate_alpha4(pop, R_BURN)
    print("== α4（tanh(0.48)=%.4f） ==" % R_BURN)
    print("  α4*=%.4f (达成 r=%.4f)" % (a4, r_ach))

    # 3) 回避/满意度残差（tanh 修正）
    Omega = np.array([compute(p)['Omega'] for p in pop])
    sd_Om = Omega.std()
    for name, r_t in [("回避", R_AVOID), ("满意度", R_SAT)]:
        sig_eps = sd_Om * np.sqrt(1 / r_t ** 2 - 1)
        print("%s: r=%.4f, R^2=%.4f -> 残差 sd(eps)=%.4f (c=1)" % (name, r_t, r_t ** 2, sig_eps))
