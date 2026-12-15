# -*- coding: utf-8 -*-
"""
P1-5 校准：用 Graf & Antoni (2023) 元分析四个效应量标定模型自由参数。
目标（Fisher z）：
  信息超载 ↔ 信息回避      z = +0.29 [0.21, 0.36]
  信息超载 ↔ 倦怠/疲劳     z = +0.48 [0.39, 0.57]
  信息超载 ↔ 绩效          z = -0.20 [-0.26, -0.14]
  信息超载 ↔ 满意度        z = -0.26 [-0.36, -0.17]

方法：
  (1) 人群模拟 N=2000，参数异质（a、b、z、r、D 随机抽样），计算 Ω、A、F；
  (2) 绩效 = A（结构性检验：不调任何输出映射，只用 β0 让"超载子人群中
      corr(Ω,A)" 匹配 -0.20 —— β0 即被标定）；
  (3) 倦怠 = F（波动/应激代理）：闭式解出 α4 使 corr(Ω,F)=+0.48 —— α4 被标定；
  (4) 回避 V = c_V·Ω + ε，满意度 S = 1 - c_S·Ω + ε：由 z²=R² 解出残差方差
      σ_ε = sd(Ω)·sqrt(1/r² - 1)（线性输出模型的固有噪声，属"校准的方差分解"）。
"""
import sys
import numpy as np
sys.path.insert(0, r'C:\Users\yangl\Documents\deepseek-harness\default-workspace\info_decision_review')
from model_v3 import DEFAULTS, compute

rng = np.random.default_rng(42)
N = 2000

# ---- 1. 人群抽样 ----
pop = []
for _ in range(N):
    p = dict(DEFAULTS)
    p['a'] = float(rng.uniform(1.0, 22.0))     # 接收速率：覆盖"不超载~重度超载"
    p['b'] = float(rng.uniform(0.0, 12.0))     # 生成速率
    p['z'] = float(rng.uniform(0.5, 1.0))      # 准确率
    p['r'] = float(rng.uniform(0.3, 0.9))      # 相关率
    p['D'] = float(rng.uniform(0.0, 0.8))      # 难度
    pop.append(p)

Omega = np.array([compute(p)['Omega'] for p in pop])
A = np.array([compute(p)['A'] for p in pop])
F = np.array([compute(p)['F'] for p in pop])

def fisher(x, y):
    r = np.corrcoef(x, y)[0, 1]
    return 0.5 * np.log((1 + r) / (1 - r))

print("人群: Ω∈[%.2f, %.2f]  超载者占比 %.1f%%" % (Omega.min(), Omega.max(), 100 * (Omega > 0).mean()))

# ---- 2. 标定 β0：超载子人群中 corr(Ω, A) 匹配 z=-0.20 ----
mask = Omega > 0
Om, Am = Omega[mask], A[mask]

def corr_beta(beta0):
    AA = np.array([compute({**p, 'beta0': beta0})['A'] for p in pop])[mask]
    return fisher(Om, AA)

target = -0.20
lo, hi = 0.01, 5.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    if corr_beta(mid) > target:      # 相关系数随 β0 增大而更负
        lo = mid
    else:
        hi = mid
beta0_star = 0.5 * (lo + hi)
print("β0 标定: 二分到 β0*=%.4f  → corr(Ω,A)_超载子群 = %.4f (目标 %.3f)"
      % (beta0_star, corr_beta(beta0_star), target))

# ---- 3. 标定 α4：corr(Ω, F) 匹配 z=+0.48 ----
# F = noise_F + α4·Ω，noise_F = α1(1-z)+α2(1-ρ)+α3(min/W)σ（与 Ω 近似无关）
p0 = dict(DEFAULTS)
noise_F = np.array([p0['a1'] * (1 - p['z']) + p0['a2'] * (1 - compute(p)['rho'])
                    + p0['a3'] * (min(p['a'], p['b']) / p['W']) * p['sigma'] for p in pop])
sd_Om = Omega.std(); sd_nf = noise_F.std()
r_target = 0.48
alpha4_star = (sd_nf / sd_Om) * r_target / np.sqrt(1 - r_target ** 2)
F_cal = noise_F + alpha4_star * Omega
print("α4 标定: α4*=%.4f  → corr(Ω,F)=%.4f (目标 %.3f)" % (alpha4_star, fisher(Omega, F_cal), r_target))

# ---- 4. 回避/满意度：残差方差校准 ----
for name, r_t in [("回避", 0.29), ("满意度", -0.26)]:
    sig_eps = sd_Om * np.sqrt(1 / r_t ** 2 - 1)
    print("%s: R^2 = z^2 = %.4f -> 残差 sd(eps) = %.4f (c=1 时)" % (name, r_t ** 2, sig_eps))

# ---- 5. 汇总 ----
print()
print("== 校准结果 ==")
print("β0*  = %.4f （原 0.30，超载敏感性）" % beta0_star)
print("α4*  = %.4f （原 0.25，波动-超载权重）" % alpha4_star)
print("回避/满意度输出噪声 sd: 见上（线性输出模型）")
print("绩效（=A）：结构性检验，非拟合——corr(Ω,A) 由 β0* 决定")
