# -*- coding: utf-8 -*-
"""info-decision-model：信息输入—输出决策模型（统一版 v3）。

一个把"信息量与决策准确性"纳入闭合方程的可计算模型：
    A = Amax · s(E) · ρ · e^(−β·Ω)
其中 s=min(1,E/E*) 充分度、ρ=min(1,y/(r·x)) 相关覆盖度、
Ω=(a·r−W)⁺/W 超载度、β 时间压力敏感度。

快速开始：
    from info_decision_model import compute, DEFAULTS
    out = compute(DEFAULTS)          # 基线 A≈0.516
    out['A'], out['c_pct'], out['d_pct']

定理（详见工作区《定理集_T1_T6.md》）：
    T1  最优接收速率定理（argmax 为区间 [a_eff*, W/r] 或单点 {W/r}）
    T2  相对无知定理（指数遗忘 ⇒ 覆盖度归零）
    T2″ 覆盖度命运三岔定理（衰减尾部阶决定命运）
    T2‴ Price 定律下的必然无知（x 指数增长 ⇒ 覆盖度归零，与衰减形式无关）
    T3  决策窗口定理（argmax 为区间；条件 C 违反时可能出现双峰）
    T4  任务可行性上界（推论级）
    T5  尺度不变性/π 降维（标准结论）
    T6  超载无益定理（模型内推论级）

诚实声明：本模型是"整合性推导"，不声称首次形式化信息超载；
先验工作包括 Hahn et al. 1992、Sims 2003、Matějka & McKay 2015、
Wald 1945、Simon 1955、Jones 2009、Arbesman 2012、Price 1963、
Frazier & Yu 2008、Liu et al. 2023、STRING (ICLR 2025) 等，详见 README。
"""
from .model import (DEFAULTS, VARIABLES, sufficiency, beta_of,
                    y_at, E_at, x_at, compute, analytic)

__all__ = ["DEFAULTS", "VARIABLES", "sufficiency", "beta_of",
           "y_at", "E_at", "x_at", "compute", "analytic"]
__version__ = "0.1.0"
