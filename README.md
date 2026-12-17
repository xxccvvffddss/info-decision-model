# 信息—决策模型（info-decision-model）

![CI](https://github.com/xxccvvffddss/info-decision-model/actions/workflows/ci.yml/badge.svg)（⚠️ 待 workflow scope 授权并推送 ci.yml 后生效）

一个把"信息量与决策准确性"纳入闭合方程的可计算模型，附八条定理（T1–T6 及 T2″/T2‴，含修正史与前提条件）。

## 核心方程

```
A = Amax · s(E) · ρ · e^(−β·Ω)

s  = min(1, E/E*)          充分度：手里的"有效且准确"信息够不够
ρ  = min(1, y/(r·x))       相关覆盖度：懂的是不是"该懂的"的比例
Ω  = (a·r − W)⁺ / W        超载度：进水速度超过脑容量多少
β  = β0·Tref / max(1,τ)    时间压力：剩余时间越少，超载伤害越大
E  = z·r·min(y+aT, W·T)    有效信息（容量封顶）
dy/dt = q − δ(t)·y         知识吸收与遗忘（支持指数/幂律/exp(−c√t) 三种遗忘）
x  = x0 + b·t  或  x0·e^(g·t)   信息增长（线性 或 Price 定律指数增长）
```

## 快速开始

```python
from info_decision_model import compute, DEFAULTS

out = compute(DEFAULTS)
print(out['A'], out['c_pct'], out['d_pct'])   # 0.516… 11.2 18.2
```

> 运行测试：`python -m unittest discover -s tests -v`（仅需 numpy）

## 定理一览（详见包内 docs/定理集_T1_T6.md）

| 定理 | 内容 | 级别 |
|---|---|---|
| T1 | 最优接收速率：argmax 是区间 [a_eff*, W/r]（或单点 {W/r}），超载严格有害 | 结构结论 |
| T2 | 指数遗忘 ⇒ 相关覆盖度 → 0（相对无知必然） | 结构结论 |
| T2″ | 覆盖度命运三岔：常数δ→0（快）/ exp(−c√t)→0（慢）/ 幂律→常数（有界滞后） | 结构结论 |
| T2‴ | x 指数增长（Price 定律）⇒ 覆盖度 → 0，与衰减形式无关 | 结构结论 |
| T3 | 决策窗口：argmax 是区间；条件 C 违反时可能出现双峰 | 结构结论 |
| T4 | 可行性上界 A ≤ Amax·min(1, E_cap/E*)（GO/NO-GO 判据） | 推论级 |
| T5 | 尺度不变性：只依赖无量纲比例（π 降维） | 标准结论 |
| T6 | 超载无益：∂loss/∂Ω > 0（模型内） | 推论级 |

## 诚实声明（请引用本模型时一并声明）

1. **本模型是"整合性推导"**：不声称首次形式化信息超载。先验工作包括但不限于：
   Jacoby et al. 1974；Schroder, Driver & Streufert 1967；**Hahn, Lawson & Lee 1992**（超载条件与时间压力的机制祖先）；
   Sims 2003 / Matějka & McKay 2015（理性疏忽）；Wald 1945（SPRT）；Simon 1955（满足化/注意力稀缺）；
   Jones 2009（Burden of Knowledge）；Price 1963（文献指数增长）；Arbesman 2012（Half-Life of Facts）；
   Kępiński（"信息代谢"概念）；Frazier & Yu 2008；Liu et al. 2023（Lost in the Middle）；
   STRING（An et al., ICLR 2025）；Tishby et al. 1999（信息瓶颈）。
2. **反对阵营已纳入**：Scheibehenne et al. 2010（选择过载均值≈0）、Russo 1974（more information is better）、
   scaling laws（Kaplan 2020 / Hoffmann 2022）——超载危害在本模型中是**有条件的**（Ω>0 且经 β 放大），
   scaling laws 与 T1/T6 不矛盾（训练期容量增长 vs 推理期固定容量超载，统一为 W=W(params, N)）。
3. **参数状态**：W（4±1~7±2 组块）、λ=2.25、θ=0.3、δ/幂律指数 b∈[0.1,0.5] 有实证锚点；
   **β0=0.3046、α4=0.1167 已用 Graf & Antoni (2023) 元分析校准**（见"校准状态"；⚠️ β0 值依赖人群设计）；
   e、σ、E0、α1–α3 等仍为待定参数——本模型展示的是**机制**，不是精确预测。
4. **前提条件**：每条定理的成立前提见定理集"前提总表"（如 T2″ 要求 x 线性增长；T6 要求 Ω>0 且 F<1）。

## 校准状态（P1-5 v2，2026-12，含外部核查修正）

已用 Graf & Antoni (2023, EJWOP) 元分析四个效应量完成校准（脚本：`examples/calibrate_graf_antoni.py`；正确目标 **r=tanh(z)**）：

| 参数 | 目标（r=tanh(z)） | 校准值 | 说明 |
|---|---|---|---|
| β0（超载敏感度） | 绩效 r=−0.197 | **0.3046** | ⚠️ 值依赖人群设计（a 上限 12→40 时 β0\* 从 0.77→0.17）；"非拟合"旧表述已撤回 |
| α4（波动-超载权重） | 倦怠 r=+0.446 | **0.1167** | 含协方差精确解，精确达成 |
| 回避/满意度输出噪声 | r=+0.282 / −0.254 | σ_ε=1.353 / 1.513 | 线性输出模型的方差分解（R²=r²=tanh²(z)） |

方法、结果与局限详见 `docs/P1-5校准报告.md`。局限：回避/倦怠/满意度映射为线性代理；元分析为横断面相关；"感知超载"≠客观 Ω；β0 与人群异质性不可分离。

## 目录结构

```
info-decision-model/
├── info_decision_model/       # 模型包（model.py：闭合方程 + 三种遗忘模式 + x 增长模式）
├── tests/test_model.py        # 19 项回归与定理断言（unittest，仅依赖 numpy）
├── docs/                      # 定理集与校准报告（含前提总表与局限）
├── examples/
│   ├── demo.py                # 基线 + GO/NO-GO 示例
│   ├── calibrate_graf_antoni.py  # P1-5 校准脚本（可复现）
│   ├── e5_llm_ucurve.py       # E5 机器同构律（自带 visualize.py 绘图）
│   └── visualize.py           # 绘图工具（供 e5 示例使用）
├── .github/workflows/ci.yml   # CI：Python 3.9–3.12 自动跑全部测试（⚠️ 文件已就绪，待 workflow scope 授权后推送）
├── pyproject.toml / LICENSE / README.md
```

## 许可

MIT。欢迎外部红队：请以 Issue/PR 形式提交反例、计算复核或新定理。

