# 信息—决策模型（info-decision-model）

一个把"信息量与决策准确性"纳入闭合方程的可计算模型，附六条定理（含修正史与前提条件）。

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

## 定理一览（详见工作区《定理集_T1_T6.md》）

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
   e、σ、E0 等为待定参数，尚未经真实数据校准——本模型展示的是**机制**，不是精确预测。
4. **前提条件**：每条定理的成立前提见定理集"前提总表"（如 T2″ 要求 x 线性增长；T6 要求 Ω>0 且 F<1）。

## 许可

MIT。欢迎外部红队：请以 Issue/PR 形式提交反例、计算复核或新定理。
