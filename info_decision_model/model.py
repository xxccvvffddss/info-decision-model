# -*- coding: utf-8 -*-
"""
信息量与决策准确性：统一模型 v3（P0 修复版）
============================================
对 v1/v2 的统一与修复（见《对抗审查与深化路线图.md》P0 执行记录）：

- 统一准确性函数（机制式，替代 v2 的高斯式）：
      A = Amax · s(E) · ρ · exp(-β·Ω)
  其中 s=min(1, E/E*) 为饱和充分度（分段线性，取自"分段线性"备选形式），
  ρ=min(1, y/(r·x)) 为相关覆盖度，Ω=(a·r-W)+/W 为超载度。
  修复 A1（A 与 b 无关）、A5（v1/v2 两套函数）、A3（高斯右尾不可达）：
  倒U的上升支=信息不足，下降支=超载 Ω（Hahn et al. 1992：下降支仅在超载条件下出现）。

- 统一时间压力规格（修复 A6）：
      β = β0 · Tref / max(1, τ_剩余)
  静态模型 τ_剩余=T；动态决策 τ_剩余=T-t。单一公式，两处共用。

- 单位桥（修复 A10 表述缺口）：
      1 信息量单位 = 1 组块(chunk)；1 时间单位 = 1 加工周期(cycle)。
      W=7 组块/周期（Miller 7±2；Cowan 4±1 为保守取值）。a、b、q 同单位。
      E0=40 组块为所需准确相关信息量基础值（待定参数，列入 P1-6 校准）。

- 覆盖度动态如实呈现（修复 A4）：
      真实动力学 dy/dt=q-δy ⇒ y 饱和于 q/δ，而 x 线性增长 ⇒ b>0 时 k→0。
      不再使用隐含 dy/dt=a 的简化式 dk/dt=(a-bk)/(x+bt)。

- π 降维（定理 T5）：A 对信息量单位的整体缩放不变，只依赖以下无量纲组合：
      E/E*、a·r/W（超载度）、b·T/x0（信息爆炸强度）、δ·T（遗忘-时间窗比）、
      y0/x0（初始覆盖）、Tref/T（时间压力）、以及 z、r、e、D、σ、β0、Amax。
      含义：绝对量（如 W 的具体数值）不可识别，只有这些比例可被数据标定。

- 衰减模式（δ 标定，见《δ标定与衰减修正.md》）：
      decay_mode='exp'（默认）：常数 δ>0 指数衰减（工程近似；文献主流为幂律，
      但指数形式保证稳态 y*=q/δ，便于解析；δ=0 走解析分支）；
      decay_mode='power'：δ(t)=delta_power/(t+t0) 幂律衰减（Wixted & Ebbesen 1991；
      FSRS decay∈[0.1,0.8] 默认 0.15；Ebbinghaus b≈0.13）；
      decay_mode='expsqrt'：exp(-c√t)（Radvansky 2024 最佳形式之一）。
      幂律下 y 无稳态、近似线性增长（q·t/(b+1)），相关覆盖度趋于
      ρ∞=q/((b+1)·r·b_gen)——有界相对落后（定理 T2'' 第三支）。
- x 增长模式（Price 定律回应，见《新颖性自查_prior_art.md》）：
      x_mode='linear'：x=x0+b·t（T2/T2''/T2''' 的前提）；
      x_mode='expo'：x=x0·e^(g·t)（Price 1963 文献指数增长）——
      此时容量有限的 y 为线性/次线性，ρ→0 与衰减形式无关（定理 T2'''）。
"""
import numpy as np

VARIABLES = [
    ("x", "x(t)=x0+b·t", "stock", "总体信息量", "组块", "[0,∞)", "x0=30"),
    ("y", "dy/dt=q-δ·y", "stock", "已知信息量", "组块", "[0,∞)", "y0=10"),
    ("z", "信息准确率", "quality", "信息准确率", "无量纲", "[0,1]", "0.85"),
    ("a", "接收速率", "flow", "单位时间接收信息量", "组块/周期", "[0,∞)", "6"),
    ("b", "生成速率", "flow", "单位时间新信息量", "组块/周期", "[0,∞)", "4"),
    ("c%~d%", "判断波动区间", "result", "决策者判断不稳定度", "%", "[0,100]", "输出"),
    ("W", "加工容量", "capacity", "认知加工天花板", "组块/周期", "[3,7]", "7(Miller)"),
    ("T", "决策时间窗", "context", "可用决策时间", "周期", "(0,∞)", "10"),
    ("r", "信息相关率", "quality", "相关信息占比", "无量纲", "[0,1]", "0.7"),
    ("δ", "时效衰减率", "capacity", "旧知识贬值速率", "1/周期", "[0,1]", "0.05(待定)"),
    ("D", "任务难度/偏好不确定性", "context", "抬升所需信息量", "无量纲", "[0,1]", "0.4"),
    ("e", "转换效率", "capacity", "接收→可用转化率", "无量纲", "[0,1]", "0.9(待定)"),
    ("σ", "信息不一致度", "quality", "多源/新旧信息冲突", "无量纲", "[0,1]", "0.3(待定)"),
    ("L", "决策损失", "context", "错误决策代价", "效用", "(0,∞)", "100"),
]

DEFAULTS = dict(
    x0=30.0, y0=10.0,
    z=0.85,
    a=6.0, b=4.0,
    W=7.0,            # Miller 7±2 组块/周期（Cowan 4±1 为保守取值）
    r=0.70,
    delta=0.05, e=0.90, sigma=0.30,
    D=0.40, T=10.0, L=100.0,
    Amax=0.95, E0=40.0,   # E0：所需准确相关信息量基础值（组块，待定）
    beta0=0.3046, Tref=10.0,   # 超载敏感度：校准自 Graf&Antoni(2023) 绩效 z=-0.20（r=tanh z）；⚠️ 值依赖人群设计（a上限12→40 时 β0* 从0.77→0.17，见 P1-5校准报告 v2）
    decay_mode='exp',      # 'exp'=常数δ指数衰减；'power'=幂律 δ(t)=b/(t+t0)；'expsqrt'=exp(-c√t)
    delta_power=0.15,      # 幂律指数 b（FSRS 默认 0.1542；Ebbinghaus b≈0.13；区间[0.1,0.5]）
    delta_sqrt=0.5,        # exp(-c√t) 系数（Radvansky 2024 最佳形式之一；定理 T2'' 中支）
    t0=1.0,                # 时间偏移（天）
    x_mode='linear',       # 总体信息增长模式：'linear'=x0+b·t；'expo'=x0·e^(g·t)（Price 定律）
    x_growth=0.05,         # expo 模式的增长率 g（Price 定律：文献量指数增长）
    lam=2.25,
    a1=0.30, a2=0.25, a3=0.20, a4=0.1167,   # 波动权重；a4 校准自 Graf&Antoni(2023) 倦怠 z=+0.48（r=tanh z=0.446，含协方差精确解）
    eps0=0.02, eps1=0.05,
)


def sufficiency(E, Estar):
    """充分度（饱和分段线性）：E<E* 时线性上升，足够后恒为 1。
    倒U下降支由超载 Ω 提供，不放在这里（避免 v2 的高斯右尾不可达问题）。"""
    return np.minimum(1.0, E / np.maximum(1e-9, Estar))


def beta_of(p, remaining):
    """超载敏感度（统一规格）：β = β0·Tref/max(1, τ_剩余)。
    静态决策 τ_剩余=T；动态决策（t 时刻、截止 T）τ_剩余=T-t。支持数组输入。"""
    return p['beta0'] * p['Tref'] / np.maximum(1.0, np.asarray(remaining, dtype=float))


def y_at(p, t):
    """t 时刻的已知信息量 y(t)（按 decay_mode 选择衰减形式）。"""
    q = p['e'] * min(p['a'] * p['r'], p['W'])
    mode = p.get('decay_mode', 'exp')
    t_arr = np.asarray(t, dtype=float)
    scalar = t_arr.ndim == 0
    t_arr = np.atleast_1d(t_arr)
    if mode == 'power':
        b_pw = p.get('delta_power', 0.15)
        t0 = p.get('t0', 1.0)
        y = (t0 / (t_arr + t0)) ** b_pw * (
            p['y0'] + (q / t0 ** b_pw)
            * ((t_arr + t0) ** (b_pw + 1) - t0 ** (b_pw + 1)) / (b_pw + 1))
    elif mode == 'expsqrt':
        c = p.get('delta_sqrt', 0.5)
        t0 = p.get('t0', 1.0)
        fine = np.linspace(0.0, t_arr.max(), 4000)
        ds = fine[1] - fine[0]
        integrand = np.exp(c * (np.sqrt(fine + t0) - np.sqrt(t0)))
        I = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * ds)])
        I_of_t = np.interp(t_arr, fine, I)
        y = np.exp(-c * (np.sqrt(t_arr + t0) - np.sqrt(t0))) * (p['y0'] + q * I_of_t)
    else:
        if p['delta'] == 0:
            y = p['y0'] + q * t_arr          # δ=0 退化分支（第三轮补：y_at 与 compute 一致）
        else:
            y = p['y0'] * np.exp(-p['delta'] * t_arr) + (q / p['delta']) * (1 - np.exp(-p['delta'] * t_arr))
    return float(y[0]) if scalar else y


def E_at(p, t):
    """t 时刻累计的有效准确相关信息量 E(t)（容量封顶）。"""
    y = y_at(p, t)
    return p['z'] * p['r'] * np.minimum(y + p['a'] * t, p['W'] * t)


def x_at(p, t):
    """总体信息量 x(t)：linear 模式 x=x0+b·t；expo 模式 x=x0·e^(g·t)（Price 定律）。"""
    if p.get('x_mode', 'linear') == 'expo':
        return p['x0'] * np.exp(p.get('x_growth', 0.05) * np.asarray(t, dtype=float))
    return p['x0'] + p['b'] * np.asarray(t, dtype=float)


def compute(p):
    """统一模型主计算：返回全部中间量与输出。"""
    if p['W'] <= 0:
        raise ValueError("W（容量）必须 > 0")
    if p.get('t0', 1.0) <= 0:
        raise ValueError("t0（时间偏移）必须 > 0")
    # 定义域守卫（第三轮补）：T>0、a,b≥0、r>0、z∈[0,1]、e≥0、D≥0、σ≥0、E0>0、δ≥0
    if p['T'] <= 0:
        raise ValueError("T（时间窗）必须 > 0")
    if p['a'] < 0 or p['b'] < 0:
        raise ValueError("a、b 必须 ≥ 0")
    if p['r'] <= 0:
        raise ValueError("r（相关率）必须 > 0")
    if not (0 <= p['z'] <= 1):
        raise ValueError("z（准确率）必须在 [0,1]")
    if p['e'] < 0:
        raise ValueError("e（转换效率）必须 ≥ 0")
    if p['D'] < 0 or p['sigma'] < 0:
        raise ValueError("D、σ 必须 ≥ 0")
    if p['E0'] <= 0:
        raise ValueError("E0 必须 > 0")
    if p['delta'] < 0:
        raise ValueError("delta 必须 ≥ 0")
    # 第四轮补齐（v1.9 结论对抗审查 F9）：其余定义域
    if p['y0'] < 0 or p['x0'] <= 0:
        raise ValueError("y0 必须 ≥ 0，x0 必须 > 0")
    if not (0 <= p['e'] <= 1):
        raise ValueError("e（转换效率）必须在 [0,1]")
    if not (0 < p['r'] <= 1):
        raise ValueError("r（相关率）必须在 (0,1]")
    if not (0 <= p['D'] <= 1) or not (0 <= p['sigma'] <= 1):
        raise ValueError("D、σ 必须在 [0,1]")
    if p['Amax'] <= 0 or p['Tref'] <= 0 or p['beta0'] <= 0:
        raise ValueError("Amax、Tref、β0 必须 > 0")
    if p.get('delta_power', 0.15) <= 0 or p.get('x_growth', 0.05) <= 0:
        raise ValueError("delta_power、x_growth 必须 > 0")
    q = p['e'] * min(p['a'] * p['r'], p['W'])
    T = p['T']
    if p.get('decay_mode', 'exp') == 'power':
        b_pw = p.get('delta_power', 0.15)
        t0 = p.get('t0', 1.0)
        yT = (t0 / (T + t0)) ** b_pw * (
            p['y0'] + (q / t0 ** b_pw)
            * ((T + t0) ** (b_pw + 1) - t0 ** (b_pw + 1)) / (b_pw + 1))
    elif p.get('decay_mode', 'exp') == 'expsqrt':
        yT = float(y_at(p, np.asarray(T, dtype=float)))
    elif p['delta'] == 0:
        yT = p['y0'] + q * T                       # δ=0 解析分支（T2 前提 δ>0 之外的退化情形）
    else:
        yT = (p['y0'] * np.exp(-p['delta'] * p['T'])
              + (q / p['delta']) * (1 - np.exp(-p['delta'] * p['T'])))
    xT = float(x_at(p, T))
    k = min(1.0, yT / max(1e-9, xT))                     # 总覆盖度
    rho = min(1.0, yT / max(1e-9, p['r'] * xT))          # 相关覆盖度（进入 A）
    Delta = p['b'] - p['a']
    backlog = max(0.0, Delta) * p['T']

    E = p['z'] * p['r'] * min(yT + p['a'] * p['T'], p['W'] * p['T'])
    E_cap = p['z'] * p['r'] * p['W'] * p['T']
    Omega = max(0.0, p['a'] * p['r'] - p['W']) / p['W']
    beta = beta_of(p, p['T'])
    Estar = p['E0'] * (1 + p['D'])
    s = sufficiency(E, Estar)
    A = p['Amax'] * s * rho * np.exp(-beta * Omega)      # 统一机制式

    F = (p['a1'] * (1 - p['z'])
         + p['a2'] * (1 - rho)
         + p['a3'] * (min(p['a'], p['b']) / p['W']) * p['sigma']
         + p['a4'] * Omega)
    F = min(1.0, F)
    eps = p['eps0'] + p['eps1'] * p['sigma']
    c_pct = max(0.0, F - eps) * 100.0
    d_pct = min(100.0, F + eps) * 100.0
    loss = p['lam'] * p['L'] * (1 - A) * (1 + F)

    return dict(q=q, yT=yT, xT=xT, k=k, rho=rho, Delta=Delta, backlog=backlog,
                E=E, E_cap=E_cap, Omega=Omega, beta=beta, Estar=Estar, s=s,
                A=A, F=F, c_pct=c_pct, d_pct=d_pct, loss=loss)


def analytic(p):
    """关键解析结果（与真实动力学一致的版本）。"""
    a_crit = p['W'] / p['r']                        # 超载临界接收速率
    q = p['e'] * min(p['a'] * p['r'], p['W'])
    if p.get('x_mode', 'linear') == 'expo':
        rho_inf = 0.0
        k_note = ("x 指数增长（Price 定律）：容量有限的 y 为线性/次线性，ρ→0 "
                  "与衰减形式无关（定理 T2''' 前置条件失效）")
        y_inf = float('inf')
    elif p.get('decay_mode', 'exp') == 'power':
        b_pw = p.get('delta_power', 0.15)
        if p['b'] == 0:
            rho_inf = 1.0
        else:
            rho_inf = min(1.0, q / ((b_pw + 1) * p['r'] * p['b']))
        k_note = ("幂律衰减(b=%.2f)：相关覆盖度 ρ 趋于 ρ∞=min(1, q/((b+1)·r·b_gen))%.3f（定理 T2'' 第三支：有界相对落后）" % (b_pw, rho_inf))
        y_inf = float('inf')
    elif p.get('decay_mode', 'exp') == 'expsqrt':
        rho_inf = 0.0
        k_note = "exp(-c√t) 衰减：ρ 慢趋零 ρ~2q/(c·r·b_gen·√t)（定理 T2'' 第二支，含因子 2）"
        y_inf = float('inf')
    elif p['delta'] == 0:
        # δ=0 退化：y=y0+q·t；b>0 时 ρ→q/(r·b)（截断到 1），b=0 时 ρ→1
        rho_inf = 1.0 if p['b'] == 0 else min(1.0, q / (p['r'] * p['b']))
        k_note = "δ=0（无遗忘）：y=y0+q·t 线性增长，ρ 趋于 min(1, q/(r·b_gen))"
        y_inf = float('inf')
    else:
        if p['b'] > 0:
            rho_inf = 0.0
        else:
            rho_inf = min(1.0, (q / p['delta']) / (p['r'] * p['x0']))
        k_note = "指数衰减（δ>0 常数）：y 饱和于 q/δ，b>0 时 ρ(t)→0（定理 T2）"
        y_inf = q / p['delta']                      # 知识饱和上限（dy/dt=q-δy）
    Estar = p['E0'] * (1 + p['D'])
    E_cap = p['z'] * p['r'] * p['W'] * p['T']
    ts = np.linspace(0, p['T'], 4000)
    Es = np.array([E_at(p, t) for t in ts])
    hit = Es >= Estar
    t_star = float(ts[np.argmax(hit)]) if hit.any() else None
    return dict(a_crit=a_crit, y_inf=y_inf, Estar=Estar, E_cap=E_cap, t_star=t_star,
                rho_inf=rho_inf, k_note=k_note)
