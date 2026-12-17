# -*- coding: utf-8 -*-
"""E5 v2（修正版）：用 Liu et al. (2023) 原文 Table 6 锚点重现 U 曲线。
修正（workbuddy 核查，已独立验证）：原文 GPT-3.5-Turbo 20 文档：
  首位 75.8%、第10位（中间）53.8%、末位 63.2%（闭卷基线 56.1%）——U 形但不对称。
机制：位置 p → 相关率 r(p)（注意力密度），A = A_edge · r(p)/r_edge。
布局：第四轮重排（标题/图例/轴名分离，避免文字重叠）。
"""
import os
import sys
import numpy as np
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
from visualize import new_canvas, text_c, text_l
from visualize import C_INK, C_GRAY, C_ACCENT, C_ORANGE, C_RED, C_GREEN

HERE = os.path.dirname(os.path.abspath(__file__))

# 模块级常量（供自查电池耦合断言使用；修改锚点/外推参数会触发断言失败）
A_START = 0.758   # Liu et al. 2023 Table 6: 首位
A_MID = 0.538     # 第 10 位
A_END = 0.632     # 末位
A_CLOSED = 0.561  # 闭卷基线
NC = 8.44         # r_min(N) 定标常数（K tokens）
HILL = 1.2        # Hill 指数（假定值，无实证依据）


def r_profile(u, r_min, w_end):
    """不对称 U：w(0)=1、w(0.5)=0、w(1)=w_end。"""
    u = np.asarray(u, dtype=float)
    w = np.where(u <= 0.5, (1 - 2 * u) ** 2, w_end * ((2 * u - 1) / 0.5) ** 2)
    return r_min + (1 - r_min) * w


def panel(d, title, rect, xs, series, xlabel, ylabel, marks=None):
    x0, y0, x1, y1 = rect
    d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120), width=2)
    text_l(d, x0 + 2, y0 - 32, title, 16, bold=True)
    text_l(d, x0 + 8, y0 + 6, "纵轴：" + ylabel, 11.5, fill=C_GRAY)
    all_y = np.concatenate([s[0] for s in series])
    ymin = min(0.0, float(all_y.min()))
    ymax = float(all_y.max()) * 1.18
    xmin, xmax = float(xs.min()), float(xs.max())

    def X(x): return x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)
    def Y(y): return y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)

    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        yy = Y(yv)
        d.line([(x0, yy), (x1, yy)], fill=(228, 228, 228))
        text_l(d, x0 + 3, yy - 9, "%.1f" % yv, 10, fill=C_GRAY)
    for i in range(5):
        xv = xmin + (xmax - xmin) * i / 4
        text_c(d, X(xv), y1 + 4, "%.1f" % xv, 10, fill=C_GRAY)
    text_c(d, (x0 + x1) / 2, y1 + 24, xlabel, 13, fill=C_INK)
    for ys, color, label in series:
        d.line([(X(x), Y(y)) for x, y in zip(xs, ys)], fill=color, width=2)
    if marks:
        for mx, my, col, lab in marks:
            d.ellipse([X(mx) - 4, Y(my) - 4, X(mx) + 4, Y(my) + 4], fill=col)
            if mx > 0.72 * xmax:                       # 右缘标签向左放，避免出界/重叠
                lx = X(mx) - 10 - 11 * len(lab)
            else:
                lx = X(mx) + 8
            text_l(d, lx, Y(my) - 14, lab, 11, fill=col, bold=True)
    # 图例放图下方（不再压标题/轴名）
    lx = x0
    for ys, color, label in series:
        d.line([(lx, y1 + 60), (lx + 22, y1 + 60)], fill=color, width=3)
        text_l(d, lx + 28, y1 + 52, label, 12, fill=C_INK)
        lx += 44 + 13 * len(label)


def main():
    OUT = os.path.join(HERE, "charts")
    os.makedirs(OUT, exist_ok=True)
    r_min = A_MID / A_START
    w_end = (A_END - A_MID) / (A_START - A_MID)
    print("r_min=%.4f  w_end=%.4f" % (r_min, w_end))

    u = np.linspace(0, 1, 300)
    r_p = r_profile(u, r_min, w_end)
    A_p = A_START * r_p
    img, d = new_canvas(1120, 920)
    text_c(d, 560, 22, "E5 v2：Liu et al. (2023) 原文锚点重现 U 曲线（不对称）", 23, bold=True)
    text_c(d, 560, 56, "锚点：首位 75.8% / 第10位 53.8% / 末位 63.2%；闭卷基线 56.1%（中间低于闭卷）", 14, fill=C_GRAY)
    text_c(d, 560, 80, "机制：位置 p → 相关率 r(p)（注意力密度）→ A = A_edge·r(p)/r_edge；三点锚定 + 单锚点外推，非统计拟合", 12.5, fill=C_GRAY)
    panel(d, "准确率 A(p)（GPT-3.5-Turbo，20 文档）", (88, 166, 1052, 438), u,
          [(A_p, C_ACCENT, "v3 结构预测 A(p)")], "相对位置 p/N →", "决策准确性 A",
          marks=[(0.0, A_START, C_GREEN, "首位 75.8%"),
                 (0.5, A_MID, C_RED, "第10位 53.8%"),
                 (1.0, A_END, C_ORANGE, "末位 63.2%")])
    N = np.linspace(1, 40, 300)
    r_min_N = 1 / (1 + (N / NC) ** HILL)
    A_mid_N = A_START * r_min_N
    panel(d, "预测：中间位置准确率随上下文长度衰减（单锚点外推，Hill 指数 1.2 为假定）", (88, 574, 1052, 816), N,
          [(A_mid_N, C_ORANGE, "A_mid(N)=0.758/(1+(N/8.44K)^1.2)")],
          "上下文长度 N（K tokens）→", "中间位置准确率 A_mid",
          marks=[(4.0, A_MID, C_GREEN, "4K≈53.8%"),
                 (32.0, A_mid_N[np.argmin(abs(N - 32))], C_RED, "32K≈%.0f%%" % (A_mid_N[np.argmin(abs(N - 32))] * 100))])
    img.save(os.path.join(OUT, "e5_llm_ucurve.png"))
    print("预测 A_mid(32K)=%.3f（与 Chroma 报道方向一致；具体数字未核实）" % A_mid_N[np.argmin(abs(N - 32))])


if __name__ == "__main__":
    main()
