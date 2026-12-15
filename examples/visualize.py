# -*- coding: utf-8 -*-
"""
信息量与决策准确性关系——可视化图表生成器
使用 numpy + Pillow 绘制（环境无 matplotlib）。
输出 4 张 PNG 到 ./charts 目录。
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "charts")
os.makedirs(OUT, exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

def f(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)

# 统一配色
C_BG = (255, 255, 255)
C_INK = (40, 40, 40)
C_GRID = (225, 225, 225)
C_ACCENT = (31, 119, 180)
C_ORANGE = (255, 127, 14)
C_RED = (214, 39, 40)
C_GREEN = (44, 160, 44)
C_GRAY = (120, 120, 120)


def new_canvas(w, h, bg=C_BG):
    img = Image.new("RGB", (w, h), bg)
    return img, ImageDraw.Draw(img)


def text_c(d, cx, y, s, size, fill=C_INK, bold=False):
    """水平居中的文字。"""
    font = f(size, bold)
    bb = d.textbbox((0, 0), s, font=font)
    w = bb[2] - bb[0]
    d.text((cx - w / 2, y), s, font=font, fill=fill)


def text_l(d, x, y, s, size, fill=C_INK, bold=False):
    d.text((x, y), s, font=f(size, bold), fill=fill)


# ---------------------------------------------------------------------------
# 图1：证据强度分布柱状图（三类结论的数量）
# ---------------------------------------------------------------------------
def chart_evidence_distribution(data, title="信息量—决策准确性研究：证据强度分布",
                                subtitle="按结论的证据等级分类统计", note=None,
                                filename="1_evidence_distribution.png"):
    # data = [(标签, 数量, 颜色), ...]
    labels = [x[0] for x in data]
    vals = [x[1] for x in data]
    colors = [x[2] for x in data]
    W, H = 1000, 620
    img, d = new_canvas(W, H)
    text_c(d, W / 2, 30, title, 30, bold=True)
    text_c(d, W / 2, 70, subtitle, 17, fill=C_GRAY)

    left, top = 120, 470
    right, bottom = 900, 150
    maxv = max(vals) * 1.2
    # 网格与刻度
    for i in range(0, int(maxv) + 1, 2):
        y = top - (top - bottom) * (i / maxv)
        d.line([(left, y), (right, y)], fill=C_GRID, width=1)
        text_l(d, left - 45, y - 9, str(i), 16, fill=C_GRAY)
    d.line([(left, top), (left, bottom)], fill=C_INK, width=2)
    d.line([(left, top), (right, top)], fill=C_INK, width=2)

    n = len(vals)
    slot = (right - left) / n
    bw = slot * 0.55
    for i, v in enumerate(vals):
        x0 = left + slot * i + (slot - bw) / 2
        y_top = top - (top - bottom) * (v / maxv)
        d.rectangle([x0, y_top, x0 + bw, top], fill=colors[i], outline=None)
        # 数值标注
        text_c(d, x0 + bw / 2, y_top - 26, str(v), 20, fill=colors[i], bold=True)
        text_c(d, x0 + bw / 2, top + 14, labels[i], 18, fill=C_INK, bold=True)

    if note is None:
        note = "注：稳健=多研究/元分析重复验证；有限=少量研究支持；假说/争议=理论推测或未获独立重复。"
    text_l(d, left, 565, note, 14, fill=C_GRAY)
    img.save(os.path.join(OUT, filename))
    return os.path.join(OUT, filename)


# ---------------------------------------------------------------------------
# 图2：信息量与决策准确性"倒U型"关系示意图
# ---------------------------------------------------------------------------
def chart_inverted_u():
    W, H = 1000, 640
    img, d = new_canvas(W, H)
    text_c(d, W / 2, 34, "信息量与决策准确性：理论上的倒U型关系", 30, bold=True)
    text_c(d, W / 2, 74, "注意：下降支是有条件的（Hahn et al. 1992 仅在时间压力下出现；元分析效应接近零）", 16, fill=C_RED)

    ox, oy = 120, 520          # 原点（左下）
    ax_w, ax_h = 760, 360      # 轴长度
    # 坐标轴
    d.line([(ox, oy), (ox + ax_w, oy)], fill=C_INK, width=2)
    d.line([(ox, oy), (ox, oy - ax_h)], fill=C_INK, width=2)
    # 轴标签
    text_c(d, ox + ax_w / 2, oy + 26, "信息量（信息处理需求 / 选项数量 / 属性数量）→", 18, bold=True)
    d.text((ox - 96, oy - ax_h - 40), "决策准确性", font=f(18, True), fill=C_INK)
    d.text((ox - 40, oy - ax_h - 10), "↑", font=f(24, True), fill=C_INK)

    # 倒U曲线（高斯型）
    xs = np.linspace(0, 1, 300)
    mu, sig = 0.5, 0.20
    ys = np.exp(-0.5 * ((xs - mu) / sig) ** 2)
    pts = [(ox + x * ax_w, oy - y * ax_h) for x, y in zip(xs, ys)]
    d.line(pts, fill=C_ACCENT, width=4)

    # 分区着色 + 标签
    def region(x0, x1, color, label):
        idx = (xs >= x0) & (xs <= x1)
        rx = xs[idx]
        ry = ys[idx]
        poly = [(ox + x * ax_w, oy - y * ax_h) for x, y in zip(rx, ry)]
        poly += [(ox + rx[-1] * ax_w, oy), (ox + rx[0] * ax_w, oy)]
        d.polygon(poly, fill=color)
        cx = ox + (x0 + x1) / 2 * ax_w
        text_c(d, cx, oy + 50, label, 17, fill=C_INK, bold=True)

    region(0.0, 0.28, (214, 234, 248, 90), "信息不足\n(随机/遗漏)")
    region(0.28, 0.72, (200, 240, 200, 90), "适度区间\n(准确性最优)")
    region(0.72, 1.0, (250, 210, 210, 90), "信息超载\n(有条件下降)")

    # 峰值标注
    px = ox + mu * ax_w
    py = oy - ys.max() * ax_h
    d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=C_RED)
    text_c(d, px, py - 30, "峰值≈最佳信息量", 16, fill=C_RED, bold=True)

    # 下降支警示
    xw = ox + 0.85 * ax_w
    yw = oy - np.exp(-0.5 * ((0.85 - mu) / sig) ** 2) * ax_h
    text_l(d, xw - 90, yw - 40, "该下降支：", 15, fill=C_RED, bold=True)
    text_l(d, xw - 90, yw - 20, "时间压力下更明显", 15, fill=C_RED)

    img.save(os.path.join(OUT, "2_inverted_u.png"))
    return os.path.join(OUT, "2_inverted_u.png")


# ---------------------------------------------------------------------------
# 图3：各领域结论一致性热力图
# ---------------------------------------------------------------------------
def chart_heatmap(mat, row_labels=None, col_labels=None):
    # mat: 2D list，取值 -1..1（-1=方向相反/不支持, 0=不一致/无, 1=一致支持）
    n_r, n_c = len(mat), len(mat[0])
    cw, ch = 210, 92
    margin_l, margin_t = 220, 175
    W = margin_l + n_c * cw + 40
    H = margin_t + n_r * ch + 110
    img, d = new_canvas(W, H)
    text_c(d, W / 2, 30, "各领域结论一致性热力图", 30, bold=True)
    text_c(d, W / 2, 70, "取值 -1～+1：-1=结论相反/不支持；0=证据不一致或缺乏；+1=一致支持", 16, fill=C_GRAY)

    def color_for(v):
        if v is None:
            return (235, 235, 235)
        RED = (214, 39, 40)
        WHITE = (250, 250, 250)
        GREEN = (44, 160, 44)
        t = (v + 1) / 2.0  # 0..1
        if t < 0.5:
            k = t * 2
            return tuple(int(RED[i] + (WHITE[i] - RED[i]) * k) for i in range(3))
        else:
            k = (t - 0.5) * 2
            return tuple(int(WHITE[i] + (GREEN[i] - WHITE[i]) * k) for i in range(3))

    # 列标题
    for j, cl in enumerate(col_labels):
        text_c(d, margin_l + j * cw + cw / 2, margin_t - 60, cl, 15, bold=True)
    # 行标签
    for i, rl in enumerate(row_labels):
        text_l(d, 14, margin_t + i * ch + ch / 2 - 10, rl, 16, bold=True)

    for i in range(n_r):
        for j in range(n_c):
            v = mat[i][j]
            x0 = margin_l + j * cw
            y0 = margin_t + i * ch
            d.rectangle([x0, y0, x0 + cw - 6, y0 + ch - 6], fill=color_for(v), outline=(180, 180, 180))
            s = "—" if v is None else ("+%d" % v if v > 0 else str(v))
            text_c(d, x0 + (cw - 6) / 2, y0 + (ch - 6) / 2 - 12, s, 24, fill=C_INK, bold=True)

    # 图例
    ly = H - 70
    for t, v in [("相反/不支持", -1), ("中立/不一致", 0), ("一致支持", 1)]:
        x0 = W / 2 - 200 + (["相反/不支持", "中立/不一致", "一致支持"].index(t)) * 160
        d.rectangle([x0, ly, x0 + 20, ly + 20], fill=color_for(v), outline=(150, 150, 150))
        text_l(d, x0 + 28, ly + 1, t, 14, fill=C_INK)

    img.save(os.path.join(OUT, "3_field_consistency_heatmap.png"))
    return os.path.join(OUT, "3_field_consistency_heatmap.png")


# ---------------------------------------------------------------------------
# 图4：理论演进时间线
# ---------------------------------------------------------------------------
def chart_timeline(events):
    # events = [(年份, 短标题, 说明, 是否"范式转折"bool)]
    events = sorted(events, key=lambda e: e[0])
    years = [e[0] for e in events]
    ymin, ymax = min(years) - 2, max(years) + 2
    W, H = 1420, 560
    img, d = new_canvas(W, H)
    text_c(d, W / 2, 30, "信息量—决策准确性研究：理论演进时间线", 30, bold=True)

    ox, oy = 90, 300
    ax_w = W - 180
    d.line([(ox, oy), (ox + ax_w, oy)], fill=C_INK, width=3)

    def xpos(y):
        return ox + (y - ymin) / (ymax - ymin) * ax_w

    for y, title, note, pivotal in events:
        x = xpos(y)
        d.ellipse([x - 6, oy - 6, x + 6, oy + 6], fill=C_RED if pivotal else C_ACCENT)
        # 交替上下
        up = (events.index((y, title, note, pivotal)) % 2 == 0)
        ty = oy - 56 if up else oy + 56
        text_c(d, x, oy - 22 if up else oy + 22, str(y), 14, fill=C_INK, bold=True)
        text_c(d, x, ty - 14 if up else ty, title, 13, fill=C_INK, bold=True)
        text_c(d, x, ty + 3 if up else ty + 18, note, 11, fill=C_GRAY)

    d.line([(ox, oy - 3), (ox, oy + 3)], fill=C_INK, width=3)
    text_c(d, ox, oy + 40, str(ymin), 13, fill=C_GRAY)
    text_c(d, ox + ax_w, oy + 40, str(ymax), 13, fill=C_GRAY)

    img.save(os.path.join(OUT, "4_theory_timeline.png"))
    return os.path.join(OUT, "4_theory_timeline.png")


if __name__ == "__main__":
    # 占位数据——最终数据在 evidence_data.py 中维护，由 run_charts.py 调用本模块。
    print("请通过 run_charts.py 运行（本文件仅提供绘图函数）。")
