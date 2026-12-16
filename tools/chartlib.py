# -*- coding: utf-8 -*-
"""Простые диаграммы на Pillow (matplotlib в окружении нет) / 用 Pillow 画柱状图。"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
CJK = os.path.join(FONTS, "msyh.ttc")
CJK_B = os.path.join(FONTS, "msyhbd.ttc")


def _font(size, bold=False):
    return ImageFont.truetype(CJK_B if bold else CJK, size)


def bar_chart(path, title, items, unit="%", log=False, note=None,
              bar_color=(59, 110, 180), width=1000, height=None):
    """items: [(подпись, значение, текст)] — горизонтальные столбики."""
    n = len(items)
    height = height or (130 + 68 * n)
    pad_t, pad_l, pad_r = 64, 300, 150
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((24, 18), title, font=_font(26, True), fill=(30, 34, 44))

    plot_w = width - pad_l - pad_r
    top = pad_t + 14
    step = (height - top - 46) / max(n, 1)
    bh = min(38, step * 0.62)

    vals = [abs(v) for _, v, _ in items] or [1]
    vmax = max(vals) or 1.0
    scale = (lambda v: math.log10(v + 1) / math.log10(vmax + 1)) if log else (lambda v: v / vmax)

    # сетка
    for k in range(6):
        x = pad_l + plot_w * k / 5
        d.line([(x, top - 6), (x, height - 34)], fill=(232, 236, 243), width=1)
    d.line([(pad_l, top - 6), (pad_l, height - 34)], fill=(120, 128, 140), width=2)

    for i, (label, value, text) in enumerate(items):
        cy = top + step * (i + 0.5)
        w = max(2, plot_w * scale(abs(value)))
        col = bar_color if i % 2 == 0 else tuple(min(255, c + 26) for c in bar_color)
        d.rounded_rectangle([pad_l, cy - bh / 2, pad_l + w, cy + bh / 2], radius=5, fill=col)
        d.text((24, cy - 13), str(label), font=_font(20), fill=(40, 44, 54))
        d.text((pad_l + w + 10, cy - 13), text or f"{value}{unit}",
               font=_font(20, True), fill=(30, 34, 44))

    if note:
        d.text((24, height - 30), note, font=_font(17), fill=(110, 116, 128))
    img.save(path)
    return path


def grouped_bar(path, title, groups, series, unit="%", width=1000, height=560, ymax=None):
    """groups: подписи по X; series: [(имя, [значения], цвет)]."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((24, 18), title, font=_font(26, True), fill=(30, 34, 44))
    pad_l, pad_r, pad_t, pad_b = 90, 40, 96, 96
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    vmax = (max(max(v) for _, v, _ in series) * 1.15) if ymax is None else ymax
    vmax = vmax or 1.0

    for k in range(6):
        y = pad_t + plot_h - plot_h * k / 5
        d.line([(pad_l, y), (pad_l + plot_w, y)], fill=(232, 236, 243), width=1)
        d.text((pad_l - 62, y - 11), f"{vmax * k / 5:.1f}", font=_font(16), fill=(120, 126, 138))
    d.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=(120, 128, 140), width=2)
    d.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=(120, 128, 140), width=2)

    ng, ns = len(groups), len(series)
    gw = plot_w / ng
    bw = gw * 0.7 / ns
    for gi, g in enumerate(groups):
        for si, (sname, vals, col) in enumerate(series):
            v = max(0.0, float(vals[gi]))          # отрицательные значения не рисуем
            h = plot_h * v / vmax
            x0 = pad_l + gw * gi + gw * 0.15 + bw * si
            d.rectangle([x0, pad_t + plot_h - h, x0 + bw * 0.92, pad_t + plot_h], fill=col)
            d.text((x0 + bw * 0.05, pad_t + plot_h - h - 24), f"{v:.2f}", font=_font(16, True),
                   fill=(40, 44, 54))
        d.text((pad_l + gw * gi + gw * 0.2, pad_t + plot_h + 14), str(g), font=_font(20),
               fill=(40, 44, 54))

    lx = pad_l + 10
    for sname, vals, col in series:
        d.rectangle([lx, height - 44, lx + 18, height - 26], fill=col)
        d.text((lx + 26, height - 46), sname, font=_font(19), fill=(40, 44, 54))
        lx += 34 + 26 + len(sname) * 13
    img.save(path)
    return path


def bench_chart(res, path="figures/bench_compare.png"):
    items = [
        ("纯 Python 逐像素循环", res["py_mean"], f"{res['py_mean']:.2f} s"),
        ("NumPy（含类型转换）", res["np_mean"], f"{res['np_mean'] * 1000:.1f} ms"),
        ("NumPy（仅算术）", res["fast_mean"], f"{res['fast_mean'] * 1000:.1f} ms"),
    ]
    title = (f"灰度转换耗时对比（{res['width']}×{res['height']} = "
             f"{res['pixels'] / 1e6:.2f} MP，对数坐标）")
    note = (f"加速比：纯 Python → NumPy 约 {res['speedup']:.0f} 倍"
            f"（{res['py_mean']:.1f} s → {res['np_mean'] * 1000:.0f} ms），"
            f"仅算术部分约 {res['speedup_fast']:.0f} 倍")
    return bar_chart(path, title, items, log=True, bar_color=(59, 110, 180), note=note)


COLORS = [(59, 110, 180), (196, 78, 120), (86, 148, 96), (222, 143, 60),
          (150, 108, 172), (90, 160, 190), (120, 120, 130)]


def line_chart(path, title, series, xlabel="", ylabel="", width=1020, height=580,
               ymin=None, ymax=None, xmin=None, xmax=None, fmt="{:.2f}", note=None):
    """Линейный график с маркерами.

    series: [{"name": str, "xs": [...], "ys": [...], "color": (r,g,b)}]
    """
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((24, 16), title, font=_font(25, True), fill=(30, 34, 44))
    pad_l, pad_r, pad_t, pad_b = 96, 40, 96, 100
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    xs_all = [x for s in series for x in s["xs"]]
    ys_all = [y for s in series for y in s["ys"]]
    x0 = xmin if xmin is not None else min(xs_all)
    x1 = xmax if xmax is not None else max(xs_all)
    y0 = ymin if ymin is not None else min(ys_all)
    y1 = ymax if ymax is not None else max(ys_all)
    if y1 == y0:
        y1 = y0 + 1
    pad = (y1 - y0) * 0.08
    y0, y1 = y0 - pad, y1 + pad

    def px(x):
        return pad_l + pw * (x - x0) / (x1 - x0 if x1 != x0 else 1)

    def py(y):
        return pad_t + ph - ph * (y - y0) / (y1 - y0)

    # сетка и подписи осей
    for k in range(6):
        yv = y0 + (y1 - y0) * k / 5
        yy = py(yv)
        d.line([(pad_l, yy), (pad_l + pw, yy)], fill=(234, 238, 244), width=1)
        d.text((pad_l - 84, yy - 11), fmt.format(yv), font=_font(16), fill=(110, 116, 128))
    for k in range(6):
        xv = x0 + (x1 - x0) * k / 5
        xx = px(xv)
        d.line([(xx, pad_t), (xx, pad_t + ph)], fill=(244, 246, 249), width=1)
        label = f"{xv:g}"
        d.text((xx - 5 * len(label), pad_t + ph + 10), label, font=_font(16), fill=(110, 116, 128))
    d.line([(pad_l, pad_t), (pad_l, pad_t + ph)], fill=(120, 128, 140), width=2)
    d.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=(120, 128, 140), width=2)
    if xlabel:
        d.text((pad_l + pw / 2 - 5 * len(xlabel), height - 58), xlabel, font=_font(18),
               fill=(60, 66, 76))
    if ylabel:
        d.text((pad_l - 84, pad_t - 34), ylabel, font=_font(18), fill=(60, 66, 76))

    for i, s in enumerate(series):
        col = s.get("color", COLORS[i % len(COLORS)])
        pts = [(px(x), py(y)) for x, y in zip(s["xs"], s["ys"])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=3, joint="curve")
        if s.get("yerr"):
            for x, y, e in zip(s["xs"], s["ys"], s["yerr"]):
                X, Y = px(x), py(y)
                E = ph * e / (y1 - y0)
                d.line([(X, Y - E), (X, Y + E)], fill=col, width=2)
                d.line([(X - 5, Y - E), (X + 5, Y - E)], fill=col, width=2)
                d.line([(X - 5, Y + E), (X + 5, Y + E)], fill=col, width=2)
        for (X, Y) in pts:
            d.ellipse([X - 4, Y - 4, X + 4, Y + 4], fill=col, outline=(255, 255, 255))

    # легенда
    lx, ly = pad_l + 6, height - 34
    for i, s in enumerate(series):
        col = s.get("color", COLORS[i % len(COLORS)])
        d.line([(lx, ly + 8), (lx + 28, ly + 8)], fill=col, width=3)
        d.ellipse([lx + 10, ly + 4, lx + 18, ly + 12], fill=col)
        d.text((lx + 34, ly - 2), s["name"], font=_font(17), fill=(40, 44, 54))
        lx += 44 + 15 * len(s["name"])
    if note:
        d.text((24, height - 8), note, font=_font(15), fill=(120, 126, 138))
    img.save(path)
    return path


def bars_error(path, title, items, ylabel="", width=1000, height=560, ymax=None):
    """Вертикальные столбики со «усами» (среднее ± стандартное отклонение)."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((24, 16), title, font=_font(24, True), fill=(30, 34, 44))
    pad_l, pad_r, pad_t, pad_b = 92, 40, 84, 130
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    top = ymax if ymax is not None else max(m + s for _, m, s in items) * 1.15

    for k in range(6):
        yv = top * k / 5
        yy = pad_t + ph - ph * yv / top
        d.line([(pad_l, yy), (pad_l + pw, yy)], fill=(234, 238, 244), width=1)
        d.text((pad_l - 74, yy - 11), f"{yv:.2f}", font=_font(16), fill=(110, 116, 128))
    d.line([(pad_l, pad_t), (pad_l, pad_t + ph)], fill=(120, 128, 140), width=2)
    d.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=(120, 128, 140), width=2)
    if ylabel:
        d.text((pad_l - 74, pad_t - 30), ylabel, font=_font(18), fill=(60, 66, 76))

    n = len(items)
    slot = pw / n
    bw = slot * 0.46
    for i, (label, mean, err) in enumerate(items):
        cx = pad_l + slot * (i + 0.5)
        h = ph * mean / top
        col = COLORS[0] if i % 2 == 0 else COLORS[5]
        d.rectangle([cx - bw / 2, pad_t + ph - h, cx + bw / 2, pad_t + ph], fill=col)
        if err:
            ex = ph * err / top
            d.line([(cx, pad_t + ph - h - ex), (cx, pad_t + ph - h + ex)], fill=(40, 44, 54), width=2)
            d.line([(cx - 9, pad_t + ph - h - ex), (cx + 9, pad_t + ph - h - ex)], fill=(40, 44, 54), width=2)
            d.line([(cx - 9, pad_t + ph - h + ex), (cx + 9, pad_t + ph - h + ex)], fill=(40, 44, 54), width=2)
        txt = f"{mean:.2f}±{err:.2f}" if err else f"{mean:.2f}"
        d.text((cx - 4 * len(txt), pad_t + ph - h - (ph * err / top if err else 0) - 24),
               txt, font=_font(15, True), fill=(40, 44, 54))
        d.text((cx - 5 * len(label), pad_t + ph + 10), label, font=_font(16), fill=(40, 44, 54))
    img.save(path)
    return path
