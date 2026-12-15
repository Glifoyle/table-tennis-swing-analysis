# -*- coding: utf-8 -*-
"""参加者に渡す結果シート（A4・1 枚）を作る / One-page result sheet for a participant.

募集チラシで約束した「あなたのスイングで図1・図2のようなグラフ」をまとめる。
本人のデータだけを載せ、ほかの人との比較や採点はしない。

先に swing_phases.py をその人の側面（iPhone）動画で走らせておく（ブロックごとに 1 本）:
    .venv/bin/python tools/analysis/swing_phases.py <S03_1.csv> <S03_2.csv> --video <1.MOV> <2.MOV> \\
        --labels 1回目 2回目 --fps 240 --hand right --preset paper \\
        --face-cover presentation_assets/stickers/naiwa_square_front.png \\
        --face-cover-34 presentation_assets/stickers/naiwa_square_34_left.png \\
        --face-cover-side presentation_assets/stickers/naiwa_square_side_left.png \\
        --outdir analysis_outputs/feedback/S03

使い方 / Usage:
    .venv/bin/python tools/analysis/make_feedback_sheet.py analysis_outputs/feedback/S03 --id S03 --date 2026-12-10

出力 / Output: <outdir>/結果シート_<id>.pdf
"""
import argparse
import csv
import os
import re

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT_DIR = os.path.expanduser("~/Library/Fonts")
pdfmetrics.registerFont(TTFont("JP", os.path.join(FONT_DIR, "BIZUDPGothic-Regular.ttf")))
pdfmetrics.registerFont(TTFont("JPB", os.path.join(FONT_DIR, "BIZUDPGothic-Bold.ttf")))

W, H = A4
M = 40
INK = HexColor("#1B2733"); ACC = HexColor("#0b5d3b"); GRAY = HexColor("#5a5a5a")
LIGHT = HexColor("#f2f6f3"); LINE = HexColor("#b9cfc2")

#: 表に載せる指標（summary.csv の metric）と、参加者向けの説明
ROWS = [("t_total_s", "スイング全体の時間", "引き始め（T1）から振り終わり（T4）まで", "秒", 2),
        ("t_forward_s", "前に振る時間", "切り返し（T2）からインパクト付近（T3）まで", "秒", 2),
        ("peak_speed", "手首のいちばん速い速さ", "1 秒に「胴体の長さ」何個分動いたか", "胴体/秒", 1),
        ("elbow_T2", "切り返しのときの肘の角度", "画面上で測った角度（180° = まっすぐ）", "°", 0)]


def wrap(text, font, size, width):
    lines, cur = [], ""
    for tok in re.findall(r"[A-Za-z0-9.%〜~+\-]+|\n|.", text):
        if tok == "\n":
            lines.append(cur); cur = ""; continue
        if pdfmetrics.stringWidth(cur + tok, font, size) <= width or tok in "、。）」":
            cur += tok
        else:
            lines.append(cur); cur = tok.lstrip()
    lines.append(cur)
    return lines


def para(c, text, x, y, width, font="JP", size=9.5, leading=None, color=INK):
    leading = leading or size * 1.65
    c.setFillColor(color); c.setFont(font, size)
    for ln in wrap(text, font, size, width):
        c.drawString(x, y, ln); y -= leading
    return y


def heading(c, text, y, size=12):
    c.setFillColor(ACC); c.rect(M - 10, y - 3, 4, size + 4, stroke=0, fill=1)
    c.setFont("JPB", size); c.setFillColor(INK); c.drawString(M, y, text)
    return y - size - 8


def figure(c, path, y, max_h, caption):
    img = ImageReader(path); iw, ih = img.getSize()
    w = W - 2 * M; h = w * ih / iw
    if h > max_h:
        h = max_h; w = h * iw / ih
    c.drawImage(img, (W - w) / 2, y - h, width=w, height=h, mask="auto")
    return para(c, caption, M, y - h - 12, W - 2 * M, size=8, leading=11.5, color=GRAY)


def read_summary(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["clip"], {})[r["metric"]] = r
    return out


def table(c, summary, y):
    clips = list(summary)
    x0, wname, wcol = M, 250, (W - 2 * M - 250) / max(len(clips), 1)
    rh = 30
    c.setFillColor(LIGHT); c.rect(x0, y - 20, W - 2 * M, 20, stroke=0, fill=1)
    c.setFillColor(INK); c.setFont("JPB", 9)
    c.drawString(x0 + 6, y - 14, "項目")
    for k, clip in enumerate(clips):
        n = next(iter(summary[clip].values()))["n"]
        c.drawCentredString(x0 + wname + wcol * (k + 0.5), y - 14, f"{clip}（{n} 球の平均 ± ばらつき）")
    y -= 20
    for key, name, desc, unit, nd in ROWS:
        c.setStrokeColor(LINE); c.setLineWidth(0.5); c.line(x0, y - rh, W - M, y - rh)
        c.setFillColor(INK); c.setFont("JPB", 9.5); c.drawString(x0 + 6, y - 13, name)
        c.setFillColor(GRAY); c.setFont("JP", 7.5); c.drawString(x0 + 6, y - 24, desc)
        for k, clip in enumerate(clips):
            r = summary[clip].get(key)
            s = "—" if r is None or r["mean"] in ("", "nan") else \
                f"{float(r['mean']):.{nd}f} ± {float(r['sd']):.{nd}f} {unit}"
            c.setFillColor(INK); c.setFont("JP", 10)
            c.drawCentredString(x0 + wname + wcol * (k + 0.5), y - 18, s)
        y -= rh
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir", help="swing_phases.py の --outdir")
    ap.add_argument("--id", required=True, help="参加者番号（例 S03）。シートには番号だけ印刷し、名前は手書きする")
    ap.add_argument("--date", required=True, help="撮影日（例 2026-12-10）")
    ap.add_argument("--stroke-clip", default=None, help="図1 に使うブロックの名前（--labels の値）。省略時は最初のもの")
    a = ap.parse_args()
    figs = os.path.join(a.outdir, "figures_paper")
    summary = read_summary(os.path.join(a.outdir, "summary.csv"))
    clip = a.stroke_clip or list(summary)[0]
    out = os.path.join(a.outdir, f"結果シート_{a.id}.pdf")

    c = canvas.Canvas(out, pagesize=A4)
    c.setAuthor("ClawsGO Science Agent"); c.setTitle(f"スイングの記録 {a.id}")
    c.setFillColor(white); c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(ACC); c.rect(0, H - 70, W, 70, stroke=0, fill=1)
    c.setFillColor(white); c.setFont("JPB", 18); c.drawString(M, H - 38, "あなたのフォアハンドの記録")
    c.setFont("JP", 9.5)
    c.drawString(M, H - 58, f"参加者番号 {a.id}　　撮影日 {a.date}　　お名前　　　　　　　　　　　　様")
    c.setFont("JP", 8.5); c.drawRightString(W - M, H - 38, "山形大学 理学部 データサイエンスコース　卒業研究")

    y = H - 92
    y = para(c, "撮影にご協力いただき、ありがとうございました。横から撮った動画に姿勢推定を使い、"
                "肩・肘・手首の動きを読み取った結果です。上手さを採点するものではありません。"
                "ほかの人との比較も載せていません。", M, y, W - 2 * M, size=9.5)
    y -= 2
    y = heading(c, "1 球の流れ", y)
    y = figure(c, os.path.join(figs, f"stroke_{clip}.png"), y, 215,
               f"図1　{clip}の中で、いちばん平均に近い 1 球。上：4 つの瞬間（オレンジの線が、自動で見つけた肩・肘・手首）。"
               "下：前に振る方向の手首の速さ。T1 引きがいちばん速い、T2 引きから前への切り返し、"
               "T3 前に振る速さがいちばん速い（インパクト付近）、T4 振り終わり。")
    y -= 4
    y = heading(c, "全部の球を重ねると", y)
    y = figure(c, os.path.join(figs, "normalized.png"), y, 150,
               "図2　1 球ごとに長さをそろえて重ねた平均（線）とばらつき（帯）。(a) 手首の速さ、(b) 肘の角度。"
               "帯が細いほど、毎回同じように振れています。")
    y -= 6
    y = heading(c, "数字で見ると", y)
    y = table(c, summary, y)
    y -= 12
    for t in ("角度と速さは、横の 1 台のカメラの画面上で測った値です。体の向きや撮る角度で変わるため、"
              "ほかの日・ほかの場所で撮った値とそのまま比べることはできません。",
              "「ばらつき」は 1 球ごとの違いの大きさ（標準偏差）です。動画のぶれや関節の見えにくさによる測定の誤差も含みます。"):
        y = para(c, "・" + t, M, y, W - 2 * M, size=8, leading=11.5, color=GRAY)
    c.setFillColor(GRAY); c.setFont("JP", 7.5)
    c.drawString(M, 24, "このシートは本人用です。動画とデータは研究の分析にだけ使います。")
    c.drawRightString(W - M, 24, "ClawsGO Science Agent")
    c.showPage(); c.save()
    print("written", out)


if __name__ == "__main__":
    main()
