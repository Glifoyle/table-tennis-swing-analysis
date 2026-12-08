"""生成可按 1:1 打印的棋盘格 PDF / Write a chessboard PDF to print at actual size.

默认是 A3 横向、8 x 5 格、格边 48 mm（内角点 7 x 4）。一边奇数一边偶数，
板子转 180° 后不会和自己重合，两个视角的角点编号不会对反。
Default: A3 landscape, 8 x 5 squares of 48 mm (7 x 4 inner corners). One odd
and one even side make the board look different after a 180° turn, so the two
views cannot number the corners in opposite orders.

打印时选"实际尺寸 / 100 %"，印好后用尺子量上方的 100 mm 刻度条和格子，
标定时 --square-size 填量到的值。
Print at "actual size / 100 %", then measure the 100 mm bar and the squares;
pass the measured value as --square-size.

用法 / Usage:
    python tools/qa/make_chessboard_pdf.py chessboard_A3.pdf
    python tools/qa/make_chessboard_pdf.py board.pdf --squares 9 6 --square-mm 40
"""

import argparse

from PIL import Image, ImageDraw, ImageFont

DPI = 600
PAGES = {"A3": (420, 297), "A2": (594, 420), "A4": (297, 210)}  # 横向 mm / landscape mm


def px(mm):
    return round(mm / 25.4 * DPI)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--page", choices=PAGES, default="A3")
    parser.add_argument("--squares", type=int, nargs=2, default=(8, 5), metavar=("COLS", "ROWS"))
    parser.add_argument("--square-mm", type=float, default=48.0)
    args = parser.parse_args()
    (cols, rows), sq = args.squares, args.square_mm
    width, height = PAGES[args.page]
    if cols * sq > width - 20 or rows * sq > height - 40:
        parser.error(f"{cols} x {rows} squares of {sq} mm do not fit on {args.page} with margins")
    if cols % 2 == rows % 2:
        print("warning: both sides odd or both even; the board looks the same after a 180° turn")
    page = Image.new("1", (px(width), px(height)), 1)
    draw = ImageDraw.Draw(page)
    left, top = (width - cols * sq) / 2, (height - rows * sq) / 2
    # 每条边各自取整，误差 < 0.05 mm / round each edge separately, error < 0.05 mm
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                draw.rectangle([px(left + c * sq), px(top + r * sq),
                                px(left + (c + 1) * sq) - 1, px(top + (r + 1) * sq) - 1], fill=0)
    bar_y = top / 2
    draw.rectangle([px(left), px(bar_y - 0.5), px(left + 100) - 1, px(bar_y + 0.5) - 1], fill=0)
    for tick in (0, 50, 100):
        draw.rectangle([px(left + tick - 0.25), px(bar_y - 3), px(left + tick + 0.25), px(bar_y + 3)], fill=0)
    label = (f"{cols} x {rows} squares, {sq:g} mm  |  inner corners {cols - 1} x {rows - 1}  |  "
             f"--pattern-size {cols - 1} {rows - 1} --square-size {sq / 1000:g}  |  "
             f"print at 100 %; the bar above the board must measure 100 mm")
    draw.text((px(left), px(height - top / 2 - 2)), label, fill=0, font=ImageFont.load_default(size=px(3.5)))
    page.save(args.output, resolution=DPI)
    print(f"Saved {args.output}: {args.page} landscape, board {cols * sq:g} x {rows * sq:g} mm")


if __name__ == "__main__":
    main()
