"""Make the printable ChArUco board for board calibration, and the board.json that describes it.

Prints at true size when printed at 100 % ("actual size", no "fit to page"). Measure a printed
square with a ruler afterwards and put the real size in board.json if it differs: the
calibration's distances are only as right as that number.

Usage:
    python tools/make_board.py                          # 5 x 4 squares of 95 mm on A2
    python tools/make_board.py --squares 7x5 --square-mm 40 --paper A4
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from BoardCalibration import BOARD_FILE, DEFAULT_BOARD  # noqa: E402

PAPER_MM = {"A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594)}   # landscape


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--squares", default="x".join(map(str, DEFAULT_BOARD["squares"])))
    parser.add_argument("--square-mm", type=float, default=DEFAULT_BOARD["square_mm"])
    parser.add_argument("--marker-ratio", type=float, default=DEFAULT_BOARD["marker_mm"] / DEFAULT_BOARD["square_mm"])
    parser.add_argument("--dictionary", default=DEFAULT_BOARD["dictionary"])
    parser.add_argument("--paper", default="A2", choices=sorted(PAPER_MM))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--out", default=os.path.join(CODE, "board.png"))
    args = parser.parse_args()

    cols, rows = (int(n) for n in args.squares.lower().split("x"))
    spec = {"squares": [cols, rows], "square_mm": args.square_mm,
            "marker_mm": round(args.square_mm * args.marker_ratio, 1), "dictionary": args.dictionary}
    paper_w, paper_h = PAPER_MM[args.paper]
    board_w, board_h = cols * spec["square_mm"], rows * spec["square_mm"]
    if board_w > paper_w - 20 or board_h > paper_h - 30:
        sys.exit(f"a {board_w:.0f} x {board_h:.0f} mm board does not fit on {args.paper}; use a larger paper "
                 "or smaller squares")

    px_per_mm = args.dpi / 25.4
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    board = cv2.aruco.CharucoBoard((cols, rows), spec["square_mm"], spec["marker_mm"], dictionary)
    board_px = (round(board_w * px_per_mm), round(board_h * px_per_mm))
    pattern = board.generateImage(board_px, marginSize=0)
    page = Image.new("L", (round(paper_w * px_per_mm), round(paper_h * px_per_mm)), 255)
    left, top = (page.width - board_px[0]) // 2, round(12 * px_per_mm)
    page.paste(Image.fromarray(pattern), (left, top))
    draw = ImageDraw.Draw(page)
    caption = (f"SnapMoCap board: {cols} x {rows} squares of {spec['square_mm']:g} mm, markers {spec['marker_mm']:g} mm, "
               f"{spec['dictionary']}. Print at 100 % (actual size) and check a square with a ruler.")
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", round(4 * px_per_mm))
    except OSError:
        font = ImageFont.load_default()
    draw.text((left, top + board_px[1] + round(4 * px_per_mm)), caption, fill=0, font=font)
    page.save(args.out, dpi=(args.dpi, args.dpi))
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    page.convert("RGB").save(pdf, resolution=args.dpi)
    json.dump(spec, open(BOARD_FILE, "w", encoding="utf-8"), indent=2)
    print(f"wrote {args.out} and {pdf} ({args.paper}, {args.dpi} dpi) and {BOARD_FILE}:")
    print(f"  {cols} x {rows} squares of {spec['square_mm']:g} mm, markers {spec['marker_mm']:g} mm, {spec['dictionary']}")


if __name__ == "__main__":
    main()
