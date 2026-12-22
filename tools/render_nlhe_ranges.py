#!/usr/bin/env python3
"""Render GTO-Wizard-style dark-mode 13x13 HU NLHE preflop range charts to a single high-DPI PNG."""
import json
import os
import sys
from PIL import Image, ImageDraw, ImageFont

RANKS = "AKQJT98765432"

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

BG = (15, 18, 24)
CARD_BG = (22, 27, 36)
CARD_BORDER = (42, 50, 66)
CELL_EMPTY = (30, 36, 48)
TEXT_MAIN = (238, 242, 248)
TEXT_SUB = (148, 160, 180)
TEXT_DIM = (95, 108, 128)

COL_FOLD = (46, 62, 86)
COL_CALL = (46, 152, 92)
COL_RAISE = (206, 66, 68)
COL_ALLIN = (154, 42, 74)


def hand_name(r: int, c: int) -> str:
    if r == c:
        return RANKS[r] + RANKS[c]
    if r < c:
        return RANKS[r] + RANKS[c] + "s"
    return RANKS[c] + RANKS[r] + "o"


def hand_mult(r: int, c: int) -> int:
    if r == c:
        return 6
    return 4 if r < c else 12


def draw_matrix_card(
    img: Image.Image,
    x0: int,
    y0: int,
    title: str,
    subtitle: str,
    actions: list[tuple[str, tuple[int, int, int], list[float]]],
    reach: list[float] | None = None,
    cell_size: int = 58,
    gap: int = 2,
    pad: int = 26,
    header_h: int = 74,
) -> int:
    if reach is None:
        reach = [1.0] * 169
    draw = ImageDraw.Draw(img)
    grid_px = 13 * cell_size + 12 * gap
    card_w = grid_px + 2 * pad
    card_h = header_h + grid_px + pad

    draw.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=14,
        fill=CARD_BG,
        outline=CARD_BORDER,
        width=2,
    )

    f_title = ImageFont.truetype(FONT_BOLD, 22)
    f_sub = ImageFont.truetype(FONT_REG, 14)
    f_leg = ImageFont.truetype(FONT_BOLD, 14)
    f_hand = ImageFont.truetype(FONT_BOLD, 15)
    f_pct = ImageFont.truetype(FONT_REG, 11)

    reach_total = sum(hand_mult(i // 13, i % 13) * reach[i] for i in range(169))
    reach_pct = 100.0 * reach_total / 1326.0
    sub_full = f"{subtitle} · Range {reach_pct:.1f}%" if reach_pct < 99.9 else subtitle

    draw.text((x0 + pad, y0 + 16), title, fill=TEXT_MAIN, font=f_title)
    draw.text((x0 + pad, y0 + 44), sub_full, fill=TEXT_SUB, font=f_sub)

    leg_x = x0 + card_w - pad
    denom = max(1e-9, reach_total)
    for label, col, probs in reversed(actions):
        w_sum = sum(hand_mult(i // 13, i % 13) * reach[i] * probs[i] for i in range(169))
        pct = 100.0 * w_sum / denom
        txt = f"{label} {pct:.1f}%"
        bbox = draw.textbbox((0, 0), txt, font=f_leg)
        tw = bbox[2] - bbox[0]
        leg_x -= tw
        draw.text((leg_x, y0 + 22), txt, fill=TEXT_MAIN, font=f_leg)
        leg_x -= 18
        draw.rounded_rectangle([leg_x, y0 + 25, leg_x + 12, y0 + 37], radius=3, fill=col)
        leg_x -= 18

    gx0 = x0 + pad
    gy0 = y0 + header_h
    for r in range(13):
        for c in range(13):
            idx = r * 13 + c
            cx0 = gx0 + c * (cell_size + gap)
            cy0 = gy0 + r * (cell_size + gap)
            cx1 = cx0 + cell_size
            cy1 = cy0 + cell_size

            draw.rectangle([cx0, cy0, cx1, cy1], fill=CELL_EMPTY)

            rc = max(0.0, min(1.0, reach[idx]))
            if rc >= 0.01:
                fill_h = max(2, int(round(rc * cell_size)))
                fy0 = cy1 - fill_h
                cur_x = float(cx0)
                for _lbl, col, probs in actions:
                    p = probs[idx]
                    if p <= 0.001:
                        continue
                    nxt_x = cur_x + p * cell_size
                    ix0 = int(round(cur_x))
                    ix1 = int(round(min(float(cx1), nxt_x)))
                    if ix1 > ix0:
                        draw.rectangle([ix0, fy0, ix1, cy1], fill=col)
                    cur_x = nxt_x

            if r == c:
                draw.rectangle([cx0, cy0, cx1 - 1, cy1 - 1], outline=(255, 255, 255, 60), width=1)

            h = hand_name(r, c)
            primary_p = actions[0][2][idx]
            is_active = (rc >= 0.02) and (any(a[2][idx] > 0.02 for a in actions[:-1]) if len(actions) > 1 else primary_p > 0.02)
            txt_col = TEXT_MAIN if is_active else TEXT_DIM

            hb = draw.textbbox((0, 0), h, font=f_hand)
            hw = hb[2] - hb[0]
            draw.text((cx0 + (cell_size - hw) / 2, cy0 + 11), h, fill=txt_col, font=f_hand)

            p_pct = int(round(100 * primary_p))
            if rc >= 0.02 and 1 <= p_pct <= 99:
                ptxt = f"{p_pct}%"
                pb = draw.textbbox((0, 0), ptxt, font=f_pct)
                pw = pb[2] - pb[0]
                draw.text((cx0 + (cell_size - pw) / 2, cy0 + 34), ptxt, fill=(225, 232, 242), font=f_pct)

    return card_h


def render_from_dir(in_dir: str, out_png: str, subtitle_extra: str = "") -> None:
    json_path = os.path.join(in_dir, "all_ranges.json")
    data = json.load(open(json_path))
    color_map = {"AllIn": COL_ALLIN, "Raise": COL_RAISE, "Call": COL_CALL, "Fold": COL_FOLD}
    order = {"AllIn": 0, "Raise": 1, "Call": 2, "Fold": 3}
    cards = []
    for node in data["nodes"]:
        acts = sorted(node["actions"], key=lambda a: order.get(a["kind"], 9))
        act_tuples = [(a["label"], color_map.get(a["kind"], COL_RAISE), a["probs"]) for a in acts]
        cards.append((node["title"], node["subtitle"], act_tuples, node.get("reach")))

    cell_size, gap, pad, header_h = 58, 2, 26, 74
    grid_px = 13 * cell_size + 12 * gap
    card_w = grid_px + 2 * pad
    card_h = header_h + grid_px + pad
    outer_pad, card_gap, top_banner = 36, 28, 84
    total_w = card_w + 2 * outer_pad
    total_h = top_banner + len(cards) * card_h + (len(cards) - 1) * card_gap + outer_pad

    img = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(img)
    f_h1 = ImageFont.truetype(FONT_BOLD, 28)
    f_h2 = ImageFont.truetype(FONT_REG, 15)
    draw.text((outer_pad, 20), "HU NLHE 100bb — Exact 3-Street Preflop Ranges", fill=TEXT_MAIN, font=f_h1)
    draw.text((outer_pad, 54), subtitle_extra or "Exact 3-Street Flop × Turn × River", fill=TEXT_SUB, font=f_h2)

    y = top_banner
    for title, subtitle, acts, reach in cards:
        y += draw_matrix_card(img, outer_pad, y, title, subtitle, acts, reach, cell_size, gap, pad, header_h) + card_gap

    img.save(out_png, "PNG", optimize=True)
    print(f"Saved {out_png} ({total_w}x{total_h}px, {len(cards)} charts)")


if __name__ == "__main__":
    render_from_dir(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
