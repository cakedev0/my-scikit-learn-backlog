"""Draw the "4 release highlights" image for the scikit-learn 1.10 announcement.

The image is written as an SVG and rendered to PNG by headless Chrome.

Usage: python make_highlights.py [output.png] [--scale 2]

Needs google-chrome (or chromium), the Noto Sans / Noto Sans Mono fonts, and a
scikit-learn checkout next to this repo (for the logo).
"""

import argparse
import base64
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

# The scikit-learn checkout is expected next to this repo
SKLEARN = Path(__file__).resolve().parents[3] / "scikit-learn"
LOGO = SKLEARN / "doc/logos/scikit-learn-logo-without-subtitle.svg"
LOGO_RATIO = 1251 / 675

WIDTH, HEIGHT = 1254, 1567  # 4:5 portrait, frame of the coordinates below

INK = "#050b1f"
NAVY = "#1d2f5c"
ORANGE = "#ff7a00"
DARK_ORANGE = "#e65100"
RUST = "#b32400"
BLUE = "#0095ff"
DARK_BLUE = "#0a5cad"
GREY = "#b9bcc4"

SANS = "'Noto Sans', sans-serif"
MONO = "'Noto Sans Mono', monospace"


# Primitives: each function returns an SVG fragment


def text(
    x,
    y,
    content,
    size,
    color=INK,
    anchor="middle",
    bold=True,
    font=SANS,
    outline=0,
    **kw,
):
    """Text with its baseline at y. `content` is a str or a list of (str, color).

    `outline` is the width of a stroke of the same color, to make the text bolder.
    """
    if isinstance(content, str):
        content = [(content, color)]
    spans = "".join(
        f'<tspan fill="{c}" stroke="{c}" stroke-width="{outline}">{escape(s)}</tspan>'
        for s, c in content
    )
    attrs = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return (
        f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" text-anchor="{anchor}" '
        f'xml:space="preserve"{attrs}>{spans}</text>'
    )


def heading(x, y, content, size, color=INK):
    """Extra bold text: Noto Sans stops at bold, so the glyphs get an outline."""
    return text(
        x, y, content, size, color, anchor="start",
        outline=size / 45, stroke_linejoin="round", letter_spacing=-size / 60,
    )  # fmt: skip


def box(x, y, w, h, fill, r=14, stroke="none", stroke_width=3, **kw):
    attrs = "".join(f' {k}="{v}"' for k, v in kw.items())
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}"{attrs}/>'
    )


def pill(x, y, w, h, content, size, fill="url(#blue)", r=None, **kw):
    """Rounded box with centered text."""
    r = h / 2 if r is None else r
    return box(x, y, w, h, fill, r) + text(
        x + w / 2, y + h / 2 + 0.35 * size, content, size, **kw
    )


def code(x, y, w, content, size=23):
    return pill(x, y, w, 48, content, size, r=13, font=MONO, bold=False, outline=0.4)


def path(d, color=INK, width=3):
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def arrow_head(x, y, direction, color=DARK_BLUE):
    """Triangle with its tip at (x, y)."""
    points = {
        "down": [(x, y), (x - 10, y - 16), (x + 10, y - 16)],
        "up": [(x, y), (x - 10, y + 16), (x + 10, y + 16)],
        "right": [(x, y), (x - 15, y - 10), (x - 15, y + 10)],
    }[direction]
    points = " ".join(f"{px},{py}" for px, py in points)
    return f'<polygon points="{points}" fill="{color}"/>'


def card(y, h, title, title_y, bar_h):
    out = box(20, y, 1214, h, "url(#card)", 24, filter="url(#shadow)")
    out += box(49, y + 32, 18, bar_h, ORANGE, 9)
    for i, line in enumerate(title):
        out += heading(92, title_y + 59 * i, line, 51)
    return out


# Sections


def header():
    logo = base64.b64encode(LOGO.read_bytes()).decode()
    w = 284
    h = w / LOGO_RATIO
    return (
        f'<image x="34" y="{118 - h / 2}" width="{w}" height="{h}" '
        f'href="data:image/svg+xml;base64,{logo}"/>'
        + path("M344 63 V175", GREY, 4)
        + heading(386, 126, [("scikit-learn ", INK), ("1.10", DARK_ORANGE)], 84)
        + text(
            390, 180, "4 release highlights", 43, NAVY, "start", bold=False, outline=0.7
        )
    )


def categorical_support():
    out = card(227, 345, ["Categorical", "support", "in trees"], 316, 176)
    content = [("categorical_features=", INK), ('"from_dtype"', DARK_ORANGE)]
    out += code(47, 475, 448, content, size=21)

    out += '<g transform="translate(45 0)">'
    # Edges, drawn first so that the nodes cover their ends
    for x0, x1 in [(786, 646), (846, 963)]:
        out += path(f"M{x0} 306 C{x0} 362 {x1} 328 {x1} 374")
    for x0, x1 in [(615, 576), (676, 715), (932, 893), (993, 1032)]:
        out += path(f"M{x0} 434 C{x0} 474 {x1} 462 {x1} 504")

    for x, y in [(618, 313), (516, 449), (833, 449)]:
        out += pill(x, y, 62, 31, "Yes", 21, color="#0a7be0")
    for x, y in [(938, 313), (725, 449), (1042, 449)]:
        out += pill(x, y, 56, 31, "No", 21, fill="url(#orange)", color=RUST)

    node = dict(fill="url(#blue)", stroke=DARK_BLUE)
    out += box(612, 243, 407, 63, **node)
    out += text(773, 284, "color ∈ {", 28, anchor="end")
    out += pill(783, 254, 76, 41, "red", 27, "#e8322a", r=9, color="white")
    out += text(870, 284, ",", 28)
    out += pill(882, 254, 80, 41, "blue", 27, BLUE, r=9, color="white")
    out += text(968, 284, "}?", 28, anchor="start")
    out += box(517, 373, 257, 61, **node)
    out += text(645.5, 413, "size ∈ {S, M}?", 27)
    out += box(829, 373, 267, 61, **node)
    out += text(962.5, 413, "shape ∈ {circle}?", 27)

    for x, label in [(576, "A"), (715, "B"), (893, "B"), (1032, "A")]:
        color = {"A": "#9b59b6", "B": "#43a352"}[label]
        out += pill(x - 58, 503, 116, 46, f"class {label}", 25, color, color="white")
    return out + "</g>"


def glm_news():
    out = card(590, 320, ["L1 penalty", "for GLMs"], 669, 112)
    out += code(49, 764, 200, "l1_ratio=0.5")
    out += code(261, 764, 174, "alpha=1e-3")
    out += code(49, 823, 308, [("solver=", INK), ('"newton-cd"', DARK_ORANGE)])

    # Bar chart
    out += text(686, 629, "Coefficients (sparse, L1 / Elastic-Net)", 22.5)
    zero, unit = 625, 226  # x position of 0 and length of 1
    for i, coef in enumerate([0.89, 0, -0.255, 0, 0.41]):
        y = 671 + 37.2 * i
        out += text(477, y + 5, "x", 26, font_style="italic")
        out += text(491, y + 11, str(i), 19)
        if coef:
            x = zero + min(coef, 0) * unit
            color = BLUE if coef > 0 else ORANGE
            out += box(x, y - 13, abs(coef) * unit, 26, color, r=0)
    left, right = zero - 0.48 * unit, zero + unit
    out += path(f"M{zero} 649 V847 M{left} 854 V847 H{right} V854", INK, 3)
    for x, label in [
        (left, "−0.5"), (zero, "0.0"), (zero + unit / 2, "0.5"), (right, "1.0"),
    ]:  # fmt: skip
        out += path(f"M{x} 847 V854") + text(x, 881, label, 24)

    out += path("M911 646 V864", GREY, 3)

    # Families
    for y, label in [(638, "Poisson"), (714, "Gamma"), (794, "Tweedie")]:
        out += box(937, y, 272, 59, "url(#blue)", 20)
        out += text(1114, y + 40, label, 31)
    for x, h in [(967, 11), (980, 24), (992, 37), (1005, 18)]:
        out += box(x, 686 - h, 9.5, h, DARK_ORANGE, 0)
    out += path("M960 759 C976 757 978 731 990 731 C1004 731 1004 754 1028 754",
                DARK_ORANGE, 4)  # fmt: skip
    # Compound Poisson-Gamma: point mass at zero and a continuous positive part
    out += box(962, 806, 8, 36, DARK_ORANGE, 0)
    out += path("M976 840 C988 840 988 818 999 818 C1012 818 1012 838 1031 840",
                DARK_ORANGE, 4)  # fmt: skip
    return out


def metadata_routing():
    out = card(930, 296, ["Metadata", "routing"], 1015, 112)

    out += box(70, 1115, 299, 60, "url(#orange)", 30)
    for x, y, r in [(113, 1147, 17), (129, 1131, 8), (130, 1156, 6)]:
        q = r / 5
        out += (
            f'<path fill="{DARK_ORANGE}" d="M{x} {y - r} Q{x + q} {y - q} {x + r} {y} '
            f"Q{x + q} {y + q} {x} {y + r} Q{x - q} {y + q} {x - r} {y} "
            f'Q{x - q} {y - q} {x} {y - r}Z"/>'
        )
    out += text(247, 1154, "auto-requests", 28)

    # GridSearchCV wraps the pipeline steps and the scorer
    out += box(393, 1014, 823, 126, "url(#step-orange)", 18, stroke="#f7931e")
    out += text(410, 1043, "GridSearchCV", 24, anchor="start")
    scaler, hgb, scorer = 507, 785, 1092  # centers of the consumers
    top, bottom = 1054, 1126
    for x, w, lines in [
        (scaler, 195, ["StandardScaler"]),
        (hgb, 280, ["HistGradientBoosting", "Classifier"]),
        (scorer, 215, ["scorer"]),
    ]:
        out += box(x - w / 2, top, w, bottom - top, "url(#blue)", stroke=DARK_BLUE)
        for i, line in enumerate(lines):
            y = (top + bottom) / 2 + 8 + 28 * (i - (len(lines) - 1) / 2)
            out += text(x, y, line, 23)
    out += path("M605 1090 H630", DARK_BLUE) + arrow_head(644, 1090, "right")

    # Validation data: only for HistGradientBoosting
    blue = "#1583e0"
    for x, w, label in [(585, 116, "X_val"), (715, 116, "y_val"),
                        (917, 260, "sample_weight_val")]:  # fmt: skip
        side = 12 if x < hgb else -12
        out += path(f"M{x} 984 V988 Q{x} 1000 {x + side} 1000 H{hgb}", blue)
        out += pill(x - w / 2, 944, w, 42, label, 25)
    out += path(f"M{hgb} 1000 V1038", blue) + arrow_head(hgb, top - 2, "down", blue)

    # sample_weight: for the three of them
    out += path(
        f"M{scaler} 1142 V1146 Q{scaler} 1158 {scaler + 12} 1158 H{scorer - 12} "
        f"Q{scorer} 1158 {scorer} 1146 V1142 M{hgb} 1174 V1142",
        DARK_ORANGE,
    )
    for x in [scaler, hgb, scorer]:
        out += arrow_head(x, bottom + 2, "up", DARK_ORANGE)
    out += pill(hgb - 120, 1172, 240, 42, "sample_weight", 25, "url(#orange)",
                color=RUST)  # fmt: skip
    return out


# Speed-ups from the benchmarks of the PRs: #34935, #35418 (3.5x to 15x measured,
# rounded down), #34392. KMeans: full fit, 1.9.1 vs 1.10.0, dense float32, one seed.
# 1.5x: lowest of 13 cases on a 16-core laptop (median 2.2x).
# 8x: 1000 clusters, 128 to 256 features, 86 threads on one Xeon 6787P socket.
SPEED_UPS = [
    ("HistGradientBoosting", "many cores, small to medium data", 2, 15),
    ("Ridge on GPU", "default solver, float32, vs CPU", 3, 12),
    ("KMeans", "best with many clusters", 1.5, 8),
    ("TargetEncoder", "integer categories", 2, 3),
]


def speed_ups():
    out = card(1246, 296, ["Speed-ups"], 1337, 74)
    out += pill(49, 1395, 348, 50, "vs 1.9, on CPU and GPU", 25, r=15)
    note = "varies with data and hardware"
    out += text(223, 1477, note, 20, NAVY, bold=False)

    one, unit = 765, 24.5  # x position of 1x and length of 1
    for i, (name, note, low, high) in enumerate(SPEED_UPS):
        y = 1292 + 52 * i
        out += text(745, y - 1, name, 23, anchor="end")
        out += text(745, y + 19, note, 16, NAVY, "end", bold=False)
        x = one + (low - 1) * unit
        out += box(x, y - 11, (high - low) * unit, 24, BLUE, r=4)
        out += text(one + (high - 1) * unit + 10, y + 9, f"{low}–{high}×", 23,
                    anchor="start")  # fmt: skip
    axis = 1492
    out += path(f"M{one} 1270 V{axis} H{one + 14 * unit}")
    for value in [1, 5, 10, 15]:
        x = one + (value - 1) * unit
        out += path(f"M{x} {axis} V{axis + 7}") + text(x, axis + 31, f"{value}×", 21)
    return out


def gradient(name, top, bottom):
    return (
        f'<linearGradient id="{name}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{top}"/>'
        f'<stop offset="1" stop-color="{bottom}"/></linearGradient>'
    )


def make_svg():
    defs = (
        gradient("background", "#fdf9f6", "#fdeee0")
        + gradient("card", "#ffffff", "#fdfaf9")
        + gradient("blue", "#e6f4fe", "#c9e6fd")
        + gradient("orange", "#feebd5", "#fddcb8")
        + gradient("step-orange", "#feecd0", "#fedca8")
        + '<filter id="shadow" x="-5%" y="-10%" width="110%" height="125%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="6" flood-color="#c08a5a" '
        'flood-opacity="0.22"/></filter>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}"><defs>{defs}</defs>'
        + box(0, 0, WIDTH, HEIGHT, "url(#background)", 0)
        + header()
        + categorical_support()
        + glm_news()
        + metadata_routing()
        + speed_ups()
        + "</svg>"
    )


def render(svg, output, scale):
    candidates = ["google-chrome", "chromium", "chromium-browser"]
    chrome = next(filter(None, map(shutil.which, candidates)), None)
    if chrome is None:
        raise SystemExit("google-chrome or chromium is required to render the image")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            f'<!DOCTYPE html><meta charset="utf-8"><body style="margin:0">{svg}',
            encoding="utf-8",
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--hide-scrollbars",
                f"--user-data-dir={tmp}/profile",
                f"--window-size={WIDTH},{HEIGHT}",
                f"--force-device-scale-factor={scale}",
                f"--screenshot={output.resolve()}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "output", nargs="?", type=Path, default=Path("highlights_1_10.png")
    )
    parser.add_argument("--scale", type=float, default=2, help="pixels per unit")
    args = parser.parse_args()
    render(make_svg(), args.output, args.scale)
    print(f"Wrote {args.output}")
