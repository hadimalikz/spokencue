"""Draw the README figure from the two takes in examples/, once for light and once for dark pages.

python docs/make_figure.py
"""

from html import escape
from pathlib import Path

from spokencue import Plan, Transcript

HERE = Path(__file__).parent
TAKES = HERE.parent / "examples" / "two_takes"
COLOURS = {
    # ink, quiet ink, word block, axis, accent
    "light": ("#191919", "#666666", "#ececec", "#c2c2c2", "#257de0"),
    "dark": ("#efefef", "#9c9c9c", "#30353c", "#474747", "#338ced"),
}
WIDTH, HEIGHT, LEFT, SCALE = 900, 350, 78, 152
ROWS = (76, 224)  # top edge of the words of each take
BLOCK = 24


def figure(mode):
    ink, quiet, block, axis, accent = COLOURS[mode]
    plan = Plan.load(TAKES / "plan.toml")
    takes = [Transcript.load(TAKES / f"take{n}.json") for n in (1, 2)]
    cues = [plan.resolve(t) for t in takes]

    def x(t):
        return round(LEFT + t * SCALE, 1)

    out = []

    def text(tx, ty, s, size=13, fill=ink, anchor="start", weight=400):
        out.append(
            f'<text x="{tx}" y="{ty}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>'
        )

    for first, second in zip(*cues):
        a, b = x(first.time), x(second.time)
        top, bottom = ROWS[0] + BLOCK + 4, ROWS[1] - 34
        middle = (top + bottom) / 2
        out.append(
            f'<path d="M{a} {top}C{a} {middle} {b} {middle} {b} {bottom}" fill="none" '
            f'stroke="{accent}" stroke-width="2" stroke-linecap="round" opacity=".45"/>'
        )
    for row, (take, found) in enumerate(zip(takes, cues)):
        y = ROWS[row]
        text(LEFT - 14, y + 17, f"Take {row + 1}", weight=600, anchor="end")
        for w in take:
            a, b = x(w.start), x(w.end)
            out.append(
                f'<rect x="{a + 1}" y="{y}" width="{round(b - a - 2, 1)}" height="{BLOCK}" '
                f'rx="4" fill="{block}"/>'
            )
            text((a + b) / 2, y + 16.5, w.text.strip("."), 12, anchor="middle")
        for i, cue in enumerate(found):
            a = x(cue.time)
            out.append(
                f'<path d="M{a} {y - 12}V{y + BLOCK + 4}" stroke="{accent}" stroke-width="2" '
                f'stroke-linecap="round"/><circle cx="{a}" cy="{y - 14}" r="5" fill="{accent}"/>'
            )
            text(a + 10, y - 10, cue.name)
            if row:
                moved = f"{cue.time - cues[0][i].time:+.2f} s"
                text(a, y + BLOCK + 20, moved, 12, quiet, "middle")
    bottom = HEIGHT - 44
    out.append(f'<path d="M{x(0)} {bottom}H{x(5.3)}" stroke="{axis}"/>')
    for s in range(6):
        out.append(f'<path d="M{x(s)} {bottom}v5" stroke="{axis}"/>')
        text(x(s), bottom + 20, f"{s} s", 12, quiet, "middle")
    title = "The same three cues land on their words in two recordings of a sentence"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-label="{title}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">\n'
        f"<title>{title}</title>\n" + "\n".join(out) + "\n</svg>\n"
    )


if __name__ == "__main__":
    for mode in COLOURS:
        path = HERE / f"takes-{mode}.svg"
        path.write_text(figure(mode), encoding="utf-8", newline="\n")
        print("wrote", path)
