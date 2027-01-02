"""The main figure of RESULTS.md, from the results kept in results/ (no model, no packages beyond numpy).

    python figure.py            writes figure.svg and prints every number in it
"""
import json
from pathlib import Path

import numpy as np

import depth
import stage2 as S2
import stage3 as S3

HERE, MODEL = Path(__file__).resolve().parent, "Qwen/Qwen3-4B-Instruct-2507"
READ_EDIT, LATER = (401, 402, 403), (501, 502, 503)
BLUE, ORANGE, GRAY, INK, SOFT, LINE = "#257de0", "#f47230", "#a9a9a9", "#191919", "#666666", "#e6e6e6"


def numbers():
    """[(panel title, panel subtitle, [(group, label, colour, [value per seed])])]"""
    rate = lambda a: float(np.sum(a, 0)[0] / max(np.sum(a, 0)[1], 1))
    R = [json.loads(S2.file(MODEL, s).read_text()) for s in READ_EDIT]
    words = [max(np.mean(v) for k, v in r["read"].items() if k not in ("model", "shuffled labels")) for r in R]
    kind = lambda c, m: [rate(np.sum([v[m] for k, v in r["edit"].items() if k.startswith(c)], 0)) for r in R]
    D = {w: [json.loads(depth.file(MODEL, s, w).read_text())["edit"]["edit"] for s in LATER] for w in depth.WHERE}
    T = [json.loads(S3.file(MODEL, s).read_text())["kinds"] for s in LATER]
    fit = lambda k, cond, place: [float((lambda a: a.sum(0)[0] / a.sum(0)[1])(S3.tally(t[k]["talks"], t[k]["got"][cond], place))) for t in T]
    facts, talk = "Facts: indoors? a city? sports clothes?", "Talk: who works there? what do people do?"
    return [
        ("1  Read it", "The place, before any question, from hints never seen in fitting (chance 11%)",
         [("", "from the model's state", BLUE, [float(np.mean(r["read"]["model"])) for r in R]), ("", "best of 17 guesses without it", GRAY, words)]),
        ("2  Edit it", "Answers that follow the written-in place",
         [(g, n, c, kind(k, m)) for g, m in ((facts, "follows"), (talk, "open")) for n, c, k in (("edited", BLUE, "edit"), ("random change", GRAY, "random"), ("shuffled places", GRAY, "shuffled"))]),
        ("3  Edit it too late, and it only talks", "The same edit, in early or in late layers only",
         [(g, n, BLUE, [rate(r[m]) for r in D[w]]) for g, m in ((facts, "follows"), (talk, "open")) for n, w in (("layers 8 to 14", "early"), ("layers 16 to 28", "late"))]),
        ("4  Its words against its picture", "Later answers that follow the one that was changed",
         [("It lied on purpose", "its picture changed", BLUE, fit("lie", "picture", "C")), ("It lied on purpose", "its words changed", ORANGE, fit("lie", "words", "D")),
          ("It was talked out of it", "its picture changed", BLUE, fit("cave", "picture", "C")), ("It was talked out of it", "the words changed", ORANGE, fit("cave", "words and claim", "D"))]),
    ]


def draw(panels):
    W, pad, left, bar, row, full = 1120, 36, 190, 14, 26, 250
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")
    text = lambda x, y, t, size=13, color=INK, weight=400, anchor="start": f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{esc(t)}</text>'
    out, col, tops, y0 = [], (W - 2 * pad) / 2, [], 132

    def height(rows):
        return 62 + sum(row for _ in rows) + 26 * len({g for g, *_ in rows if g}) + 26

    for i in (0, 2):
        tops += [y0, y0]
        y0 += max(height(panels[i][2]), height(panels[i + 1][2])) + 18
    for i, (title, sub, rows) in enumerate(panels):
        x, y = pad + (i % 2) * col, tops[i]
        out += [text(x, y, title, 17, weight=600), text(x, y + 20, sub, 12.5, SOFT)]
        y, top, group, x0 = y + 42, y + 34, None, x + left
        marks = []
        for g, label, color, v in rows:
            if g and g != group:
                y += 20
                marks.append(text(x, y - 2, g, 12.5, weight=600).replace('<text ', '<text stroke="#ffffff" stroke-width="5" paint-order="stroke" '))
                y += 6
                group = g
            w = full * np.mean(v)
            marks.append(text(x0 - 10, y + bar - 2, label, 12.5, SOFT, anchor="end"))
            r = min(4, w / 2)
            marks.append(f'<path d="M{x0} {y}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{bar - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{w - r:.1f}z" fill="{color}"/>')
            marks += [f'<circle cx="{x0 + full * s:.1f}" cy="{y + bar / 2}" r="3" fill="#ffffff" stroke="{INK}" stroke-width="1.2"/>' for s in v]
            marks.append(text(x0 + full * max([np.mean(v), *v]) + 10, y + bar - 2, f"{100 * np.mean(v):.0f}%", 13, weight=600))
            y += row
        for t in (0, .5, 1):
            out.append(f'<line x1="{x0 + full * t}" x2="{x0 + full * t}" y1="{top}" y2="{y - 4}" stroke="{LINE}" stroke-width="1"/>')
            out.append(text(x0 + full * t, y + 11, f"{100 * t:.0f}%", 11, SOFT, anchor="middle"))
        out += marks
    key = [(BLUE, "the picture"), (ORANGE, "the words"), (GRAY, "controls")]
    head = [text(pad, 42, "A language model pictures a place that nobody named. Change the picture, and its answers move there.", 20, weight=600),
            text(pad, 66, "Stories only hint at a place: \u201cFrank sprinkles sesame on the bagels. \u2026 Frank writes a name in icing.\u201d The edit acts while the story is read, before any question.", 13, SOFT)]
    x = pad
    for c, n in key:
        head += [f'<rect x="{x}" y="84" width="12" height="12" rx="3" fill="{c}"/>', text(x + 18, 95, n, 12.5, SOFT)]
        x += 40 + 7.2 * len(n)
    head += [f'<circle cx="{x + 6}" cy="90" r="3" fill="#ffffff" stroke="{INK}" stroke-width="1.2"/>', text(x + 18, 95, "one seed", 12.5, SOFT)]
    foot = text(pad, y0 + 2, f"{MODEL.split('/')[-1]}, 3 fresh seeds per panel, marks committed before each run. Panels 1 and 2 are the second run (the first missed one mark of nine: RESULTS.md).", 11.5, SOFT)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {y0 + 20:.0f}" width="{W}" height="{y0 + 20:.0f}" font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="#ffffff"/>' + "".join(head + out) + foot + "</svg>\n"


if __name__ == "__main__":
    P = numbers()
    for title, sub, rows in P:
        print(title, "|", sub)
        for g, label, _, v in rows:
            print(f"    {g[:30]:32s}{label:30s}{100 * np.mean(v):5.1f}%   seeds " + ", ".join(f"{100 * x:.1f}" for x in v))
    (HERE / "figure.svg").write_text(draw(P))
    print("wrote", HERE / "figure.svg")
