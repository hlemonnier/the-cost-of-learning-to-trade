"""Write the paper: paper.md from paper.template.md and results/*.json, then paper.pdf.

A placeholder is {{file>key>key|format}}. Formats are Python's, with three additions: `bps1` prints a signed number,
`abs1` its size without the sign, and `pct1` a share, each with that many decimals. There is no arithmetic here on
purpose: a number that needs some is computed by the script that owns it.

Usage: python build.py [--text-only]. It fails if a key is missing. The PDF needs `pip install typst`, and draws
figures/*.svg, which figures.py writes.
"""

from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(r"\{\{([^{}|]+)\|([^{}]+)\}\}")
MINUS = "\N{MINUS SIGN}"
INLINE = re.compile(r"\[(?P<label>[^\]]+)\]\((?P<url>[^)]+)\)|`(?P<code>[^`]+)`|\*\*(?P<strong>.+?)\*\*|\*(?P<emph>.+?)\*")
PAGE = """
#set document(title: "TITLE", author: "Hugo Lemonnier", date: none)
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.3cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#show heading: set block(above: 1.5em, below: 0.8em)
#show heading.where(level: 1): set text(size: 17pt)
#show heading.where(level: 1): set par(justify: false)
#show heading.where(level: 2): set text(size: 12.5pt)
#show link: set text(fill: rgb("#1c5fae"))
#show raw: set text(size: 8.6pt)
#show table: set text(size: 9pt)
#show table: set par(justify: false, leading: 0.5em)
#show table.cell.where(y: 0): strong
#set table(stroke: (x, y) => (bottom: if y == 0 { 0.8pt } else { 0.3pt + luma(80%) }), inset: (x: 5pt, y: 5pt), align: left)
"""


@functools.cache
def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def look_up(path: str) -> Any:
    name, *keys = path.split(">")
    value = load(name)
    for key in keys:
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def show(value: Any, style: str) -> str:
    if style == "text":
        return str(value)
    if style.startswith("abs"):
        text = f"{abs(float(value)):,.{style[3:]}f}"
    elif style.startswith("pct"):
        text = f"{100 * float(value):.{style[3:]}f}%"
    elif style.startswith("bps"):
        text = f"{float(value):+,.{style[3:]}f}"
    else:
        text = format(float(value) if style[-1] in "f" else int(value), style)
    return text.replace("-", MINUS)


def fill(source: str) -> str:
    built = PLACEHOLDER.sub(lambda match: show(look_up(match[1]), match[2]), source)
    if "{{" in built:
        raise ValueError("an unfilled placeholder is left: " + built[built.index("{{") :][:80])
    return built


def inline(text: str) -> str:
    """The Markdown marks that the paper uses inside a line, as Typst. The rest becomes literal text."""
    out, end = [], 0
    for match in INLINE.finditer(text):
        out.append(literal(text[end : match.start()]))
        if match["label"]:
            out.append(f"#link({json.dumps(match['url'])})[{inline(match['label'])}]")
        elif match["code"]:
            out.append(f"#raw({json.dumps(match['code'])})")
        else:
            out.append(f"#{'strong' if match['strong'] else 'emph'}[{inline(match['strong'] or match['emph'])}]")
        end = match.end()
    return "".join(out) + literal(text[end:])


def literal(text: str) -> str:
    return re.sub(r"([\\#$*_`<>@\[\]~=/-])", r"\\\1", text)


def block(text: str) -> str:
    """One block of Markdown, which blank lines surround, as Typst."""
    lines = text.splitlines()
    if heading := re.match(r"(#+) (.+)", text):
        return f"#heading(level: {len(heading[1])})[{inline(heading[2])}]"
    if figure := re.fullmatch(r"!\[(.+)\]\((.+)\)", text):
        return f"#block(width: 100%, breakable: false, image({json.dumps("/" + figure[2])}, width: 100%, alt: {json.dumps(figure[1])}))"
    if lines[0].startswith("|"):
        rows = [[inline(cell.strip()) for cell in line.strip("|").split("|")] for line in lines if "---" not in line]
        cells = "".join(f"[{cell}], " for row in rows for cell in row)
        return f"#block(breakable: false, table(columns: {len(rows[0])}, {cells}))"
    for mark, name in ((r"- ", "list"), (r"\d+\. ", "enum")):
        if re.match(mark, text):
            return f"#{name}(tight: false, spacing: 0.7em, {''.join(f'[{inline(re.sub(mark, "", line, count=1))}], ' for line in lines)})"
    return inline(text)


def write_pdf(text: str) -> None:
    import typst

    title = text.splitlines()[0].lstrip("# ")
    body = "\n\n".join(block(part) for part in re.split(r"\n{2,}", text.strip()))
    typst.compile((PAGE.replace("TITLE", title) + body).encode(), output=ROOT / "paper.pdf", root=ROOT)


def main() -> None:
    template = (ROOT / "paper.template.md").read_text()
    text = fill(template)
    (ROOT / "paper.md").write_text(text)
    print(f"{len(PLACEHOLDER.findall(template))} numbers filled, {len(text.split())} words")
    if "--text-only" not in sys.argv:
        write_pdf(text)


if __name__ == "__main__":
    main()
