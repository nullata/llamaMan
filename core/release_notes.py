# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The running version's section of docs/RELEASE-NOTES.md, as HTML.

The file ships in the image (see .dockerignore), so this works offline. The
renderer covers only what the notes use: ### headings, "- " bullets,
paragraphs, **bold** and `code`.
"""

import html
import re
from pathlib import Path

NOTES_PATH = Path(__file__).resolve().parent.parent / "docs" / "RELEASE-NOTES.md"


def section(version: str, text: str) -> str:
    """The markdown under "## [version]", or "" if there is none."""
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return match.group(1).strip() if match else ""


def _inline(text: str) -> str:
    # Odd parts are code spans; bold isn't applied inside them.
    parts = html.escape(text).split("`")
    for i, part in enumerate(parts):
        parts[i] = (f"<code>{part}</code>" if i % 2
                    else re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", part))
    return "".join(parts)


def render(markdown: str) -> str:
    out = []
    in_list = False
    for line in (raw.strip() for raw in markdown.splitlines()):
        bullet = line.startswith("- ")
        if in_list and not bullet:
            out.append("</ul>")
            in_list = False
        if bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.startswith("### "):
            out.append(f"<h4>{_inline(line[4:])}</h4>")
        elif line:
            out.append(f"<p>{_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "".join(out)


def versions(version: str, text: str) -> list:
    """The versions whose notes are shown for `version`: itself, then the
    earlier patch releases on the same x.y.z down to x.y.z itself, so a
    2.4.2.2 shows what 2.4.2 brought too. Newest first, as in the file."""
    base = version.split(".")[:3]
    listed = re.findall(r"^## \[([^\]]+)\]", text, re.M)
    if version not in listed:
        return []
    out = []
    for v in listed[listed.index(version):]:
        if v.split(".")[:3] != base:
            break
        out.append(v)
    return out


def notes_html(version: str) -> str:
    try:
        text = NOTES_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""
    shown = versions(version, text)
    if len(shown) <= 1:
        return render(section(version, text))
    return "".join(
        f'<h3>v{html.escape(v)}</h3>{render(section(v, text))}' for v in shown)
