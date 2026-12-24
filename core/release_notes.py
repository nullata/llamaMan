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


def read_text() -> str:
    """The notes file, or "" if it cannot be read (missing on disk)."""
    try:
        return NOTES_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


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


def chains(text: str) -> list:
    """The file's headings grouped into release chains, newest first: each
    chain is a head version plus the following entries on the same x.y.z."""
    out = []
    for v in re.findall(r"^## \[([^\]]+)\]", text, re.M):
        if out and v.split(".")[:3] == out[-1][0].split(".")[:3]:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def neighbours(version: str, text: str) -> tuple:
    """The heads of the chains older and newer than `version`'s chain, as
    (older, newer); None at either end. Follows the file's order, so jumps
    in version numbers (a missing 2.4.5) are walked, not calculated."""
    groups = chains(text)
    for i, group in enumerate(groups):
        if version in group:
            older = groups[i + 1][0] if i + 1 < len(groups) else None
            newer = groups[i - 1][0] if i > 0 else None
            return (older, newer)
    return (None, None)


def notes_html(version: str) -> str:
    text = read_text()
    shown = versions(version, text)
    if len(shown) <= 1:
        return render(section(version, text))
    return "".join(
        f'<h3>v{html.escape(v)}</h3>{render(section(v, text))}' for v in shown)
