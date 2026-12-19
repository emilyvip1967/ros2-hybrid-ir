"""Build the passage corpus from the ROS 2 documentation source (jazzy branch).

Usage:
    python build_corpus.py data/ros2_documentation/source data/corpus.jsonl

Each output line is one passage:
    {"id", "page_title", "section", "url", "text", "n_words"}
"""
import json
import re
import sys
from pathlib import Path

BASE_URL = "https://docs.ros.org/en/jazzy/"
UNDERLINE = re.compile(r'^([=\-~^"*+#`:.\'_])\1{2,}\s*$')
MIN_WORDS, MAX_WORDS = 50, 400

# Pages that are not useful for troubleshooting (release notes, legal, etc.)
SKIP_DIRS = ("Releases", "The-ROS2-Project", "_")


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def clean_rst(text):
    """Turn reST markup into plain text that BM25 and embeddings can use."""
    text = re.sub(r"^\.\. (toctree|contents|image|figure|raw|redirect-from|meta)::.*?(?=^\S|\Z)",
                  "", text, flags=re.M | re.S)
    text = re.sub(r"^\.\. _[^:]+:\s*$", "", text, flags=re.M)              # label targets
    text = re.sub(r"^\.\. (code-block|code|literalinclude)::.*$", "", text, flags=re.M)
    text = re.sub(r"^\.\. (\w[\w-]*)::\s*", r"\1: ", text, flags=re.M)      # note:: -> note:
    text = re.sub(r":\w+:`([^`<]*?)\s*<[^>]+>`", r"\1", text)              # :doc:`Text <path>`
    text = re.sub(r":\w+:`([^`]+)`", r"\1", text)                          # :code:`x`
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)                 # `Text <url>`_
    text = re.sub(r"``([^`]+)``", r"\1", text)                             # ``literal``
    text = re.sub(r"^\s*:(linenos|caption|emphasize-lines|language|tab-width|alt|width|class):.*$",
                  "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(lines):
    """Yield (heading_path, body_lines) for each reST section."""
    sections, path, body, levels = [], [], [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # overline + title + underline
        if UNDERLINE.match(line) and i + 2 < len(lines) and UNDERLINE.match(lines[i + 2]) \
                and lines[i + 1].strip():
            title, marker, step = lines[i + 1].strip(), "o" + line.strip()[0], 3
        elif line.strip() and UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) \
                and not UNDERLINE.match(line):
            title, marker, step = line.strip(), nxt.strip()[0], 2
        else:
            body.append(line)
            i += 1
            continue
        sections.append((list(path), body))
        if marker not in levels:
            levels.append(marker)
        depth = levels.index(marker)
        path = path[:depth] + [title]
        body = []
        i += step
    sections.append((list(path), body))
    return sections


def chunk_words(text, max_words=MAX_WORDS):
    """Split a long section on paragraph boundaries into pieces of <= max_words."""
    paras, chunks, cur = text.split("\n\n"), [], []
    for p in paras:
        if cur and len(" ".join(cur + [p]).split()) > max_words:
            chunks.append("\n\n".join(cur))
            cur = []
        cur.append(p)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def build(source_dir, out_path):
    source_dir = Path(source_dir)
    passages = []
    for rst in sorted(source_dir.rglob("*.rst")):
        rel = rst.relative_to(source_dir)
        if rel.parts[0].startswith(SKIP_DIRS):
            continue
        page_url = BASE_URL + rel.with_suffix(".html").as_posix()
        sections = split_sections(rst.read_text(encoding="utf-8", errors="ignore").splitlines())
        page_title = next((p[0] for p, _ in sections if p), rel.stem).replace("``", "")
        pending = None  # merge sections that are too short into the next one
        for path, body in sections:
            text = clean_rst("\n".join(body))
            heading = " › ".join(path[1:]) or "Overview"
            if pending:
                text = (pending["text"] + "\n\n" + text).strip()
                heading = pending["heading"]
                pending = None
            if len(text.split()) < MIN_WORDS:
                if text:
                    pending = {"text": text, "heading": heading}
                continue
            anchor = "#" + slugify(path[-1]) if len(path) > 1 else ""
            for k, piece in enumerate(chunk_words(text)):
                passages.append({
                    "id": f"{slugify(rel.with_suffix('').as_posix())}--{slugify(heading)}--{k}",
                    "page_title": page_title,
                    "section": heading,
                    "url": page_url + anchor,
                    "text": piece,
                    "n_words": len(piece.split()),
                })
        if pending and passages and passages[-1]["page_title"] == page_title:
            passages[-1]["text"] += "\n\n" + pending["text"]
            passages[-1]["n_words"] = len(passages[-1]["text"].split())

    # drop exact duplicate texts
    seen, unique = set(), []
    for p in passages:
        key = re.sub(r"\s+", " ", p["text"].lower())
        if key not in seen:
            seen.add(key)
            unique.append(p)

    with open(out_path, "w", encoding="utf-8") as f:
        for p in unique:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    lens = sorted(p["n_words"] for p in unique)
    print(f"{len(unique)} passages ({len(passages) - len(unique)} duplicates dropped)")
    print(f"words per passage: min {lens[0]}, median {lens[len(lens)//2]}, max {lens[-1]}")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
