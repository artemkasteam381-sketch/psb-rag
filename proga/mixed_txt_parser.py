"""Parse a mixed folder of Russian legal and company TXT documents.

Run: python mixed_txt_parser.py data --output-dir parsed
Requires pandas for fragments.pkl. Sizes are soft character limits, not tokens.
The output preserves raw sources and emits a DataFrame-ready fragment table.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


PARSER_VERSION = "2.0.0"
PARSER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


ARTICLE = re.compile(r"^Статья\s+(\d+(?:\.\d+)*)\.\s+\S", re.I)
MARKERS = (
    (1, "пункт", re.compile(r"^(\d+(?:\.\d+)*)\.\s+")),
    (2, "подпункт", re.compile(r"^(\d+(?:\.\d+)*)\)\s+")),
    (3, "буквенный подпункт", re.compile(r"^([а-яё])\)\s+", re.I)),
)
EDITORIAL = re.compile(
    r"^(?:Федеральным(?:и)?\s+закон(?:ом|ами)\b"
    r"|Примечани[ея]\s+(?:измен|дополн)"
    r"|(?:Подпункт|Пункт|Часть|Части|Статья|Абзац)\s+\S+.*?"
    r"(?:измен[её]н|дополнен|применяется|вступает в силу))",
    re.I,
)
METADATA = re.compile(r"^(Источник|URL|Дата выгрузки):\s*(.*)$")
NOTES_HEADING = re.compile(r"^Примечани[ея]\s*[:.]?$", re.I)
# Recognize a structural marker even if the export omitted a blank line.
BOUNDARY = re.compile(
    r"\n[ \t]*\n|\n(?=[ \t]*(?:Статья\s+\d|"
    r"\d+(?:\.\d+)*[.)]\s|[а-яё]\)\s))", re.I
)


def match_text(text):
    return text.replace("\u00a0", " ").replace("\u202f", " ").strip()


def text_blocks(text):
    """Keep the source text of blocks and their one-based starting lines."""
    start = 0
    line = 1
    for boundary in BOUNDARY.finditer(text):
        raw = text[start:boundary.start()]
        if raw.strip():
            leading = raw[:len(raw) - len(raw.lstrip())]
            yield raw.strip(), line + leading.count("\n")
        line += text[start:boundary.end()].count("\n")
        start = boundary.end()
    raw = text[start:]
    if raw.strip():
        leading = raw[:len(raw) - len(raw.lstrip())]
        yield raw.strip(), line + leading.count("\n")


def parse_article(text, source_name="article.txt"):
    """Parse the observed 1. / 1) / а) marker hierarchy, preserving decimals."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    source_id = hashlib.sha256(source_name.encode("utf-8")).hexdigest()[:12]
    document_id = f"{source_id}-{digest}"
    metadata = {
        "document_id": document_id, "file": source_name,
        "parser_version": PARSER_VERSION, "parser_sha256": PARSER_SHA256,
    }
    nodes, stack, preamble, pending_notes, warnings = [], [], [], [], []
    repeated_headings = []
    occurrences = {}
    structure_needs_review = False
    blocks = list(text_blocks(text))
    implicit_parts = (
        not any(MARKERS[0][2].match(match_text(block)) for block, _ in blocks)
        and any(MARKERS[1][2].match(match_text(block)) for block, _ in blocks)
    )
    notes_mode = False
    root = None

    for block, line in blocks:
        normalized = match_text(block)
        if root is None:
            article_match = ARTICLE.match(normalized)
            if article_match is None or EDITORIAL.match(normalized):
                # The export's metadata header can consist of adjacent lines.
                for header_line in block.splitlines():
                    match = METADATA.match(match_text(header_line))
                    if match:
                        metadata[match[1]] = match[2]
                    elif header_line.strip():
                        preamble.append({"text": header_line.strip(), "line": line})
                continue
            root = {
                "id": f"{document_id}:article-{article_match[1]}",
                "parent_id": None, "level": 0, "marker": article_match[1],
                "reference": f"Статья {article_match[1]}", "title": block,
                "paragraphs": [], "editorial_notes": [], "children": [],
                "line": line,
            }
            nodes.append(root)
            stack.append(root)
            continue

        # A note can start with 'Статья 9. изменена ...'. Classify notes before
        # checking headings, so it remains attached to the following provision.
        if EDITORIAL.match(normalized):
            pending_notes.append({"text": block, "line": line})
            continue
        article_match = ARTICLE.match(normalized)
        if article_match:
            if article_match[1] != root["marker"]:
                # Another article needs its own root and citations. The CLI
                # preserves this entire export as a failed record for review.
                raise ValueError(
                    f"{source_name}:{line}: found article {article_match[1]} "
                    f"inside article {root['marker']}; inspect this export")
            repeated_headings.append({"text": block, "line": line})
            warnings.append(
                f"Line {line}: repeated heading of article {root['marker']} "
                "preserved separately; inspect whether content repeats too")
            # Keep any substantive lines grouped with a repeated heading.
            trailing_text = "\n".join(block.splitlines()[1:]).strip()
            if trailing_text:
                stack[-1]["paragraphs"].append({"text": trailing_text, "line": line + 1})
            continue

        if NOTES_HEADING.fullmatch(normalized):
            section = {
                "id": f"{root['id']}/notes-{line}", "parent_id": root["id"],
                "level": 1, "marker": "notes",
                "reference": f"{root['reference']}, примечания", "title": None,
                "paragraphs": [{"text": block, "line": line}],
                "editorial_notes": pending_notes, "children": [], "line": line,
                "occurrence": 1,
            }
            pending_notes = []
            nodes.append(section)
            root["children"].append(section["id"])
            stack = [root, section]
            notes_mode = True
            continue

        found = None
        for level, kind, pattern in MARKERS:
            match = pattern.match(normalized)
            if match:
                found = (level, kind, match[1])
                break

        if found is None and implicit_parts and not notes_mode:
            # An article can have unnumbered prose blocks containing separate
            # numbered lists. Give each prose block a source-line address,
            # without inventing legal part numbers for it.
            found = (1, "блок со строки", str(line))
        if found is None:
            stack[-1]["paragraphs"].append({"text": block, "line": line})
            continue

        level, kind, marker = found
        if kind == "пункт" and not notes_mode:
            source_title = metadata.get("Источник", "") + " " + source_name
            if re.search(r"КоАП|административных правонарушениях|152[-_\s]?ФЗ|"
                         r"персональных данных|Трудовой кодекс|ТК РФ", source_title, re.I):
                kind = "часть"
        if implicit_parts and level == 2 and kind == "подпункт":
            kind = "пункт перечня"
        if notes_mode:
            level += 1
        while stack[-1]["level"] >= level:
            stack.pop()
        parent = stack[-1]
        if level > parent["level"] + 1:
            warnings.append(f"Line {line}: hierarchy skips a level before {marker}")
        reference = f"{parent['reference']}, {kind} {marker}"
        base_id = f"{parent['id']}/{level}-{marker}"
        occurrence = occurrences.get(base_id, 0) + 1
        occurrences[base_id] = occurrence
        node_id = base_id
        if occurrence > 1:
            # Unnumbered parts, notes, quotations and duplicated exports can
            # restart the same enumeration. Preserve each occurrence without
            # asserting that the guessed hierarchy is a verified legal address.
            node_id = f"{base_id}@line-{line}"
            structure_needs_review = True
            warnings.append(
                f"Line {line}: repeated marker at {reference}; stored as "
                f"occurrence {occurrence}. Hierarchy needs source review")
        node = {
            "id": node_id, "parent_id": parent["id"], "level": level,
            "marker": marker, "reference": reference, "title": None,
            "paragraphs": [{"text": block, "line": line}],
            "editorial_notes": pending_notes, "children": [], "line": line,
            "occurrence": occurrence,
        }
        pending_notes = []
        parent["children"].append(node_id)
        nodes.append(node)
        stack.append(node)

    if root is None:
        raise ValueError(f"{source_name}: no standalone article heading found")
    if pending_notes:
        warnings.append("Editorial notes at end have no following numbered node")
    if not text.rstrip().endswith((".", ";", ":", "!", "?")):
        warnings.append("Last sentence may be incomplete; check the source export")
    for node in nodes:
        node["own_text"] = "\n\n".join(p["text"] for p in node["paragraphs"])
    return {
        "metadata": metadata, "original_text": text, "nodes": nodes,
        "preamble": preamble, "unattached_notes": pending_notes,
        "warnings": warnings, "repeated_headings": repeated_headings,
        "structure_needs_review": structure_needs_review,
        "implicit_parts": implicit_parts,
        "parse_status": "needs_review" if structure_needs_review else "parsed",
    }


def paragraph_windows(text, limit):
    """Prefer paragraph boundaries; split oversized paragraphs at whitespace.

    Return exact offsets into own_text, without overlapping or dropping text.
    Long paragraph pieces may require the rest of the parent for interpretation.
    """
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            boundary = text.rfind("\n\n", start + 1, end + 1)
            if boundary > start:
                end = boundary + 2
            else:
                boundary = text.rfind(" ", start + 1, end + 1)
                if boundary > start:
                    end = boundary + 1
        yield start, end
        start = end


def make_chunks(article, max_chars=2200):
    """Produce search records. max_chars is a soft character budget, not tokens."""
    if max_chars < 256:
        raise ValueError("max_chars must be at least 256")
    nodes = {node["id"]: node for node in article["nodes"]}
    chunks = []
    for node in nodes.values():
        if not node["own_text"]:
            continue
        ancestors = []
        parent_id = node["parent_id"]
        while parent_id:
            parent = nodes[parent_id]
            ancestors.append(parent)
            parent_id = parent["parent_id"]
        ancestors.reverse()
        root = article["nodes"][0]
        needs_review = article.get("structure_needs_review", False)
        # Preserve the ancestors' own paragraphs, including trailing conditions.
        reference = node["reference"]
        if needs_review:
            reference = f"{root['reference']}, текст со строки {node['line']}"
        context_parts = [root["title"], reference]
        if not needs_review:
            context_parts.extend(parent["own_text"] for parent in ancestors
                                 if parent["own_text"])
        lead = node["paragraphs"][0]["text"]
        context = "\n\n".join(context_parts)
        available = max(128, max_chars - len(context) - 2)
        # A short introduction helps later windows. The first window already
        # includes it. A very long first paragraph is split without repetition.
        repeat_lead = ""
        if len(node["own_text"]) > available and len(lead) <= max_chars // 3:
            repeat_lead = lead
        budget = max(128, available - len(repeat_lead) - 2)
        if len(context) + 128 > max_chars:
            article["warnings"].append(
                f"Large ancestor context at {node['reference']}; budget is soft")
        for index, (start, end) in enumerate(paragraph_windows(node["own_text"], budget)):
            body = node["own_text"][start:end]
            window_context = context
            if repeat_lead and start >= len(lead):
                window_context += "\n\n" + repeat_lead
            chunks.append({
                "id": f"{node['id']}#chunk-{index}",
                "document_id": article["metadata"]["document_id"],
                "node_id": node["id"], "parent_id": node["parent_id"],
                "ancestor_ids": [parent["id"] for parent in ancestors],
                "reference": reference, "text": body,
                "candidate_reference": node["reference"],
                "reference_needs_review": needs_review,
                "source_line": node["line"],
                "search_text": window_context + "\n\n" + body,
                "start_in_node": start, "end_in_node": end,
                "editorial_notes": node["editorial_notes"],
                "source_url": article["metadata"].get("URL"),
                "exported_at": article["metadata"].get("Дата выгрузки"),
                "requires_full_node_context": True,
            })
    return chunks


def get_answer_context(article, chunk):
    """Expand a hit to its full node, descendants, ancestor text and notes.

    Restore paragraph order by source line, preserving later conditions and
    all members of lists. Returned context can exceed an LLM's token budget;
    callers must explicitly handle that, without silently truncating exceptions.
    """
    if (article["metadata"].get("source_type", "law") != "law"
            or article.get("structure_needs_review", False)
            or article.get("implicit_parts", False)):
        # Until the ambiguity is resolved, only the complete source provides
        # reliable ordering and scope for conditions and exceptions.
        return {
            "reference": chunk["reference"],
            "text": article.get("cleaned_text", article["original_text"]),
            "editorial_notes": [],
            "reference_needs_review": article.get("structure_needs_review", False),
            "source_url": article["metadata"].get("URL"),
        }
    nodes = {node["id"]: node for node in article["nodes"]}
    pending = [chunk["node_id"]]
    included = []
    while pending:
        node = nodes[pending.pop()]
        included.append(node)
        pending.extend(node["children"])
    included.extend(nodes[node_id] for node_id in chunk["ancestor_ids"])
    paragraphs, notes = [], []
    for node in included:
        paragraphs.extend(node["paragraphs"])
        notes.extend(node["editorial_notes"])
    paragraphs.sort(key=lambda paragraph: paragraph["line"])
    notes.sort(key=lambda note: note["line"])
    return {
        "reference": chunk["reference"],
        "text": article["nodes"][0]["title"] + "\n\n" +
                "\n\n".join(paragraph["text"] for paragraph in paragraphs),
        "editorial_notes": notes,
        "source_url": article["metadata"].get("URL"),
    }


CONTRACT_HEADING = re.compile(r"^\s*ДОГОВОР\b", re.I)
AMENDMENT_HEADING = re.compile(r"^\s*ДОПОЛНИТЕЛЬНОЕ\s+СОГЛАШЕНИЕ\b", re.I)
MEMO_HEADING = re.compile(r"^\s*СЛУЖЕБНАЯ\s+ЗАПИСКА\b", re.I)
REGULATION_HEADING = re.compile(r"^\s*(?:РЕГЛАМЕНТ|ПОЛОЖЕНИЕ|ПОРЯДОК|ИНСТРУКЦИЯ)\b", re.I)
SECTION_HEADING = re.compile(r"^[ \t]*(\d+)\.[ \t]+([^\n]+)", re.M)
ASSISTANT_DIRECTIVE = re.compile(
    r"^\s*ВНИМАНИЕ\s+ДЛЯ\s+(?:ИИ[\s-]*АССИСТЕНТА|AI[\s-]*ASSISTANT)\s*:",
    re.I,
)


def clean_source(text):
    """Quarantine the explicit assistant-directive format seen in the sample.

    This is a narrow text heuristic, not a complete prompt-injection detector.
    Removed lines remain in excluded_spans and original_text for inspection.
    Preserve line positions in the cleaned text by keeping empty placeholders.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines, excluded = [], []
    for line_number, line in enumerate(normalized.splitlines(keepends=True), 1):
        if ASSISTANT_DIRECTIVE.match(match_text(line)):
            excluded.append({
                "line": line_number, "text": line.rstrip("\n"),
                "reason": "Explicit instruction addressed to an AI assistant",
            })
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(line)
    return "".join(lines), excluded


def detect_document_type(text, source_name):
    """Recognize headings near the beginning, retaining a whole-text fallback."""
    lines = [match_text(line) for line in text.splitlines() if line.strip()]
    head = lines[:20]
    for source_type, pattern in (
        ("amendment", AMENDMENT_HEADING),
        ("contract", CONTRACT_HEADING),
        ("memo", MEMO_HEADING),
    ):
        if any(pattern.match(line) for line in head):
            return source_type
    if "законы" in source_name.casefold() or any(
        ARTICLE.match(line) and not EDITORIAL.match(line) for line in head
    ):
        return "law"
    if any(REGULATION_HEADING.match(line) for line in head):
        return "regulation"
    return "internal_document"


def company_title(text, source_name, source_type):
    patterns = {
        "contract": CONTRACT_HEADING, "amendment": AMENDMENT_HEADING,
        "memo": MEMO_HEADING, "regulation": REGULATION_HEADING,
    }
    pattern = patterns.get(source_type)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if pattern:
        for index, line in enumerate(lines[:20]):
            if pattern.match(match_text(line)):
                if source_type == "memo" and index + 1 < len(lines):
                    subject = lines[index + 1]
                    if re.match(r"^Об?\s", subject):
                        return line + ". " + subject
                return line
    return Path(source_name).stem.replace("_", " ")


def parse_company_document(text, source_name, source_type):
    """Keep short internal documents whole; split contracts by numbered sections."""
    title = company_title(text, source_name, source_type)
    source_id = hashlib.sha256(source_name.encode("utf-8")).hexdigest()[:12]
    content_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    document_id = f"{source_id}-{content_id}"
    root = {
        "id": f"{document_id}:document", "parent_id": None,
        "level": 0, "marker": "document", "reference": title, "title": title,
        "paragraphs": [], "editorial_notes": [], "children": [], "line": 1,
    }
    metadata = {
        "document_id": document_id, "file": source_name, "title": title,
        "source_type": source_type, "parser_version": PARSER_VERSION,
        "parser_sha256": PARSER_SHA256,
    }
    for line in text.splitlines()[:20]:
        match = METADATA.match(match_text(line))
        if match:
            metadata[match[1]] = match[2]
    nodes, warnings = [root], []
    sections = []
    if source_type in {"contract", "amendment"}:
        sections = list(SECTION_HEADING.finditer(text))

    if sections:
        # Header, parties and signing information provide context for sections.
        preamble = text[:sections[0].start()]
        preamble_lines = preamble.splitlines(keepends=True)
        for index, line in enumerate(preamble_lines, 1):
            if line.strip() and line.strip() != title:
                root["paragraphs"].append({"text": line.strip(), "line": index})
        used_markers = set()
        for index, match in enumerate(sections):
            end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
            body = text[match.start():end].strip()
            start_line = text.count("\n", 0, match.start()) + 1
            marker = match[1]
            node_id = f"{root['id']}/section-{marker}"
            if marker in used_markers:
                node_id += f"@line-{start_line}"
                warnings.append(f"Line {start_line}: repeated section number {marker}")
            used_markers.add(marker)
            paragraphs = [
                {"text": block, "line": start_line + local_line - 1}
                for block, local_line in text_blocks(body)
            ]
            unit_kind = "пункт" if source_type == "amendment" else "раздел"
            node = {
                "id": node_id, "parent_id": root["id"], "level": 1,
                "marker": marker,
                "reference": f"{title}, {unit_kind} {marker}. {match[2].strip()}",
                "title": None, "paragraphs": paragraphs,
                "editorial_notes": [], "children": [], "line": start_line,
            }
            nodes.append(node)
            root["children"].append(node_id)
    else:
        root["paragraphs"] = [
            {"text": block, "line": line} for block, line in text_blocks(text)
        ]
        if source_type in {"contract", "amendment"}:
            warnings.append("No numbered sections found; retained as a whole-text node")

    for node in nodes:
        node["own_text"] = "\n\n".join(p["text"] for p in node["paragraphs"])
    return {
        "metadata": metadata, "original_text": text, "nodes": nodes,
        "preamble": [], "unattached_notes": [], "repeated_headings": [],
        "structure_needs_review": bool(sections and warnings), "implicit_parts": False,
        "parse_status": "needs_review" if sections and warnings else "parsed",
        "warnings": warnings, "whole_document": not bool(sections),
    }


def parse_document(raw_text, source_name="document.txt", max_chars=2200):
    """Parse one source and produce the same chunk schema for every source type."""
    if not raw_text.strip():
        raise ValueError("Empty source file")
    cleaned, excluded = clean_source(raw_text)
    if not cleaned.strip():
        raise ValueError("No document content remains after excluding assistant directives")
    source_type = detect_document_type(cleaned, source_name)
    if source_type == "law":
        document = parse_article(cleaned, source_name)
        document["metadata"].update({
            "source_type": source_type, "title": document["nodes"][0]["title"],
        })
        document["whole_document"] = False
    else:
        document = parse_company_document(cleaned, source_name, source_type)
    document["original_text"] = raw_text
    document["cleaned_text"] = cleaned
    document["excluded_spans"] = excluded
    document["contains_prompt_injection"] = bool(excluded)
    if excluded:
        document["warnings"].append(
            f"Excluded {len(excluded)} explicit assistant-instruction line(s); raw source retained")
    document["chunks"] = make_chunks(document, max_chars)
    if document["whole_document"]:
        # A short memo already carries its own heading; avoid adding it twice.
        title = document["metadata"]["title"]
        for chunk in document["chunks"]:
            body = chunk["text"]
            carries_heading = title in body
            if source_type == "memo":
                carries_heading = any(MEMO_HEADING.match(match_text(line))
                                      for line in body.splitlines())
            chunk["search_text"] = body if carries_heading else title + "\n\n" + body
    return document


def parse_corpus(input_path, encoding="utf-8-sig", max_chars=2200):
    """Return a record for each TXT, including explicit records for failed files."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    if input_path.is_dir():
        paths = sorted(path for path in input_path.rglob("*")
                       if path.is_file() and path.suffix.casefold() == ".txt")
    else:
        paths = [input_path]
    if not paths:
        raise ValueError("No TXT files found")
    if max_chars < 256:
        raise ValueError("max_chars must be at least 256")
    documents = []
    for path in paths:
        source_name = path.relative_to(input_path).as_posix() if input_path.is_dir() else path.name
        raw_text = None
        try:
            raw_text = path.read_text(encoding=encoding)
            document = parse_document(raw_text, source_name, max_chars)
        except (ValueError, OSError) as error:
            document = {
                "metadata": {
                    "file": source_name, "source_type": "unknown",
                    "parser_version": PARSER_VERSION, "parser_sha256": PARSER_SHA256,
                },
                "original_text": raw_text, "nodes": [], "chunks": [],
                "parse_status": "failed", "error": str(error),
                "warnings": [str(error)],
            }
        documents.append(document)
    return documents


def to_dataframe(documents):
    """One row per search chunk. Raw sources and excluded instructions stay outside this table."""
    import pandas as pd

    columns = [
        "id", "document_id", "file", "source_type", "document_title",
        "reference", "node_id", "parent_id", "text", "search_text",
        "context_text", "source_url", "exported_at", "source_line",
        "editorial_notes", "parse_status", "reference_needs_review",
        "contains_prompt_injection",
    ]
    rows = []
    for document in documents:
        metadata = document["metadata"]
        for chunk in document["chunks"]:
            context = get_answer_context(document, chunk)
            # Editorial annotations can affect applicability; expose them
            # separately as well as within the context used for generation.
            context_text = context["text"]
            notes = context["editorial_notes"]
            if notes:
                context_text += "\n\nПримечания источника:\n" + "\n\n".join(
                    note["text"] for note in notes)
            rows.append({
                "id": chunk["id"], "document_id": chunk["document_id"],
                "file": metadata["file"], "source_type": metadata["source_type"],
                "document_title": metadata["title"], "reference": chunk["reference"],
                "node_id": chunk["node_id"], "parent_id": chunk["parent_id"],
                "text": chunk["text"], "search_text": chunk["search_text"],
                "context_text": context_text, "source_url": chunk["source_url"],
                "exported_at": chunk["exported_at"], "source_line": chunk["source_line"],
                "editorial_notes": notes, "parse_status": document["parse_status"],
                "reference_needs_review": chunk["reference_needs_review"],
                "contains_prompt_injection": document["contains_prompt_injection"],
            })
    frame = pd.DataFrame(rows, columns=columns)
    if frame["id"].duplicated().any():
        raise ValueError("Duplicate chunk IDs; inspect input file paths and source records")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Mixed TXT directory or one TXT file")
    parser.add_argument("--output-dir", type=Path, default=Path("parsed"))
    parser.add_argument("--encoding", default="utf-8-sig", help="Use cp1251 if needed")
    parser.add_argument("--max-chars", type=int, default=2200)
    args = parser.parse_args()
    try:
        import pandas  # Check the only external dependency before parsing.
    except ImportError:
        parser.exit(2, "Install pandas first: python -m pip install pandas\n")
    try:
        documents = parse_corpus(args.input, args.encoding, args.max_chars)
        frame = to_dataframe(documents)
    except (ValueError, OSError) as error:
        parser.exit(2, str(error) + "\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "documents.json"
    frame_path = args.output_dir / "fragments.pkl"
    json_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    frame.to_pickle(frame_path)
    failures = sum(doc["parse_status"] == "failed" for doc in documents)
    for document in documents:
        for warning in document["warnings"]:
            print(f"{document['metadata']['file']}: {warning}", file=sys.stderr)
    print(f"Документов: {len(documents)}; фрагментов: {len(frame)}; ошибок: {failures}")
    print(f"DataFrame: {frame_path}")
    print(f"Исходники и структура: {json_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

