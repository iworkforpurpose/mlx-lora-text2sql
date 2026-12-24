"""Prompt builders and SQL extraction helpers for text-to-SQL inference."""

from __future__ import annotations

import re

_FENCE_RE = re.compile(
    r"```(?:sql|sqlite)?\s*\n?(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)
_OPEN_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?")
_SQL_BLOCK_START_RE = re.compile(
    r"^(?:--|/\*|SELECT|WITH|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|"
    r"PRAGMA|ATTACH|DETACH|BEGIN|COMMIT|ROLLBACK|EXPLAIN|VACUUM|VALUES|"
    r"FROM|WHERE|GROUP|ORDER|HAVING|LIMIT|UNION|INTERSECT|EXCEPT|"
    r"JOIN|LEFT|RIGHT|INNER|OUTER|CROSS)\b",
    flags=re.IGNORECASE,
)


def build_sql_prompt(schema_ddl: str, question: str) -> str:
    """Construct `<schema>\\nQ: <question>\\nA:` with strictly no trailing space."""
    schema = schema_ddl.strip()
    q = question.strip()
    if schema:
        return f"{schema}\nQ: {q}\nA:"
    return f"Q: {q}\nA:"


def build_repair_prompt(
    schema_ddl: str,
    question: str,
    failed_sql: str,
    sqlite_error: str,
) -> str:
    """Construct a deterministic self-repair prompt ending strictly with ``\\nA:``."""
    parts: list[str] = []
    schema = schema_ddl.strip()
    if schema:
        parts.append(schema)
    parts.extend(
        [
            f"Q: {question.strip()}",
            f"Failed SQL: {failed_sql.strip()}",
            f"SQLite error: {sqlite_error.strip()}",
            "Fix the SQL query for the question above.",
            "A:",
        ]
    )
    return "\n".join(parts)


def extract_sql(raw_output: str) -> str:
    """Extract clean single-line SQL from raw model output without masking stacked queries."""
    text = raw_output.strip()
    if not text:
        return ""

    fenced_match = _FENCE_RE.search(text)
    if fenced_match:
        text = fenced_match.group(1).strip()
    elif text.startswith("```"):
        text = _OPEN_FENCE_RE.sub("", text).strip()
    elif len(text) >= 2 and text.startswith("`") and text.endswith("`") and text.count("`") == 2:
        text = text[1:-1].strip()

    if not text:
        return ""

    # Drop surrounding non-SQL prose paragraphs separated by blank lines,
    # while keeping contiguous SQL paragraphs (including stacked statements) intact.
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) > 1:
        sql_start_idx = next(
            (i for i, block in enumerate(blocks) if _SQL_BLOCK_START_RE.match(block)),
            None,
        )
        if sql_start_idx is not None:
            kept = [blocks[sql_start_idx]]
            for block in blocks[sql_start_idx + 1 :]:
                if _SQL_BLOCK_START_RE.match(block):
                    kept.append(block)
                else:
                    break
            text = " ".join(kept)
        else:
            text = blocks[0]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (
        len(lines) > 1
        and lines[0].endswith(":")
        and not _SQL_BLOCK_START_RE.match(lines[0])
        and _SQL_BLOCK_START_RE.match(lines[1])
    ):
        lines = lines[1:]

    return " ".join(lines)
