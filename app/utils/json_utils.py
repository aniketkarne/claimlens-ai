"""JSON utilities for ClaimLens AI."""

import json
import re
from typing import Any, Optional


def _parse_dict(candidate: str) -> Optional[dict]:
    """
    Parse a string as JSON, returning it only when it is a JSON object.

    ``json.loads`` accepts any JSON value, so a bare list or scalar parses
    successfully and would otherwise be returned to callers that expect a
    mapping and immediately call ``.get()`` on it.

    Args:
        candidate: String to parse

    Returns:
        The parsed dict, or None when the string is not a JSON object
    """
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def _iter_balanced_objects(text: str):
    """
    Yield every balanced ``{...}`` span in ``text``, largest first.

    A regex cannot do this: ``\\{[\\s\\S]*\\}`` always spans from the first
    opening brace to the last closing brace, so trailing prose containing a
    brace, or a second object on a later line, produces one span that is not
    valid JSON. Braces inside JSON string values are skipped here so
    ``{"note": "use {x} here"}`` stays a single object.

    Args:
        text: Text to scan

    Yields:
        Balanced object substrings, longest first
    """
    spans = []
    depth = 0
    start = None
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(text[start:index + 1])
                    start = None

    spans.sort(key=len, reverse=True)
    return spans


def safe_json_parse(json_string: str) -> Optional[dict]:
    """
    Safely parse a JSON string, handling common issues.

    Args:
        json_string: String to parse as JSON

    Returns:
        Parsed dict or None if parsing fails
    """
    if not json_string or not json_string.strip():
        return None

    parsed = _parse_dict(json_string)
    if parsed is not None:
        return parsed

    # Remove BOM
    fixed = json_string
    if fixed.startswith('\ufeff'):
        fixed = fixed[1:]

    parsed = _parse_dict(fixed)
    if parsed is not None:
        return parsed

    # Try extracting JSON from text
    return extract_json_from_text(fixed)


def extract_json_from_text(text: str) -> Optional[dict]:
    """
    Extract JSON from text that may contain other content.

    Args:
        text: Text that may contain JSON

    Returns:
        Extracted JSON as dict or None
    """
    if not text:
        return None

    # Try to find JSON in markdown code blocks
    code_block_pattern = r'```(?:json)?\s*([\s\S]*?)```'
    matches = re.findall(code_block_pattern, text)

    for match in matches:
        parsed = _parse_dict(match.strip())
        if parsed is not None:
            return parsed

    # Try to find raw JSON objects
    for span in _iter_balanced_objects(text):
        parsed = _parse_dict(span)
        if parsed is not None:
            return parsed

    return None


def pretty_print_json(data: Any) -> str:
    """
    Pretty print JSON data.

    Args:
        data: Data to serialize

    Returns:
        Formatted JSON string
    """
    return json.dumps(data, indent=2, default=str)


def compact_json(data: Any) -> str:
    """
    Create compact JSON string.

    Args:
        data: Data to serialize

    Returns:
        Compact JSON string
    """
    return json.dumps(data, separators=(',', ':'), default=str)
