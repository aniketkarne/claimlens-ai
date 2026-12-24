"""Tests for the JSON utilities' parsing contract."""

import pytest

from app.utils.json_utils import (
    extract_json_from_text,
    safe_json_parse,
)


class TestSafeJsonParseReturnsDict:
    """safe_json_parse is annotated Optional[dict]; it must honour that."""

    @pytest.mark.parametrize(
        "payload",
        ['[1, 2, 3]', '"just a string"', '42', 'true', 'null', '3.14'],
    )
    def test_non_object_json_is_rejected(self, payload):
        """A bare list or scalar is not a dict and must not be returned."""
        assert safe_json_parse(payload) is None

    def test_object_is_returned(self):
        """A JSON object still parses."""
        assert safe_json_parse('{"a": 1}') == {"a": 1}

    def test_empty_and_blank_return_none(self):
        """Blank input returns None rather than raising."""
        assert safe_json_parse("") is None
        assert safe_json_parse("   ") is None
        assert safe_json_parse(None) is None

    def test_bom_prefixed_object_parses(self):
        """A UTF-8 BOM in front of a JSON object is stripped."""
        assert safe_json_parse('\ufeff{"a": 1}') == {"a": 1}

    def test_bom_prefixed_prose_then_object_parses(self):
        """The BOM-stripped string reaches the text extractor."""
        assert safe_json_parse('\ufeffResult: {"a": 1}') == {"a": 1}


class TestExtractJsonFromText:
    """Brace matching must not span unrelated braces."""

    def test_trailing_prose_containing_a_brace(self):
        """Prose after the object that contains '}' must not break the parse."""
        text = '{"a": 1}\nNote: use {braces} carefully'
        assert extract_json_from_text(text) == {"a": 1}

    def test_two_objects_on_separate_lines(self):
        """Two objects must not be merged into one unparseable span."""
        text = '{"a": 1}\n{"b": 2}'
        assert extract_json_from_text(text) == {"a": 1}

    def test_largest_object_wins(self):
        """With several candidates the largest parseable object is returned."""
        text = '{"a": 1}\n{"b": 2, "c": 3, "d": 4}'
        assert extract_json_from_text(text) == {"b": 2, "c": 3, "d": 4}

    def test_braces_inside_string_values(self):
        """Braces inside a JSON string value stay part of that string."""
        text = '{"note": "use {x} here"}'
        assert extract_json_from_text(text) == {"note": "use {x} here"}

    def test_escaped_quote_inside_string_value(self):
        """An escaped quote does not end the string early."""
        text = '{"note": "he said \\"hi\\" then {x}"}'
        assert extract_json_from_text(text) == {"note": 'he said "hi" then {x}'}

    def test_nested_objects(self):
        """Nested objects parse as one object."""
        assert extract_json_from_text('{"a": {"b": 1}}') == {"a": {"b": 1}}

    def test_prose_before_object(self):
        """Leading prose is skipped."""
        assert extract_json_from_text('Here you go: {"a": 1}') == {"a": 1}

    def test_markdown_code_block(self):
        """A fenced JSON block is preferred."""
        text = '```json\n{"a": 1}\n```'
        assert extract_json_from_text(text) == {"a": 1}

    def test_markdown_block_with_trailing_brace_prose(self):
        """A fenced block is used even when the prose around it has braces."""
        text = 'Result {below}:\n```json\n{"a": 1}\n```\nNote: {done}'
        assert extract_json_from_text(text) == {"a": 1}

    def test_non_object_code_block_is_rejected(self):
        """A fenced block holding a list does not satisfy the dict contract."""
        text = '```json\n[1, 2, 3]\n```'
        assert extract_json_from_text(text) is None

    def test_no_json_returns_none(self):
        """Plain prose with no object returns None."""
        assert extract_json_from_text("no json here at all") is None

    def test_empty_returns_none(self):
        """Empty input returns None."""
        assert extract_json_from_text("") is None

    def test_unbalanced_braces_return_none(self):
        """An unterminated object returns None rather than raising."""
        assert extract_json_from_text('{"a": 1') is None
