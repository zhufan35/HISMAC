"""Small YAML subset parser used when PyYAML is unavailable.

It supports nested mappings, inline lists, quoted strings, booleans, null and
numeric scalars. The released configuration files intentionally stay within
this subset so smoke tests do not require an extra package.
"""

import ast


def _scalar(value):
    value = value.strip()
    if value == "":
        return None
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "Null", "~"):
        return None
    if value in ("{}", "[]"):
        return {} if value == "{}" else []
    if value.startswith("[") and value.endswith("]"):
        return ast.literal_eval(value)
    if (
        (value.startswith("'") and value.endswith("'"))
        or (value.startswith('"') and value.endswith('"'))
    ):
        return ast.literal_eval(value)
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def loads(text):
    lines = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, raw.strip()))

    def parse_block(index, indent):
        result = {}
        while index < len(lines):
            line_indent, content = lines[index]
            if line_indent < indent:
                break
            if line_indent != indent:
                raise ValueError("Unexpected indentation near %r" % content)
            if ":" not in content:
                raise ValueError("Expected key:value near %r" % content)
            key, raw_value = content.split(":", 1)
            key = key.strip()
            value = _scalar(raw_value)
            index += 1
            if raw_value.strip() == "" and index < len(lines):
                child_indent = lines[index][0]
                if child_indent > indent:
                    value, index = parse_block(index, child_indent)
            result[key] = value
        return result, index

    if not lines:
        return {}
    result, final = parse_block(0, lines[0][0])
    if final != len(lines):
        raise ValueError("Could not parse complete YAML document")
    return result
