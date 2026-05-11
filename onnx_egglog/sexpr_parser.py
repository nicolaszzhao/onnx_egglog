"""S-expression parser for egglog extraction output.

Parses strings like:
  (FusedConvBN (Input "data") (Weight "w") ... 3 3 1 1 0 0 0 0 1 1 1)
into a nested Python structure for the graph decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass
class SExprNode:
    """A parsed S-expression node: (head child1 child2 ...)"""

    head: str
    children: list[SExprAtom]


# An atom is either a nested node, an int, a float, or a string.
SExprAtom = Union[SExprNode, int, float, str]


def parse_sexpr(text: str) -> SExprAtom:
    """Parse an S-expression string into a nested SExprNode tree.

    Examples:
        >>> parse_sexpr('(Relu (Input "x"))')
        SExprNode(head='Relu', children=[SExprNode(head='Input', children=['x'])])

        >>> parse_sexpr('42')
        42
    """
    tokens = _tokenize(text)
    result, pos = _parse_tokens(tokens, 0)
    if pos != len(tokens):
        raise ValueError(
            f"Unexpected tokens after position {pos}: {tokens[pos:]}"
        )
    return result


def _tokenize(text: str) -> list[str]:
    """Tokenize S-expression text into a list of tokens."""
    tokens: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == '(':
            tokens.append('(')
            i += 1
        elif ch == ')':
            tokens.append(')')
            i += 1
        elif ch == '"':
            # String literal
            j = i + 1
            while j < len(text) and text[j] != '"':
                if text[j] == '\\':
                    j += 1  # skip escaped character
                j += 1
            tokens.append(text[i : j + 1])
            i = j + 1
        else:
            # Atom (number or symbol)
            j = i
            while j < len(text) and text[j] not in '() \t\n\r':
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _parse_tokens(tokens: list[str], pos: int) -> tuple[SExprAtom, int]:
    """Recursively parse tokens starting at pos. Returns (value, new_pos)."""
    if pos >= len(tokens):
        raise ValueError("Unexpected end of input")

    token = tokens[pos]

    if token == '(':
        # Parse list: (head child1 child2 ...)
        pos += 1
        if pos >= len(tokens) or tokens[pos] == ')':
            raise ValueError("Empty S-expression () not allowed")

        head = tokens[pos]
        pos += 1

        children: list[SExprAtom] = []
        while pos < len(tokens) and tokens[pos] != ')':
            child, pos = _parse_tokens(tokens, pos)
            children.append(child)

        if pos >= len(tokens):
            raise ValueError("Unclosed parenthesis")
        pos += 1  # consume ')'

        return SExprNode(head=head, children=children), pos

    elif token.startswith('"'):
        # String literal — strip quotes and unescape
        s = token[1:-1].replace('\\"', '"').replace('\\\\', '\\')
        return s, pos + 1

    else:
        # Try int, then float, then treat as symbol string
        return _parse_atom(token), pos + 1


def _parse_atom(token: str) -> int | float | str:
    """Parse a bare atom token as int, float, or symbol."""
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        pass
    return token
