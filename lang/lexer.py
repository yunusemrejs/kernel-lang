"""Span-tracking lexer for kernel-lang (.x source files)."""

from __future__ import annotations

from dataclasses import dataclass

from lang.diagnostics import DiagnosticBag, FixHint, Span

KEYWORDS = frozenset(
    {
        "kernel",
        "parallel",
        "let",
        "if",
        "else",
        "cast",
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "shared",
        "barrier",
        "for",
        "tile",
        "true",
        "false",
    }
)

_TWO_CHAR_TOKENS: dict[str, str] = {
    "..": "DOTDOT",
    "==": "EQEQ",
    "!=": "NEQ",
    "<=": "LTE",
    ">=": "GTE",
    "<<": "SHL",
    ">>": "SHR",
}

_ONE_CHAR_TOKENS: dict[str, str] = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "<": "LT",
    ">": "GT",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    "=": "EQ",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "!": "BANG",
    "&": "AMP",
    "|": "PIPE",
    "^": "CARET",
    "~": "TILDE",
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: Span


def tokenize(source: str, filename: str, diags: DiagnosticBag) -> list[Token]:
    """Tokenize kernel-lang source text into Tokens with exact 1-indexed spans."""
    tokens: list[Token] = []
    n = len(source)
    pos = 0
    line = 1
    col = 1

    def advance() -> str:
        nonlocal pos, line, col
        ch = source[pos]
        pos += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        return ch

    while pos < n:
        ch = source[pos]

        # Whitespace
        if ch in " \t\r\n":
            advance()
            continue

        # Line comment //
        if ch == "/" and pos + 1 < n and source[pos + 1] == "/":
            while pos < n and source[pos] != "\n":
                advance()
            continue

        # Block comment /* ... */
        if ch == "/" and pos + 1 < n and source[pos + 1] == "*":
            start_line, start_col = line, col
            advance()
            advance()
            closed = False
            while pos < n:
                if source[pos] == "*" and pos + 1 < n and source[pos + 1] == "/":
                    advance()
                    advance()
                    closed = True
                    break
                advance()
            if not closed:
                span = Span(filename, start_line, start_col, line, max(1, col))
                diags.error(
                    "KLE0001",
                    "Unterminated block comment '/* ... */'.",
                    span,
                    [FixHint(summary="Add closing '*/' to terminate the block comment.")],
                )
            continue

        start_line, start_col = line, col

        # Identifiers and keywords
        if ch.isalpha() or ch == "_":
            buf = []
            while pos < n and (source[pos].isalnum() or source[pos] == "_"):
                buf.append(advance())
            text = "".join(buf)
            end_col = max(start_col, col - 1)
            kind = text.upper() if text in KEYWORDS else "IDENT"
            tokens.append(Token(kind, text, Span(filename, start_line, start_col, line, end_col)))
            continue

        # Numbers (hex int, decimal int, or float supporting scientific notation)
        if ch.isdigit():
            if ch == "0" and pos + 1 < n and source[pos + 1] in "xX":
                buf = [advance(), advance()]
                hex_digits = 0
                while pos < n and source[pos] in "0123456789abcdefABCDEF":
                    buf.append(advance())
                    hex_digits += 1
                text = "".join(buf)
                end_col = max(start_col, col - 1)
                if hex_digits == 0:
                    diags.error(
                        "KLE0002",
                        f"Malformed hexadecimal literal '{text}'.",
                        Span(filename, start_line, start_col, line, end_col),
                        [FixHint(summary="Provide hexadecimal digits after '0x', e.g. 0xF or 0xFF.")],
                    )
                else:
                    tokens.append(Token("INT", text, Span(filename, start_line, start_col, line, end_col)))
                continue
            buf = []
            is_float = False
            while pos < n and source[pos].isdigit():
                buf.append(advance())
            # Decimal point (avoid consuming range operator '..')
            if (
                pos < n
                and source[pos] == "."
                and (pos + 1 >= n or source[pos + 1] != ".")
            ):
                is_float = True
                buf.append(advance())
                while pos < n and source[pos].isdigit():
                    buf.append(advance())
            if pos < n and source[pos] in "eE":
                is_float = True
                buf.append(advance())
                if pos < n and source[pos] in "+-":
                    buf.append(advance())
                exp_digits = 0
                while pos < n and source[pos].isdigit():
                    buf.append(advance())
                    exp_digits += 1
                if exp_digits == 0:
                    end_col = max(start_col, col - 1)
                    diags.error(
                        "KLE0002",
                        f"Malformed floating-point exponent in literal '{''.join(buf)}'.",
                        Span(filename, start_line, start_col, line, end_col),
                        [FixHint(summary="Provide digits after 'e'/'E', e.g. 1e-5.")],
                    )
            text = "".join(buf)
            end_col = max(start_col, col - 1)
            kind = "FLOAT" if is_float else "INT"
            tokens.append(Token(kind, text, Span(filename, start_line, start_col, line, end_col)))
            continue

        # Three-character ellipsis operator '...' (rank polymorphism)
        if pos + 2 < n and source[pos : pos + 3] == "...":
            advance()
            advance()
            advance()
            end_col = max(start_col, col - 1)
            tokens.append(
                Token(
                    "ELLIPSIS",
                    "...",
                    Span(filename, start_line, start_col, line, end_col),
                )
            )
            continue

        # Two-character operators
        if pos + 1 < n:
            two = source[pos : pos + 2]
            if two in _TWO_CHAR_TOKENS:
                advance()
                advance()
                end_col = max(start_col, col - 1)
                tokens.append(
                    Token(
                        _TWO_CHAR_TOKENS[two],
                        two,
                        Span(filename, start_line, start_col, line, end_col),
                    )
                )
                continue

        # Single-character operators and delimiters
        if ch in _ONE_CHAR_TOKENS:
            advance()
            tokens.append(
                Token(
                    _ONE_CHAR_TOKENS[ch],
                    ch,
                    Span(filename, start_line, start_col, start_line, start_col),
                )
            )
            continue

        # Unknown character
        bad = advance()
        span = Span(filename, start_line, start_col, start_line, start_col)
        diags.error(
            "KLE0003",
            f"Unexpected character {bad!r} in kernel source.",
            span,
            [FixHint(summary=f"Remove or replace invalid character {bad!r}.", replacement="", span=span)],
        )

    eof_span = Span(filename, line, max(1, col), line, max(1, col))
    tokens.append(Token("EOF", "", eof_span))
    return tokens
