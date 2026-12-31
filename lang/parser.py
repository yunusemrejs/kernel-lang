"""Recursive-descent parser for kernel-lang (.x source files)."""

from __future__ import annotations

import math

from lang.ast import (
    AssignStmt,
    BarrierStmt,
    BinaryExpr,
    BoolLit,
    BufferParam,
    CallExpr,
    CastExpr,
    DimExpr,
    Expr,
    ForStmt,
    IdentExpr,
    IfStmt,
    IndexExpr,
    KernelDecl,
    LetStmt,
    NumberLit,
    ParallelStmt,
    Param,
    RangeExpr,
    ReduceExpr,
    ScalarParam,
    SharedDecl,
    SimdgroupLoadExpr,
    SimdgroupOpStmt,
    SimdgroupZerosExpr,
    Stmt,
    TileOpStmt,
    TileZerosExpr,
    TypeParam,
    TypeRef,
    UnaryExpr,
)
from lang.diagnostics import DiagnosticBag, FixHint, Span
from lang.lexer import Token, tokenize

_MAX_NESTING_DEPTH = 64

_ACCESS_MAP = {
    "in": "read",
    "out": "write",
    "inout": "read_write",
}

_REDUCE_OPS = {
    "REDUCE_SUM": "reduce_sum",
    "REDUCE_MAX": "reduce_max",
    "REDUCE_MIN": "reduce_min",
}


class _ParseAbort(Exception):
    """Internal sentinel for unrecoverable local parse errors."""


class Parser:
    """Recursive-descent parser producing AST + structured JSON diagnostics."""

    def __init__(self, tokens: list[Token], diags: DiagnosticBag) -> None:
        self._tokens = tokens
        self._pos = 0
        self._diags = diags
        self._depth = 0

    @property
    def cur(self) -> Token:
        return self._tokens[self._pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self._pos + offset, len(self._tokens) - 1)
        return self._tokens[idx]

    def advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def match(self, *kinds: str) -> Token | None:
        if self.cur.kind in kinds:
            return self.advance()
        return None

    def match_contextual(self, word: str) -> Token | None:
        if self.cur.kind == "IDENT" and self.cur.value == word:
            return self.advance()
        return None

    def expect_contextual(self, word: str, desc: str, fix: str | None = None) -> Token:
        tok = self.match_contextual(word)
        if tok is not None:
            return tok
        cur = self.cur
        hints = [FixHint(summary=fix)] if fix else [FixHint(summary=f"Insert expected {desc}.")]
        self._diags.error(
            "KLE0004",
            f"Expected {desc}, found {cur.value!r} ({cur.kind}).",
            cur.span,
            hints,
        )
        raise _ParseAbort()

    def expect(self, kind: str, desc: str, fix: str | None = None) -> Token:
        if self.cur.kind == kind:
            return self.advance()
        tok = self.cur
        hints = [FixHint(summary=fix)] if fix else [FixHint(summary=f"Insert expected {desc}.")]
        self._diags.error(
            "KLE0004",
            f"Expected {desc}, found {tok.value!r} ({tok.kind}).",
            tok.span,
            hints,
        )
        raise _ParseAbort()

    def _enter_depth(self, span: Span) -> None:
        self._depth += 1
        if self._depth > _MAX_NESTING_DEPTH:
            self._diags.error(
                "KLE0009",
                f"Maximum expression/block nesting depth ({_MAX_NESTING_DEPTH}) exceeded.",
                span,
                [FixHint(summary="Flatten deeply nested expressions or blocks using `let` bindings.")],
            )
            raise _ParseAbort()

    def _leave_depth(self) -> None:
        self._depth = max(0, self._depth - 1)

    def parse_program(self) -> KernelDecl | None:
        if self.cur.kind == "EOF":
            self._diags.error(
                "KLE0005",
                "Empty source file: expected a `kernel` declaration.",
                self.cur.span,
                [
                    FixHint(
                        summary="Define a kernel, e.g. `kernel vec_add<T: float>(a: in tensor<T>[N], b: in tensor<T>[N], out: out tensor<T>[N]) { ... }`."
                    )
                ],
            )
            return None

        try:
            decl = self.parse_kernel_decl()
            if self.cur.kind != "EOF":
                self._diags.error(
                    "KLE0006",
                    f"Unexpected trailing token {self.cur.value!r} after kernel declaration.",
                    self.cur.span,
                    [FixHint(summary="Remove extra tokens outside the kernel block; one kernel per file is supported in M1.")],
                )
            return decl
        except _ParseAbort:
            return None

    def parse_kernel_decl(self) -> KernelDecl:
        kw = self.expect("KERNEL", "'kernel' keyword", "Start the declaration with the 'kernel' keyword.")
        name_tok = self.expect("IDENT", "kernel identifier", "Provide a valid identifier name after 'kernel'.")

        type_params: list[TypeParam] = []
        if self.match("LT"):
            while True:
                tp_name = self.expect("IDENT", "type parameter name", "Provide a type parameter like `T`.")
                constraint: str | None = None
                end_span = tp_name.span
                if self.match("COLON"):
                    c_tok = self.expect("IDENT", "type constraint ('float', 'int', or 'any')")
                    constraint = c_tok.value
                    end_span = c_tok.span
                type_params.append(TypeParam(tp_name.value, constraint, tp_name.span.merge(end_span)))
                if not self.match("COMMA"):
                    break
            self.expect("GT", "'>' closing type parameters", "Close type parameter list with '>'.")

        self.expect("LPAREN", "'(' starting parameter list")
        params: list[Param] = []
        while self.cur.kind not in ("RPAREN", "EOF"):
            params.append(self.parse_param())
            if not self.match("COMMA"):
                break
        self.expect("RPAREN", "')' closing parameter list")

        self.expect("LBRACE", "'{' opening kernel body")
        body = self.parse_block_stmts()
        close_tok = self.expect("RBRACE", "'}' closing kernel body")

        return KernelDecl(
            name=name_tok.value,
            name_span=name_tok.span,
            type_params=tuple(type_params),
            params=tuple(params),
            body=tuple(body),
            span=kw.span.merge(close_tok.span),
        )

    def parse_param(self) -> Param:
        name_tok = self.expect("IDENT", "parameter name")
        self.expect("COLON", "':' after parameter name", f"Add ':' after parameter '{name_tok.value}'.")

        if self.cur.kind == "IDENT" and self.cur.value in _ACCESS_MAP:
            access_tok = self.advance()
            access = _ACCESS_MAP[access_tok.value]
            self.expect_contextual(
                "tensor",
                "'tensor' keyword",
                f"Use '{access_tok.value} tensor<T>[N]' for buffer parameters.",
            )
            self.expect("LT", "'<' before tensor dtype")
            dtype_ref = self.parse_type_ref()
            self.expect("GT", "'>' after tensor dtype")
            self.expect("LBRACKET", "'[' before tensor dimensions")
            dims: list[DimExpr] = []
            while True:
                if self.cur.kind == "ELLIPSIS":
                    dtok = self.advance()
                    dims.append(DimExpr("...", dtok.span, is_ellipsis=True))
                elif self.cur.kind == "INT":
                    dtok = self.advance()
                    dims.append(DimExpr(int(dtok.value, 0), dtok.span))
                elif self.cur.kind == "IDENT":
                    dtok = self.advance()
                    dims.append(DimExpr(dtok.value, dtok.span))
                else:
                    self._diags.error(
                        "KLE0007",
                        f"Expected tensor dimension name, integer, or '...', found {self.cur.value!r}.",
                        self.cur.span,
                        [
                            FixHint(
                                summary="Specify dimensions as positive integers, symbolic names, or rank-polymorphic '...', e.g. `[M, N]`, `[...]`, or `[..., N]`."
                            )
                        ],
                    )
                    raise _ParseAbort()
                if not self.match("COMMA"):
                    break
            rbr = self.expect("RBRACKET", "']' after tensor dimensions")
            return BufferParam(
                name=name_tok.value,
                access=access,
                dtype=dtype_ref,
                dims=tuple(dims),
                span=name_tok.span.merge(rbr.span),
            )

        if self.match_contextual("scalar") is not None:
            self.expect("LT", "'<' before scalar dtype")
            dtype_ref = self.parse_type_ref()
            gt = self.expect("GT", "'>' after scalar dtype")
            return ScalarParam(
                name=name_tok.value,
                dtype=dtype_ref,
                span=name_tok.span.merge(gt.span),
            )

        self._diags.error(
            "KLE0007",
            f"Expected 'in', 'out', 'inout', or 'scalar' for parameter '{name_tok.value}', found {self.cur.value!r}.",
            self.cur.span,
            [
                FixHint(
                    summary=f"Annotate '{name_tok.value}' as `in tensor<T>[N]`, `out tensor<T>[N]`, or `scalar<f32>`."
                )
            ],
        )
        raise _ParseAbort()

    def parse_type_ref(self) -> TypeRef:
        tok = self.expect("IDENT", "type name (e.g. f32, f16, bf16, T)")
        return TypeRef(tok.value, tok.span)

    def parse_block_stmts(self) -> list[Stmt]:
        stmts: list[Stmt] = []
        while self.cur.kind not in ("RBRACE", "EOF"):
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Stmt:
        self._enter_depth(self.cur.span)
        try:
            if self.cur.kind == "PARALLEL":
                return self.parse_parallel_stmt()
            if self.cur.kind == "LET":
                return self.parse_let_stmt()
            if self.cur.kind == "IF":
                return self.parse_if_stmt()
            if self.cur.kind == "SHARED":
                return self.parse_shared_decl()
            if self.cur.kind == "BARRIER":
                return self.parse_barrier_stmt()
            if self.cur.kind == "FOR":
                return self.parse_for_stmt()
            if self.cur.kind == "IDENT" and self.cur.value in ("tile_load", "tile_store", "tile_dequant_q4") and self.peek().kind == "LPAREN":
                return self.parse_tile_op_stmt()
            if (
                self.cur.kind == "IDENT"
                and self.cur.value in ("gemm_tile", "simdgroup_mma", "simdgroup_multiply_accumulate", "simdgroup_store")
                and self.peek().kind == "LPAREN"
            ):
                return self.parse_simdgroup_op_stmt()
            if self.cur.kind == "IDENT" and self.peek().kind == "LBRACKET":
                return self.parse_assign_stmt()

            tok = self.cur
            self._diags.error(
                "KLE0008",
                f"Unexpected token {tok.value!r} at start of statement.",
                tok.span,
                [
                    FixHint(
                        summary="Statements must start with `parallel`, `let`, `if`, `shared`, `barrier`, `for`, `tile_load`/`tile_store`, `gemm_tile`/`simdgroup_mma`/`simdgroup_store`, or an indexed buffer assignment `out[i] = ...;`."
                    )
                ],
            )
            raise _ParseAbort()
        finally:
            self._leave_depth()

    def _parse_parallel_range_item(self) -> tuple[RangeExpr, int | None]:
        if self.match("TILE"):
            self.expect("LPAREN", "'(' after 'tile'")
            rng = self.parse_range_expr()
            self.expect("COMMA", "',' before tile size")
            ts_tok = self.expect("INT", "positive integer tile size")
            self.expect("RPAREN", "')' closing tile(0..N, TILE)")
            return rng, int(ts_tok.value)
        return self.parse_range_expr(), None

    def parse_parallel_stmt(self) -> ParallelStmt:
        kw = self.expect("PARALLEL", "'parallel' keyword")
        vars_list: list[str] = []
        var_spans: list[Span] = []
        ranges: list[RangeExpr] = []
        tile_sizes: list[int | None] = []

        if self.match("LPAREN"):
            while True:
                vt = self.expect("IDENT", "parallel loop variable")
                vars_list.append(vt.value)
                var_spans.append(vt.span)
                if not self.match("COMMA"):
                    break
            self.expect("RPAREN", "')' after parallel loop variables")
            self.expect_contextual("in", "'in' keyword after parallel variables")
            self.expect("LPAREN", "'(' before parallel ranges")
            while True:
                rng, tsz = self._parse_parallel_range_item()
                ranges.append(rng)
                tile_sizes.append(tsz)
                if not self.match("COMMA"):
                    break
            self.expect("RPAREN", "')' after parallel ranges")
        else:
            vt = self.expect("IDENT", "parallel loop variable")
            vars_list.append(vt.value)
            var_spans.append(vt.span)
            self.expect_contextual("in", "'in' keyword after parallel variable")
            rng, tsz = self._parse_parallel_range_item()
            ranges.append(rng)
            tile_sizes.append(tsz)

        self.expect("LBRACE", "'{' starting parallel body")
        body = self.parse_block_stmts()
        rbrace = self.expect("RBRACE", "'}' closing parallel body")
        return ParallelStmt(
            vars=tuple(vars_list),
            var_spans=tuple(var_spans),
            ranges=tuple(ranges),
            body=tuple(body),
            span=kw.span.merge(rbrace.span),
            tile_sizes=tuple(tile_sizes),
        )

    def parse_let_stmt(self) -> LetStmt:
        kw = self.expect("LET", "'let' keyword")
        name_tok = self.expect("IDENT", "variable name after 'let'")
        dtype: TypeRef | None = None
        if self.match("COLON"):
            dtype = self.parse_type_ref()
        self.expect("EQ", "'=' in let binding")
        value = self.parse_expr()
        semi = self.expect("SEMI", "';' terminating let binding", "Add ';' at the end of the `let` statement.")
        return LetStmt(
            name=name_tok.value,
            name_span=name_tok.span,
            dtype=dtype,
            value=value,
            span=kw.span.merge(semi.span),
        )

    def parse_assign_stmt(self) -> AssignStmt:
        target_tok = self.expect("IDENT", "output buffer name")
        self.expect("LBRACKET", "'[' before index expression")
        indices = [self.parse_expr()]
        while self.match("COMMA"):
            indices.append(self.parse_expr())
        self.expect("RBRACKET", "']' after index expression")
        self.expect("EQ", "'=' in buffer assignment")
        val = self.parse_expr()
        semi = self.expect("SEMI", "';' terminating assignment", "Add ';' at the end of the assignment.")
        return AssignStmt(
            target=target_tok.value,
            target_span=target_tok.span,
            indices=tuple(indices),
            value=val,
            span=target_tok.span.merge(semi.span),
        )

    def parse_if_stmt(self) -> IfStmt:
        kw = self.expect("IF", "'if' keyword")
        cond = self.parse_expr()
        self.expect("LBRACE", "'{' opening if body")
        then_body = self.parse_block_stmts()
        end_tok = self.expect("RBRACE", "'}' closing if body")
        else_body: list[Stmt] = []
        if self.match("ELSE"):
            self.expect("LBRACE", "'{' opening else body")
            else_body = self.parse_block_stmts()
            end_tok = self.expect("RBRACE", "'}' closing else body")
        return IfStmt(
            cond=cond,
            then_body=tuple(then_body),
            else_body=tuple(else_body),
            span=kw.span.merge(end_tok.span),
        )

    def parse_shared_decl(self) -> SharedDecl:
        kw = self.expect("SHARED", "'shared' keyword")
        name_tok = self.expect("IDENT", "shared buffer name")
        self.expect("COLON", "':' after shared buffer name")
        self.expect_contextual("tensor", "'tensor' keyword", "Use `shared buf: tensor<f32>[256];` or `shared sa: tensor<T>[64, 32];`.")
        self.expect("LT", "'<' before shared element dtype")
        dtype_ref = self.parse_type_ref()
        self.expect("GT", "'>' after shared element dtype")
        self.expect("LBRACKET", "'[' before shared buffer size")
        dims: list[int] = []
        while True:
            size_tok = self.expect("INT", "positive integer shared buffer dimension")
            dims.append(int(size_tok.value))
            if not self.match("COMMA"):
                break
        self.expect("RBRACKET", "']' after shared buffer size")
        semi = self.expect("SEMI", "';' terminating shared declaration")
        total = math.prod(dims) if dims else 0
        return SharedDecl(
            name=name_tok.value,
            name_span=name_tok.span,
            dtype=dtype_ref,
            size=total,
            span=kw.span.merge(semi.span),
            dims=tuple(dims),
        )

    def parse_barrier_stmt(self) -> BarrierStmt:
        kw = self.expect("BARRIER", "'barrier' keyword")
        self.expect("LPAREN", "'(' after 'barrier'")
        scope = "mem_threadgroup"
        if self.cur.kind == "IDENT":
            scope = self.advance().value
        self.expect("RPAREN", "')' closing barrier()")
        semi = self.expect("SEMI", "';' terminating barrier()")
        return BarrierStmt(scope=scope, span=kw.span.merge(semi.span))

    def parse_for_stmt(self) -> ForStmt:
        kw = self.expect("FOR", "'for' keyword")
        var_tok = self.expect("IDENT", "loop index variable")
        self.expect_contextual("in", "'in' keyword after loop variable")
        tile_size: int | None = None
        if self.match("TILE"):
            self.expect("LPAREN", "'(' after 'tile'")
            rng = self.parse_range_expr()
            self.expect("COMMA", "',' before tile size")
            ts_tok = self.expect("INT", "positive integer tile size")
            tile_size = int(ts_tok.value)
            self.expect("RPAREN", "')' closing tile(0..N, TILE)")
        else:
            rng = self.parse_range_expr()
        self.expect("LBRACE", "'{' opening for body")
        body = self.parse_block_stmts()
        rbrace = self.expect("RBRACE", "'}' closing for body")
        return ForStmt(
            var=var_tok.value,
            var_span=var_tok.span,
            iter_range=rng,
            tile_size=tile_size,
            body=tuple(body),
            span=kw.span.merge(rbrace.span),
        )

    def parse_tile_op_stmt(self) -> TileOpStmt:
        op_tok = self.expect("IDENT", "'tile_load', 'tile_store', or 'tile_dequant_q4'")
        self.expect("LPAREN", "'(' starting tile op arguments")
        args: list[Expr] = []
        while self.cur.kind not in ("RPAREN", "EOF"):
            args.append(self.parse_expr())
            if not self.match("COMMA"):
                break
        self.expect("RPAREN", "')' closing tile op")
        semi = self.expect("SEMI", "';' terminating tile op statement")
        return TileOpStmt(op=op_tok.value, args=tuple(args), span=op_tok.span.merge(semi.span))

    def parse_simdgroup_op_stmt(self) -> SimdgroupOpStmt:
        op_tok = self.expect("IDENT", "simdgroup/gemm op name")
        op_name = "simdgroup_mma" if op_tok.value == "simdgroup_multiply_accumulate" else op_tok.value
        self.expect("LPAREN", f"'(' starting {op_tok.value} arguments")
        args: list[Expr] = []
        while self.cur.kind not in ("RPAREN", "EOF"):
            args.append(self.parse_expr())
            if not self.match("COMMA"):
                break
        self.expect("RPAREN", f"')' closing {op_tok.value}")
        semi = self.expect("SEMI", f"';' terminating {op_tok.value} statement")
        return SimdgroupOpStmt(op=op_name, args=tuple(args), span=op_tok.span.merge(semi.span))

    def parse_range_expr(self) -> RangeExpr:
        start = self.parse_expr()
        self.expect("DOTDOT", "'..' range operator", "Use `0..N` syntax for loop ranges.")
        end = self.parse_expr()
        return RangeExpr(start=start, end=end, span=start.span.merge(end.span))

    def parse_expr(self) -> Expr:
        self._enter_depth(self.cur.span)
        try:
            return self._parse_cmp()
        finally:
            self._leave_depth()

    def _parse_cmp(self) -> Expr:
        left = self._parse_bitor()
        while self.cur.kind in ("EQEQ", "NEQ", "LT", "LTE", "GT", "GTE"):
            op_tok = self.advance()
            right = self._parse_bitor()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_bitor(self) -> Expr:
        left = self._parse_bitxor()
        while self.cur.kind == "PIPE":
            op_tok = self.advance()
            right = self._parse_bitxor()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_bitxor(self) -> Expr:
        left = self._parse_bitand()
        while self.cur.kind == "CARET":
            op_tok = self.advance()
            right = self._parse_bitand()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_bitand(self) -> Expr:
        left = self._parse_shift()
        while self.cur.kind == "AMP":
            op_tok = self.advance()
            right = self._parse_shift()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_shift(self) -> Expr:
        left = self._parse_add()
        while self.cur.kind in ("SHL", "SHR"):
            op_tok = self.advance()
            right = self._parse_add()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.cur.kind in ("PLUS", "MINUS"):
            op_tok = self.advance()
            right = self._parse_mul()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self.cur.kind in ("STAR", "SLASH", "PERCENT"):
            op_tok = self.advance()
            right = self._parse_unary()
            left = BinaryExpr(op_tok.value, left, right, left.span.merge(right.span))
        return left

    def _parse_unary(self) -> Expr:
        if self.cur.kind in ("MINUS", "BANG", "TILDE"):
            op_tok = self.advance()
            operand = self._parse_unary()
            return UnaryExpr(op_tok.value, operand, op_tok.span.merge(operand.span))
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self.cur

        if tok.kind in _REDUCE_OPS:
            return self._parse_reduce_expr()

        if tok.kind == "CAST":
            kw = self.advance()
            self.expect("LT", "'<' after 'cast'", "Use `cast<f32>(expr)` syntax.")
            target = self.parse_type_ref()
            self.expect("GT", "'>' after cast target type")
            self.expect("LPAREN", "'(' after cast<T>")
            inner = self.parse_expr()
            rp = self.expect("RPAREN", "')' closing cast expression")
            return CastExpr(target, inner, kw.span.merge(rp.span))

        if tok.kind == "INT":
            self.advance()
            return NumberLit(int(tok.value, 0), False, tok.value, tok.span)

        if tok.kind == "FLOAT":
            self.advance()
            return NumberLit(float(tok.value), True, tok.value, tok.span)

        if tok.kind == "TRUE":
            self.advance()
            return BoolLit(True, tok.span)

        if tok.kind == "FALSE":
            self.advance()
            return BoolLit(False, tok.span)

        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN", "')' closing parenthesized expression")
            return inner

        if tok.kind == "IDENT":
            if tok.value == "tile_zeros" and self.peek().kind == "LT":
                ident = self.advance()
                self.expect("LT", "'<' after 'tile_zeros'")
                dt_ref = self.parse_type_ref()
                self.expect("GT", "'>' after tile_zeros dtype")
                self.expect("LPAREN", "'(' after tile_zeros<T>")
                r_tok = self.expect("INT", "positive integer tile row count")
                self.expect("COMMA", "',' between tile_zeros rows and cols")
                c_tok = self.expect("INT", "positive integer tile col count")
                rp = self.expect("RPAREN", "')' closing tile_zeros")
                return TileZerosExpr(dt_ref, int(r_tok.value), int(c_tok.value), ident.span.merge(rp.span))
            if tok.value == "simdgroup_zeros" and self.peek().kind == "LT":
                ident = self.advance()
                self.expect("LT", "'<' after 'simdgroup_zeros'")
                dt_ref = self.parse_type_ref()
                self.expect("COMMA", "',' after simdgroup_zeros dtype")
                r_tok = self.expect("INT", "simdgroup matrix rows (8)")
                self.expect("COMMA", "',' after simdgroup_zeros rows")
                c_tok = self.expect("INT", "simdgroup matrix cols (8)")
                self.expect("GT", "'>' closing simdgroup_zeros type parameters")
                self.expect("LPAREN", "'(' after simdgroup_zeros<T, 8, 8>")
                rp = self.expect("RPAREN", "')' closing simdgroup_zeros")
                return SimdgroupZerosExpr(dt_ref, int(r_tok.value), int(c_tok.value), ident.span.merge(rp.span))
            if tok.value == "simdgroup_load" and self.peek().kind == "LT":
                ident = self.advance()
                self.expect("LT", "'<' after 'simdgroup_load'")
                dt_ref = self.parse_type_ref()
                self.expect("COMMA", "',' after simdgroup_load dtype")
                r_tok = self.expect("INT", "simdgroup matrix rows (8)")
                self.expect("COMMA", "',' after simdgroup_load rows")
                c_tok = self.expect("INT", "simdgroup matrix cols (8)")
                self.expect("GT", "'>' closing simdgroup_load type parameters")
                self.expect("LPAREN", "'(' after simdgroup_load<T, 8, 8>")
                src_e = self.parse_expr()
                self.expect("COMMA", "',' after simdgroup_load source buffer")
                row_e = self.parse_expr()
                self.expect("COMMA", "',' after simdgroup_load row offset")
                col_e = self.parse_expr()
                self.expect("COMMA", "',' after simdgroup_load col offset")
                ld_e = self.parse_expr()
                transpose = False
                if self.match("COMMA"):
                    tr_e = self.parse_expr()
                    if isinstance(tr_e, BoolLit):
                        transpose = tr_e.value
                    else:
                        self._diags.error(
                            "KLE0008",
                            "Optional 5th argument to `simdgroup_load` must be a boolean literal (`true` or `false`).",
                            tr_e.span,
                            [FixHint(summary="Pass `true` or `false` as the transpose flag.")],
                        )
                        raise _ParseAbort()
                rp = self.expect("RPAREN", "')' closing simdgroup_load")
                return SimdgroupLoadExpr(
                    dt_ref,
                    int(r_tok.value),
                    int(c_tok.value),
                    src_e,
                    row_e,
                    col_e,
                    ld_e,
                    transpose,
                    ident.span.merge(rp.span),
                )
            ident = self.advance()
            if self.match("LPAREN"):
                args: list[Expr] = []
                while self.cur.kind not in ("RPAREN", "EOF"):
                    args.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                rp = self.expect("RPAREN", "')' closing function call")
                return CallExpr(ident.value, tuple(args), ident.span.merge(rp.span))
            if self.match("LBRACKET"):
                indices = [self.parse_expr()]
                while self.match("COMMA"):
                    indices.append(self.parse_expr())
                rb = self.expect("RBRACKET", "']' closing tensor index")
                return IndexExpr(ident.value, tuple(indices), ident.span.merge(rb.span))
            return IdentExpr(ident.value, ident.span)

        self._diags.error(
            "KLE0008",
            f"Expected expression, found {tok.value!r} ({tok.kind}).",
            tok.span,
            [FixHint(summary="Provide a valid value, variable, buffer read `a[i]`, or call expression.")],
        )
        raise _ParseAbort()

    def _parse_reduce_expr(self) -> ReduceExpr:
        kw = self.advance()
        op_name = _REDUCE_OPS[kw.kind]
        acc_dtype: TypeRef | None = None
        if self.match("LT"):
            acc_dtype = self.parse_type_ref()
            self.expect("GT", "'>' after reduction accumulator type")
        self.expect("LPAREN", "'(' starting reduction domain")
        iter_tok = self.expect("IDENT", "reduction index variable")
        self.expect_contextual("in", "'in' keyword in reduction domain")
        rng = self.parse_range_expr()
        self.expect("RPAREN", "')' closing reduction domain")
        self.expect("LBRACE", "'{' opening reduction body")

        stmts: list[Stmt] = []
        while self.cur.kind == "LET":
            stmts.append(self.parse_let_stmt())
        yield_expr = self.parse_expr()
        self.match("SEMI")  # tolerate optional trailing semicolon on final yield expr
        rb = self.expect("RBRACE", "'}' closing reduction body")

        return ReduceExpr(
            op=op_name,
            acc_dtype=acc_dtype,
            iter_var=iter_tok.value,
            iter_span=iter_tok.span,
            iter_range=rng,
            body_stmts=tuple(stmts),
            yield_expr=yield_expr,
            span=kw.span.merge(rb.span),
        )


def parse_source(source: str, filename: str = "<memory>") -> tuple[KernelDecl | None, DiagnosticBag]:
    """Lex and parse kernel-lang source text, returning (ast, diagnostics)."""
    diags = DiagnosticBag()
    tokens = tokenize(source, filename, diags)
    if diags.has_errors:
        return None, diags
    parser = Parser(tokens, diags)
    ast = parser.parse_program()
    return ast, diags
