"""Query-conditioned evidence from PostgreSQL's per-column statistics."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from math import isfinite

import numpy as np
import torch
from torch import nn


SUMMARY_DIM = 8
BIN_COUNT = 16
TOKEN_DIM = 4


def predicates(sql, aliases, catalog):
    """Extract supported conjunctive predicates without descending into subqueries."""
    from pglast import ast, enums, parse_sql
    from pglast.parser import ParseError

    try:
        statements = parse_sql(sql)
    except ParseError:
        return {}
    if len(statements) != 1 or not isinstance(statements[0].stmt, ast.SelectStmt):
        return {}
    query = statements[0].stmt
    found = defaultdict(list)

    def unwrap(node):
        while isinstance(node, ast.TypeCast):
            node = node.arg
        return node

    def column(node):
        node = unwrap(node)
        if not isinstance(node, ast.ColumnRef) or not all(
            isinstance(f, ast.String) for f in node.fields
        ):
            return None
        fields = [f.sval for f in node.fields]
        if len(fields) == 1:
            matches = [a for a, t in aliases.items() if fields[0] in catalog.table_columns(t)]
            return (matches[0], fields[0]) if len(matches) == 1 else None
        key = tuple(fields[-2:])
        return key if key[0] in aliases else None

    def literal(node):
        node = unwrap(node)
        if not isinstance(node, ast.A_Const) or node.isnull:
            return None
        value = node.val
        for attr in ("sval", "ival", "fval", "boolval"):
            if hasattr(value, attr):
                return str(getattr(value, attr))
        return None

    def visit(node):
        if isinstance(node, ast.BoolExpr) and node.boolop == enums.BoolExprType.AND_EXPR:
            for arg in node.args:
                visit(arg)
        if not isinstance(node, ast.A_Expr) or not node.name:
            return
        op = node.name[-1].sval
        key = column(node.lexpr)
        kind = node.kind
        if kind == enums.A_Expr_Kind.AEXPR_BETWEEN and key:
            values = tuple(literal(x) for x in node.rexpr)
            if all(x is not None for x in values):
                found[key].append(("between", values))
        elif key and op == "=" and (
            kind == enums.A_Expr_Kind.AEXPR_IN
            or (kind == enums.A_Expr_Kind.AEXPR_OP_ANY
                and isinstance(unwrap(node.rexpr), ast.A_ArrayExpr))
        ):
            # PostgreSQL can deparse IN as equality against a literal array.
            items = node.rexpr if kind == enums.A_Expr_Kind.AEXPR_IN else unwrap(node.rexpr).elements
            values = tuple(literal(x) for x in items or ())
            if values and all(x is not None for x in values):
                found[key].append(("in", values))
        elif kind == enums.A_Expr_Kind.AEXPR_OP and op in {"=", "<", "<=", ">", ">="}:
            value = literal(node.rexpr)
            if not key:
                key, value = column(node.rexpr), literal(node.lexpr)
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}[op]
            if key and value is not None:
                found[key].append((op, (value,)))

    def visit_join(node):
        if isinstance(node, ast.JoinExpr) and node.jointype == enums.JoinType.JOIN_INNER:
            visit(node.quals)
            visit_join(node.larg)
            visit_join(node.rarg)

    visit(query.whereClause)
    for node in query.fromClause or ():
        visit_join(node)
    return found


def encode_column(clauses, bounds, common_values, common_freqs, null_frac, ndv, *, numeric):
    """Return a fixed summary and mass/overlap tokens; unsupported statistics stay masked."""
    features = np.zeros(SUMMARY_DIM, dtype=np.float32)
    tokens = np.zeros((BIN_COUNT, TOKEN_DIM), dtype=np.float32)
    if not clauses:
        return features, tokens
    is_date = numeric == "date"

    def convert(value):
        if not numeric:
            return str(value)
        try:
            number = date.fromisoformat(str(value).split(" ")[0]).toordinal() if is_date else float(value)
            return number if isfinite(number) else None
        except (TypeError, ValueError):
            return None

    mcv = {
        key: float(freq) for value, freq in zip(common_values, common_freqs)
        if (key := convert(value)) is not None
    }
    hist = np.sort(np.asarray(bounds, dtype=np.float64))
    if is_date:
        hist = hist + date(1970, 1, 1).toordinal()
    nonnull = np.clip(1.0 - null_frac, 0.0, 1.0)
    rest = max(0.0, float(nonnull) - sum(mcv.values()))
    lower, upper = -np.inf, np.inf
    lower_closed = upper_closed = True
    allowed = None
    has_range = False
    for op, raw in clauses:
        values = tuple(convert(x) for x in raw)
        if any(x is None for x in values):
            continue
        if op in {"=", "in"}:
            allowed = set(values) if allowed is None else allowed.intersection(values)
        elif numeric:
            has_range = True
            if op in {">", ">=", "between"} and values[0] >= lower:
                lower_closed = (op != ">" and (values[0] > lower or lower_closed))
                lower = values[0]
            if op in {"<", "<=", "between"} and values[-1] <= upper:
                upper_closed = (op != "<" and (values[-1] < upper or upper_closed))
                upper = values[-1]
    if not has_range and allowed is None:
        return features, tokens

    def matches(value):
        return (not has_range or (
            (value > lower or lower_closed and value == lower) and
            (value < upper or upper_closed and value == upper)
        )) and (allowed is None or value in allowed)

    q_lo, q_hi = 0.0, 1.0
    masses = np.full(BIN_COUNT, 1.0 / BIN_COUNT)
    selected = np.zeros(BIN_COUNT)
    has_hist = len(hist) > 1
    if has_hist:
        # Linear interpolation between equal-depth histogram boundaries.
        def cdf(value):
            return np.interp(value, hist, np.linspace(0.0, 1.0, len(hist)))
        q_lo, q_hi = float(cdf(lower)), float(cdf(upper))
        starts = np.arange(BIN_COUNT) / BIN_COUNT
        if allowed is None:
            selected = np.maximum(0, np.minimum(starts + masses, q_hi) - np.maximum(starts, q_lo))
        else:
            for value in allowed:
                if matches(value) and value not in mcv:
                    selected[min(int(cdf(value) * BIN_COUNT), BIN_COUNT - 1)] += 1.0 / max(float(ndv) - len(mcv), 1.0)
        tokens[:, 0] = starts + masses / 2
        tokens[:, 1] = masses * rest
        tokens[:, 2] = np.minimum(selected * rest, tokens[:, 1])
        tokens[:, 3] = 1.0
    hit = sum(freq for value, freq in mcv.items() if matches(value))
    unknown_eq = sum(matches(x) and x not in mcv for x in allowed) if allowed is not None else 0
    if allowed is None:
        mass = hit + rest * max(0.0, q_hi - q_lo) if has_hist else hit
    else:
        mass = hit + rest * min(1.0, unknown_eq / max(float(ndv) - len(mcv), 1.0))
    features[:] = (q_lo, q_hi, min(mass, nonnull), hit, float(allowed is not None),
                   float(has_range), float(has_hist), 1.0)
    return features, tokens


class PredicateDistributionEncoder(nn.Module):
    """Learn which parts of the histogram matter from the selected predicate."""

    def __init__(self, width=16):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(TOKEN_DIM, width), nn.SiLU())
        self.query = nn.Linear(SUMMARY_DIM, width, bias=False)
        self.output = nn.Sequential(nn.Linear(width + SUMMARY_DIM, width), nn.SiLU())
        self.width = width

    def forward(self, summary, tokens):
        active = summary[:, -1:]
        h = self.token(tokens)
        score = (h * self.query(summary)[:, None, :]).sum(-1) / self.width**0.5
        valid = tokens[:, :, -1]
        weights = score.masked_fill(valid == 0, -1e4).softmax(dim=1) * valid
        conditioned = self.output(torch.cat((summary, (weights[:, :, None] * h).sum(1)), dim=-1))
        return conditioned * active
