"""Tools the CSV agent can call, plus the executor that runs them.

Every tool returns a ToolOutput. Failures come back as ToolOutput(is_error=True)
with the error message *and a hint* - that hint is what lets the model fix its
own mistakes on the next turn instead of giving up.

NOTE: run_pandas / create_chart execute model-written Python. The AST checks
below block imports, dunder access and file/eval builtins, which is enough for
a local demo on your own CSVs. It is NOT a security sandbox - don't expose this
app to untrusted users without running the code in an isolated process.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import difflib
import io
import math
import re
import warnings
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_OUTPUT_CHARS = 4000

# --------------------------------------------------------------------------- #
# Tool schemas (sent to Claude)
# --------------------------------------------------------------------------- #

_REASON = {
    "type": "string",
    "description": "One short sentence, shown to the user, on what this step does and why.",
}

TOOL_SCHEMAS = [
    {
        "name": "get_schema",
        "description": (
            "Inspect the loaded CSV: row/column counts, exact column names, dtypes, "
            "null counts, and sample rows. Call this first so column names and types "
            "in your code are exact."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reason": _REASON},
            "required": ["reason"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "run_pandas",
        "description": (
            "Run Python against the DataFrame `df` to compute an exact answer. "
            "`pd` and `np` are already available; no other imports. Each call gets a "
            "fresh copy of the original `df`, so redo any cleaning you need in the "
            "same call. The value of the last expression (or a variable named "
            "`result`) is returned, along with anything printed. If it returns an "
            "error, read the message and hint, fix the code, and call again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": _REASON,
                "code": {"type": "string", "description": "Python code using df, pd, np."},
            },
            "required": ["reason", "code"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "create_chart",
        "description": (
            "Draw a chart with matplotlib. A figure and axes already exist as `fig` "
            "and `ax`; draw on `ax` (e.g. `ax.bar(...)` or `series.plot(ax=ax)`). "
            "`df`, `pd`, `np`, `plt` are already available; no other imports. Do not "
            "call plt.show() or savefig - the chart is captured automatically. "
            "Clean or aggregate the data in the same call."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": _REASON,
                "title": {"type": "string", "description": "Chart title."},
                "code": {"type": "string", "description": "Python code that draws on `ax`."},
            },
            "required": ["reason", "title", "code"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class Chart:
    title: str
    png: bytes


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False
    chart: Chart | None = None
    error_type: str | None = None  # e.g. "KeyError", for the UI


class ToolError(Exception):
    """Raised for errors we detect ourselves (blocked code, empty results...)."""

    def __init__(self, message: str, kind: str = "GuardrailError"):
        super().__init__(message)
        self.kind = kind


# --------------------------------------------------------------------------- #
# Code safety checks
# --------------------------------------------------------------------------- #

_BLOCKED_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
}
_BLOCKED_ATTRS = {"to_csv", "to_pickle", "to_parquet", "to_excel", "to_sql", "savefig", "show"}
_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs all any bool dict enumerate filter float format int isinstance len list "
        "map max min print range repr reversed round set slice sorted str sum tuple "
        "type zip ValueError TypeError KeyError Exception True False None"
    ).split()
}


# Imports of these are harmless: they're dropped and the name is bound for the code.
_ALLOWED_IMPORTS = {"pandas": pd, "numpy": np, "math": math, "matplotlib.pyplot": plt}


def check_code(code: str) -> tuple[ast.Module, dict]:
    """Parse and vet model-written code. Returns the tree (allowed imports removed)
    and the names those imports should bind, e.g. {"pd": pandas}."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # e.g. "\$" in model-written regexes
            tree = ast.parse(code)
    except SyntaxError as e:
        raise ToolError(f"SyntaxError on line {e.lineno}: {e.msg}") from None

    bindings: dict = {}
    kept = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import) and all(a.name in _ALLOWED_IMPORTS for a in stmt.names):
            for a in stmt.names:
                if a.asname:
                    bindings[a.asname] = _ALLOWED_IMPORTS[a.name]
                elif "." not in a.name:
                    bindings[a.name] = _ALLOWED_IMPORTS[a.name]
            continue
        kept.append(stmt)
    tree.body = kept

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ToolError(
                "Only pandas, numpy, math and matplotlib.pyplot can be imported, and `pd`, `np` "
                "(and `plt` for charts) are already available."
            )
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _BLOCKED_ATTRS):
            raise ToolError(f"Access to `.{node.attr}` is not allowed here.")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in _BLOCKED_CALLS):
            raise ToolError(f"`{node.id}` is not allowed here.")
    return tree, bindings


# --------------------------------------------------------------------------- #
# Hints: turn a raw exception into something the model can act on
# --------------------------------------------------------------------------- #


def _is_text(s: pd.Series) -> bool:
    # pandas 3 stores text as the "str" dtype, older pandas as object.
    return pd.api.types.is_string_dtype(s) or s.dtype == object


def _hint_for(exc: Exception, df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    msg = str(exc)

    missing = None
    if isinstance(exc, KeyError):
        missing = str(exc.args[0]) if exc.args else None
    elif isinstance(exc, AttributeError):
        m = re.search(r"has no attribute '([^']+)'", msg)
        if m and "DataFrame" in msg:
            missing = m.group(1)
    if missing is not None:
        close = difflib.get_close_matches(missing, cols, n=3, cutoff=0.4)
        if not close:
            close = [c for c in cols if missing.lower().strip() in c.lower()]
        suggestion = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        return f"Column {missing!r} does not exist.{suggestion} Exact columns: {cols}"

    if isinstance(exc, TypeError) and ("str" in msg or "object" in msg):
        obj_cols = [c for c in cols if _is_text(df[c])]
        return (
            "This looks like a type problem: some columns are stored as text. "
            f"Text columns: {obj_cols}. Clean them first, e.g. "
            "pd.to_numeric(df[col].astype(str).str.replace(r'[$,%]', '', regex=True), errors='coerce') "
            "or pd.to_datetime(df[col], errors='coerce')."
        )
    if isinstance(exc, NameError):
        return (
            "Each tool call starts fresh with only df, pd, np (and fig, ax, plt for charts). "
            "Variables from earlier calls don't exist - recompute them in this call."
        )
    if "Can only use .dt accessor" in msg or "DatetimeIndex" in msg:
        return "The column is not a datetime yet. Convert it with pd.to_datetime(df[col], errors='coerce') first."
    return "Check column names and dtypes with get_schema, then fix the code."


def _validate_result(value) -> None:
    """Catch answers that ran without error but are obviously wrong."""
    if isinstance(value, (pd.DataFrame, pd.Series)) and value.empty:
        raise ToolError(
            "The result is empty. A filter probably matched nothing - check exact "
            "category values (case, spaces) with df[col].unique()."
        )
    if isinstance(value, pd.Series) and len(value) and value.isna().all():
        raise ToolError("Every value in the result is NaN. The column is probably text or the wrong type - clean it first.")
    if isinstance(value, float) and np.isnan(value):
        raise ToolError("The result is NaN. The column is probably text, empty after filtering, or the wrong type.")


# Code that is deliberately looking at raw category values is not flagged.
_INSPECTION_CALLS = re.compile(r"\.(unique|value_counts|nunique|drop_duplicates)\(")


def _near_duplicates(labels) -> list[list[str]]:
    """Groups of distinct labels that are the same after trimming and lowercasing,
    e.g. ['North', ' north', 'NORTH ']."""
    groups: dict[str, set[str]] = {}
    for v in pd.unique(pd.Series(list(labels), dtype=object)):
        if isinstance(v, str):
            key = re.sub(r"\s+", " ", v).strip().lower()
            if key:
                groups.setdefault(key, set()).add(v)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def _duplicate_error(dupes: list[list[str]], where: str) -> ToolError:
    shown = "; ".join(" / ".join(repr(v) for v in g) for g in dupes[:4])
    return ToolError(
        f"The {where} has categories that look like duplicates: {shown}. "
        "They differ only by case or spaces, so they were counted as separate groups and "
        "the totals are split. Normalise first, e.g. df[col].str.strip().str.title(), "
        "then group again.",
        kind="DuplicateCategories",
    )


def _check_categories(value, code: str) -> None:
    """Flag grouped results whose keys are messy duplicates of each other."""
    if _INSPECTION_CALLS.search(code):
        return
    if isinstance(value, (tuple, list)) and len(value) <= 10:  # e.g. (totals, top_region)
        for v in value:
            _check_categories(v, code)
        return
    if isinstance(value, dict) and len(value) <= 10:
        for v in value.values():
            _check_categories(v, code)
        return
    if not isinstance(value, (pd.Series, pd.DataFrame)):
        return
    index = value.index
    levels = [index.get_level_values(i) for i in range(index.nlevels)]
    if isinstance(value, pd.DataFrame):
        # After .reset_index() the group keys are columns; treat a column as a key
        # only if its values are unique (raw rows repeat values and are skipped).
        levels += [value[c] for c in value.columns if _is_text(value[c]) and value[c].is_unique]
    for labels in levels:
        dupes = _near_duplicates(labels)
        if dupes:
            raise _duplicate_error(dupes, "result")


def _messy_variants(df: pd.DataFrame) -> dict[str, tuple[str, list[str]]]:
    """For text columns with near-duplicate values: raw value -> (column, all its variants)."""
    out: dict[str, tuple[str, list[str]]] = {}
    for col in df.columns:
        if not _is_text(df[col]) or df[col].nunique() > 500:
            continue
        for group in _near_duplicates(df[col].dropna()):
            for v in group:
                out[v] = (str(col), group)
    return out


def _raw_column(node: ast.AST, cols: set[str]) -> str | None:
    """`df['Region']`, `rows['Region']` or `df.Region` -> 'Region' (an un-normalised column)."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in cols:
        return node.slice.value
    if isinstance(node, ast.Attribute) and node.attr in cols:
        return node.attr
    return None


def _str_constants(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _check_partial_filters(tree: ast.Module, code: str, df: pd.DataFrame, variants: dict) -> None:
    """Catch `df[df['Region'] == 'South']` when the column also holds ' south' / 'SOUTH '.
    The code runs fine and returns a number, it's just too small - so flag it up front.
    Only comparisons against the *raw* column count: `df['Region'].str.title() == 'South'`
    is fine, and so is any other column."""
    if not variants or _INSPECTION_CALLS.search(code):
        return
    cols = {col for col, _ in variants.values()}
    hits: list[tuple[str, str]] = []  # (column, value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):  # df['Region'] == 'South'  /  'South' == df.Region
            sides = [node.left, *node.comparators]
            for a, b in zip(sides, sides[1:]):
                for raw, other in ((a, b), (b, a)):
                    col = _raw_column(raw, cols)
                    if col:
                        hits += [(col, v) for v in _str_constants(other)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            col = _raw_column(node.func.value, cols)
            if col and method in {"eq", "ne", "isin"} and node.args:  # df['Region'].isin(['South'])
                hits += [(col, v) for v in _str_constants(node.args[0])]
            elif method == "query" and node.args:  # df.query("Region == 'South'")
                for q in _str_constants(node.args[0]):
                    for c in cols:
                        for v in re.findall(rf"`?{re.escape(c)}`?\s*(?:==|!=|in)\s*\[?\s*['\"]([^'\"]+)['\"]", q):
                            hits.append((c, v))

    for col, value in hits:
        if value in variants and variants[value][0] == col:
            others = [v for v in variants[value][1] if v != value]
            missed = int(df[col].isin(others).sum())
            raise ToolError(
                f"Filtering {col!r} on the exact value {value!r} would silently miss "
                f"{', '.join(repr(v) for v in others)} ({missed} rows). Normalise first, e.g. "
                f"df[{col!r}].str.strip().str.title() == {value.strip().title()!r}.",
                kind="PartialFilter",
            )


def _format(value) -> str:
    if isinstance(value, pd.DataFrame):
        text = value.to_string(max_rows=50, max_cols=20)
    elif isinstance(value, pd.Series):
        text = value.to_string(max_rows=50)
    else:
        text = repr(value)
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {len(text)} chars total]"
    return text


# --------------------------------------------------------------------------- #
# Executor
# --------------------------------------------------------------------------- #


@dataclass
class ToolExecutor:
    df: pd.DataFrame
    charts: list[Chart] = field(default_factory=list)
    _variants: dict | None = field(default=None, repr=False)

    @property
    def variants(self) -> dict:
        if self._variants is None:
            self._variants = _messy_variants(self.df)
        return self._variants

    def execute(self, name: str, tool_input: dict) -> ToolOutput:
        handler = {
            "get_schema": self.get_schema,
            "run_pandas": self.run_pandas,
            "create_chart": self.create_chart,
        }.get(name)
        if handler is None:
            return ToolOutput(f"Unknown tool {name!r}.", is_error=True, error_type="UnknownTool")
        try:
            return handler(tool_input)
        except ToolError as e:
            return ToolOutput(f"Error: {e}", is_error=True, error_type=e.kind)
        except Exception as e:  # model-written code failed: report it, with a hint
            hint = _hint_for(e, self.df)
            return ToolOutput(
                f"{type(e).__name__}: {e}\nHint: {hint}",
                is_error=True,
                error_type=type(e).__name__,
            )

    # -- tools ------------------------------------------------------------- #

    def get_schema(self, _input: dict) -> ToolOutput:
        df = self.df
        info = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "nulls": df.isna().sum(),
                "unique": df.nunique(),
                "example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
            }
        )
        text = (
            f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
            f"Exact column names: {[str(c) for c in df.columns]}\n\n"
            f"{info.to_string()}\n\nFirst 5 rows:\n{df.head().to_string()}"
        )
        return ToolOutput(text)

    def _exec(self, code: str, extra: dict) -> tuple[object, str]:
        tree, bindings = check_code(code)
        _check_partial_filters(tree, code, self.df, self.variants)
        ns ={"__builtins__": _SAFE_BUILTINS, "df": self.df.copy(), "pd": pd, "np": np, **bindings, **extra}
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = ast.Expression(tree.body.pop().value)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            exec(compile(tree, "<agent>", "exec"), ns)
            value = eval(compile(last_expr, "<agent>", "eval"), ns) if last_expr else None
        if value is None:  # e.g. code ending in print(result)
            value = ns.get("result")
        return value, stdout.getvalue()

    def run_pandas(self, tool_input: dict) -> ToolOutput:
        value, printed = self._exec(tool_input["code"], {})
        if value is None and not printed.strip():
            raise ToolError("The code produced no output. End with an expression or assign to `result`.")
        if value is not None:
            _validate_result(value)
            _check_categories(value, tool_input["code"])
        parts = []
        if printed.strip():
            parts.append(printed.strip()[:MAX_OUTPUT_CHARS])
        already_printed = printed.strip().endswith((_format(value).strip(), str(value).strip()))
        if value is not None and not already_printed:
            parts.append(_format(value))  # skip if the code already printed it
        return ToolOutput("\n".join(parts))

    def create_chart(self, tool_input: dict) -> ToolOutput:
        title = tool_input.get("title") or "Chart"
        with plt.rc_context(_CHART_STYLE):
            fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
            try:
                self._exec(tool_input["code"], {"fig": fig, "ax": ax, "plt": plt})
                axes = fig.get_axes()
                drawn = any(a.has_data() for a in axes)
                if not drawn:
                    raise ToolError("Nothing was drawn. Plot on `ax`, e.g. data.plot(kind='bar', ax=ax).")
                # Messy categories show up as duplicate bars / legend entries.
                fig.canvas.draw()
                for a in axes:
                    texts = [t.get_text() for t in a.get_xticklabels() + a.get_yticklabels()]
                    legend = a.get_legend()
                    if legend is not None:
                        texts += [t.get_text() for t in legend.get_texts()]
                    dupes = _near_duplicates(texts)
                    if dupes:
                        raise _duplicate_error(dupes, "chart")
                if not ax.get_title():
                    ax.set_title(title, loc="left", fontweight="semibold")
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format="png")
            finally:
                plt.close(fig)
        chart = Chart(title=title, png=buf.getvalue())
        self.charts.append(chart)
        return ToolOutput(f"Chart created: {title!r}. It is shown to the user.", chart=chart)


_CHART_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 13,
    "font.size": 10,
}
