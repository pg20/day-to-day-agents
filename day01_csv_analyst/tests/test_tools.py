import pandas as pd
import pytest

from tools import ToolExecutor


@pytest.fixture
def ex():
    df = pd.DataFrame(
        {
            "Region": ["North", "South", "North", "East"],
            "Revenue ($)": ["$1,000.00", "$250.50", "$2,000.00", "$99.50"],
            "Units": [10, 3, 20, 1],
        }
    )
    return ToolExecutor(df)


def test_schema_lists_exact_columns(ex):
    out = ex.execute("get_schema", {"reason": "look"})
    assert not out.is_error
    assert "'Revenue ($)'" in out.content
    assert "4 rows x 3 columns" in out.content


def test_last_expression_is_returned(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df['Units'].sum()"})
    assert not out.is_error
    assert out.content.strip() in {"34", "np.int64(34)"}


def test_result_variable_and_print(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "print('hi')\nresult = len(df)"})
    assert "hi" in out.content and "4" in out.content


def test_exact_answer_after_cleaning(ex):
    code = (
        "rev = pd.to_numeric(df['Revenue ($)'].str.replace(r'[$,]', '', regex=True))\n"
        "rev.groupby(df['Region']).sum().round(2)"
    )
    out = ex.execute("run_pandas", {"reason": "", "code": code})
    assert not out.is_error
    assert "3000.0" in out.content


def test_wrong_column_gives_error_with_suggestion(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df['Revenue'].sum()"})
    assert out.is_error
    assert out.error_type == "KeyError"
    assert "Did you mean 'Revenue ($)'" in out.content


def test_text_numbers_give_type_hint(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df['Revenue ($)'].mean()"})
    assert out.is_error
    assert "to_numeric" in out.content


def test_empty_filter_is_flagged(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df[df['Region'] == 'north']"})
    assert out.is_error
    assert "empty" in out.content.lower()


def test_nan_result_is_flagged(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df.loc[df['Region']=='West', 'Units'].mean()"})
    assert out.is_error and "NaN" in out.content


def test_df_is_not_mutated_between_calls(ex):
    ex.execute("run_pandas", {"reason": "", "code": "df['Units'] = -1\ndf['Units'].sum()"})
    assert ex.df["Units"].sum() == 34


def test_harmless_imports_are_allowed(ex):
    code = "import pandas as pd\nimport numpy\nimport math\nmath.floor(numpy.float64(df['Units'].sum()) / 10)"
    out = ex.execute("run_pandas", {"reason": "", "code": code})
    assert not out.is_error and out.content.strip() == "3"


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import pandas, os",
        "from pandas import io",
        "import matplotlib",
        "open('/etc/passwd').read()",
        "df.__class__",
        "__import__('os')",
        "df.to_csv('x.csv')",
        "eval('1+1')",
    ],
)
def test_unsafe_code_is_blocked(ex, code):
    out = ex.execute("run_pandas", {"reason": "", "code": code})
    assert out.is_error


def test_name_error_explains_fresh_state(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "totals.sum()"})
    assert out.error_type == "NameError" and "starts fresh" in out.content


def test_syntax_error_is_reported(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df[["})
    assert out.is_error and "SyntaxError" in out.content


def test_chart_is_captured(ex):
    out = ex.execute(
        "create_chart",
        {"reason": "", "title": "Units by region", "code": "df.groupby('Region')['Units'].sum().plot(kind='bar', ax=ax)"},
    )
    assert not out.is_error
    assert out.chart is not None and out.chart.png.startswith(b"\x89PNG")
    assert len(ex.charts) == 1


def test_empty_chart_is_an_error(ex):
    out = ex.execute("create_chart", {"reason": "", "title": "x", "code": "x = 1"})
    assert out.is_error and len(ex.charts) == 0


@pytest.fixture
def messy():
    df = pd.DataFrame(
        {
            "Region": ["North", " north", "NORTH ", "South", "South", "south"],
            "Sales": [10, 20, 30, 1, 2, 3],
        }
    )
    return ToolExecutor(df)


def test_text_type_hint_names_the_text_column(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "df['Revenue ($)'].mean()"})
    assert "Revenue ($)" in out.content.split("Hint:")[1]


def test_grouping_on_messy_categories_is_flagged(messy):
    out = messy.execute("run_pandas", {"reason": "", "code": "df.groupby('Region')['Sales'].sum()"})
    assert out.is_error and out.error_type == "DuplicateCategories"
    assert "' north'" in out.content and "str.strip().str.title()" in out.content


def test_flagged_when_code_ends_with_print(messy):
    code = "result = df.groupby('Region')['Sales'].sum()\nprint(result)"
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert out.error_type == "DuplicateCategories"


def test_printed_result_is_not_repeated(ex):
    out = ex.execute("run_pandas", {"reason": "", "code": "result = df['Units'].sum()\nprint(result)"})
    assert out.content.strip() == "34"


def test_flagged_inside_a_tuple(messy):
    code = "t = df.groupby('Region')['Sales'].sum()\n(t, t.idxmax())"
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert out.error_type == "DuplicateCategories"


def test_flagged_after_reset_index_too(messy):
    code = "df.groupby('Region', as_index=False)['Sales'].sum()"
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert out.error_type == "DuplicateCategories"


def test_clean_grouping_passes(messy):
    code = "df.groupby(df['Region'].str.strip().str.title())['Sales'].sum()"
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert not out.is_error and "60" in out.content


@pytest.mark.parametrize("code", ["df['Region'].value_counts()", "df['Region'].unique()", "df.head()"])
def test_inspecting_raw_values_is_not_flagged(messy, code):
    assert not messy.execute("run_pandas", {"reason": "", "code": code}).is_error


def test_filter_on_messy_value_is_flagged(messy):
    out = messy.execute("run_pandas", {"reason": "", "code": "df[df['Region'] == 'South']['Sales'].sum()"})
    assert out.is_error and out.error_type == "PartialFilter"
    assert "'south'" in out.content and "(1 rows)" in out.content


def test_filter_after_normalising_passes(messy):
    code = "df[df['Region'].str.strip().str.title() == 'South']['Sales'].sum()"
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert not out.is_error and out.content.strip() in {"6", "np.int64(6)"}


@pytest.mark.parametrize(
    "code",
    [
        # normalising a *different* column must not hide the problem (the eval bug)
        "names = df['Region'].astype(str).str.strip()\ndf[df['Region'] == 'South']['Sales'].sum()",
        "df[df.Region == 'South']['Sales'].sum()",
        "df[df['Region'].isin(['South'])]['Sales'].sum()",
        "df[df['Region'].eq('South')]['Sales'].sum()",
        "df.query(\"Region == 'South'\")['Sales'].sum()",
    ],
)
def test_partial_filter_variants_are_flagged(messy, code):
    out = messy.execute("run_pandas", {"reason": "", "code": code})
    assert out.error_type == "PartialFilter", out.content


def test_normalised_alias_is_not_flagged(messy):
    code = "reg = df['Region'].str.strip().str.title()\ndf[reg == 'South']['Sales'].sum()"
    assert not messy.execute("run_pandas", {"reason": "", "code": code}).is_error


def test_filter_on_clean_column_is_not_flagged():
    ex = ToolExecutor(pd.DataFrame({"Channel": ["Online", "Retail", "Online"], "Sales": [1, 2, 3]}))
    out = ex.execute("run_pandas", {"reason": "", "code": "df[df['Channel'] == 'Online']['Sales'].sum()"})
    assert not out.is_error


def test_partial_filter_in_chart_is_flagged(messy):
    code = "df[df['Region'] == 'North'].plot(kind='bar', x='Region', y='Sales', ax=ax)"
    out = messy.execute("create_chart", {"reason": "", "title": "x", "code": code})
    assert out.error_type == "PartialFilter"


def test_chart_with_duplicate_bars_is_flagged(messy):
    out = messy.execute(
        "create_chart",
        {"reason": "", "title": "Sales", "code": "df.groupby('Region')['Sales'].sum().plot(kind='bar', ax=ax)"},
    )
    assert out.error_type == "DuplicateCategories" and not messy.charts


def test_self_correction_counted_for_duplicate_fix(messy):
    from types import SimpleNamespace

    from agent import DataAgent

    def r(*blocks, stop="tool_use"):
        return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=None)

    def call(i, code):
        return SimpleNamespace(type="tool_use", id=i, name="run_pandas", input={"reason": "", "code": code})

    script = [
        r(call("1", "df.groupby('Region')['Sales'].sum()")),
        r(call("2", "df.groupby(df['Region'].str.strip().str.title())['Sales'].sum()")),
        r(SimpleNamespace(type="text", text="North 60, South 6."), stop="end_turn"),
    ]
    create = lambda **kw: script.pop(0)  # noqa: E731
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    res = DataAgent(messy.df, client=client, provider="ollama").run("sales by region?")
    fix = next(e for e in res.events if e.kind == "self_correction")
    assert res.self_corrections == 1 and fix.data["fixed_error"] == "DuplicateCategories"


def test_unknown_tool(ex):
    assert ex.execute("drop_table", {}).is_error
