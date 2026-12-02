import pandas as pd

from evals import CSV, build_cases, grade


def test_ground_truth_matches_known_values():
    cases = build_cases(pd.read_csv(CSV))
    assert cases[0].first_of[1] == "North" and 237065.25 in cases[0].numbers
    assert cases[1].contains == ["October"]
    assert cases[2].first_of[1] == "Laptop"
    assert cases[3].numbers == [6]


def test_grade_accepts_formatting_variants():
    case = build_cases(pd.read_csv(CSV))[0]
    good = "North is top. North $237,065.25, South 230 303.85, West $201,563.94, East $188,030"
    ok, problems = grade(case, good)
    assert ok, problems


def test_grade_rejects_wrong_top_and_missing_numbers():
    case = build_cases(pd.read_csv(CSV))[0]
    ok, problems = grade(case, "West is top with $201,563.94.")
    assert not ok
    assert any("expected 'North'" in p for p in problems)
    assert any("missing number" in p for p in problems)


def test_grade_reads_winner_from_ranking_line_not_alphabetical_table():
    case = build_cases(pd.read_csv(CSV))[0]
    answer = (
        "| East | $188,030.07 |\n| North | $237,065.25 |\n| South | $230,303.85 |\n| West | $201,563.94 |\n\n"
        "**Top-performing region:** North - $237,065.25"
    )
    ok, problems = grade(case, answer)
    assert ok, problems
