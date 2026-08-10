from pathlib import Path

from src.ingestion.metadata.department import infer_department

DEPARTMENTS = ("HR", "Finance", "IT", "Sales", "Legal")


def test_infer_department_matches_case_insensitively():
    path = Path("data/hr/policies/Leave_Policy.pdf")
    assert infer_department(path, DEPARTMENTS) == "HR"


def test_infer_department_returns_none_when_absent():
    path = Path("data/misc/Random_File.pdf")
    assert infer_department(path, DEPARTMENTS) is None
