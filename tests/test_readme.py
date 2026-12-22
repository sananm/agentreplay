import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_supported_versions_table_matches_the_pyproject_lower_bounds():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    bounds = {"Python": project["project"]["requires-python"].removeprefix(">=")}
    for spec in project["dependency-groups"]["dev"]:
        name, _, version = spec.partition(">=")
        bounds[name] = version
    table = dict(re.findall(r"^\| ([\w-]+) \| ([\d.]+) \|$", (ROOT / "README.md").read_text(), re.M))
    assert table == {name: bounds[name] for name in table} and len(table) >= 10
    assert set(bounds) - set(table) == {"vcrpy"}  # vcrpy is only the comparison test's dependency
    assert sys.version_info >= tuple(map(int, bounds["Python"].split(".")))
