"""Release configuration must use an interpreter the project supports."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _major_minor(pattern: str, text: str) -> tuple[int, int]:
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None, f"could not find {pattern!r}"
    return int(match.group(1)), int(match.group(2))


def test_readthedocs_python_meets_the_project_floor():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    floor = _major_minor(r">=\s*(\d+)\.(\d+)", project["requires-python"])
    build = (ROOT / ".readthedocs.yml").read_text(encoding="utf-8")
    configured = _major_minor(r'^\s*python:\s*"(\d+)\.(\d+)"\s*$', build)

    assert configured >= floor, (
        f".readthedocs.yml builds the documentation with Python "
        f"{configured[0]}.{configured[1]}, below the package requirement "
        f"{project['requires-python']}"
    )
