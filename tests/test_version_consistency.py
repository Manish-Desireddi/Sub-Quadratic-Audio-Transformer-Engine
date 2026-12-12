"""The release version must be identical everywhere it is written down."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _pyproject_version() -> str:
    # Regex instead of tomllib: the test must also run on Python 3.10, which has no tomllib.
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def _init_version() -> str:
    text = (ROOT / "python" / "subq_audio" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M).group(1)


def _changelog_version() -> str:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    return re.search(r"^## \[v?(\d+\.\d+\.\d+)\]", text, re.M).group(1)


def _cli_version() -> str:
    text = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
    return re.search(r"Transformer Engine v(\d+\.\d+\.\d+)", text).group(1)


def test_all_version_sources_agree():
    versions = {
        "pyproject.toml": _pyproject_version(),
        "python/subq_audio/__init__.py": _init_version(),
        "CHANGELOG.md (latest entry)": _changelog_version(),
        "src/main.cpp (CLI banner)": _cli_version(),
    }
    assert len(set(versions.values())) == 1, versions


def test_security_policy_supports_current_minor_line():
    current = _pyproject_version()
    major_minor = ".".join(current.split(".")[:2])
    policy = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"v{major_minor}.x" in policy, f"SECURITY.md does not list v{major_minor}.x"
