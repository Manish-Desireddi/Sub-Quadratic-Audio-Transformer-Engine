"""Documentation, packaging metadata and CI must agree with the code they describe."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "CONTRIBUTING.md", "Architecture.md", "SECURITY.md", "CHANGELOG.md", "docs/adr/README.md"]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _tests_workflow() -> str:
    return _read(".github/workflows/tests.yml")


def test_markdown_code_fences_are_balanced():
    for rel in DOCS:
        fences = [ln for ln in _read(rel).splitlines() if ln.lstrip().startswith("```")]
        assert len(fences) % 2 == 0, f"{rel}: unbalanced code fences"


def test_docs_contain_no_control_characters():
    # Catches escape-sequence damage, e.g. a Windows path whose backslash-a became a bell.
    allowed = {chr(10), chr(13), chr(9)}
    for rel in DOCS:
        bad = [c for c in _read(rel) if ord(c) < 32 and c not in allowed]
        assert not bad, f"{rel}: control characters {bad!r}"


def test_no_malformed_single_backtick_fence():
    for rel in DOCS:
        for n, ln in enumerate(_read(rel).splitlines(), 1):
            assert not re.match(r"^`[a-z]+\s*$", ln), f"{rel}:{n}: single-backtick fence {ln!r}"


def test_relative_links_resolve():
    link = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
    for rel in DOCS:
        base = (ROOT / rel).parent
        for target in link.findall(_read(rel)):
            if re.match(r"^[a-z]+:", target):
                continue
            assert (base / target).exists(), f"{rel}: broken link {target}"


def test_adr_index_lists_every_record():
    index = _read("docs/adr/README.md")
    for adr in sorted((ROOT / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md")):
        assert adr.name in index, f"{adr.name} missing from docs/adr/README.md"


def test_docs_do_not_claim_a_metal_backend():
    # No Metal code exists; Apple Silicon runs the portable CPU path.
    for rel in ("README.md", "Architecture.md"):
        text = _read(rel).replace("There is no Metal backend", "")
        assert "metal" not in text.lower(), f"{rel} claims a Metal backend"


def test_docs_do_not_claim_constant_memory_independent_of_chunk_length():
    # Arena use is linear in the chunk length (4 buffers of B*T*D floats); the state is what is O(1).
    for rel in ("README.md", "Architecture.md"):
        text = _read(rel)
        assert "regardless of context" not in text, rel
        assert "Hardware.h" not in text, f"{rel} names a header that does not exist"


def test_documented_cmake_minimum_matches_cmakelists():
    declared = re.search(r"cmake_minimum_required\(VERSION ([\d.]+)\)", _read("CMakeLists.txt")).group(1)
    assert f"CMake** `>= {declared}`" in _read("CONTRIBUTING.md")
    assert ">= 3.5.0" not in _read("README.md")


def test_contributing_does_not_promise_ci_formatting_gate_without_one():
    has_config = (ROOT / ".clang-format").exists() and (ROOT / "ruff.toml").exists()
    has_job = "clang-format" in _tests_workflow() or "ruff" in _tests_workflow()
    if not (has_config and has_job):
        assert "rejected by CI" not in _read("CONTRIBUTING.md")


def test_contributing_header_glob_matches_real_files():
    text = _read("CONTRIBUTING.md")
    assert "include/*.h " not in text and "include/*.h\n" not in text
    assert list((ROOT / "include").glob("*.hpp"))


def test_workflow_paths_exist():
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = wf.read_text(encoding="utf-8")
        for path in re.findall(r"--ignore=(\S+)", text) + re.findall(r"python (tests/\S+\.py)", text):
            assert (ROOT / path).exists(), f"{wf.name}: {path} does not exist"


def test_wheels_build_on_the_default_branch():
    text = _read(".github/workflows/wheels.yml")
    assert "master" in text, "default branch is master"


def test_workflows_declare_least_privilege_and_timeouts():
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = wf.read_text(encoding="utf-8")
        assert re.search(r"^permissions:", text, re.M), f"{wf.name}: no top-level permissions"
        jobs = re.findall(r"^  \w[\w-]*:\n(?:    .*\n|\n)+", text.split("\njobs:\n", 1)[1], re.M)
        for job in jobs:
            assert "timeout-minutes:" in job, f"{wf.name}: job without timeout-minutes"


def test_ci_python_versions_cover_declared_classifiers():
    pyproject = _read("pyproject.toml")
    declared = set(re.findall(r'"Programming Language :: Python :: (3\.\d+)"', pyproject))
    minimum = re.search(r'requires-python\s*=\s*">=(3\.\d+)"', pyproject).group(1)
    assert minimum in declared
    ci = _tests_workflow()
    assert minimum in ci, f"CI does not run Python {minimum}"
    assert max(declared, key=lambda v: int(v.split(".")[1])) in ci, "CI does not run the newest declared Python"


def test_ci_installs_from_pyproject_extras():
    assert '.[test]' in _tests_workflow()
    assert re.search(r"^test\s*=", _read("pyproject.toml"), re.M)


def test_no_dead_setup_py_or_stale_release_draft():
    assert not (ROOT / "setup.py").exists(), "setup.py is unused with scikit-build-core"
    assert not (ROOT / "UPDATE_DRAFT.md").exists(), "release notes live in CHANGELOG.md"


def test_gitignore_does_not_ignore_itself():
    assert ".gitignore" not in [ln.strip() for ln in _read(".gitignore").splitlines()]


def test_changelog_has_an_unreleased_section_for_this_work():
    assert re.search(r"^## \[Unreleased\]", _read("CHANGELOG.md"), re.M)


def test_tests_do_not_import_tomllib_on_a_supported_python():
    minimum = re.search(r'requires-python\s*=\s*">=3\.(\d+)"', _read("pyproject.toml")).group(1)
    if int(minimum) < 11:
        for path in (ROOT / "tests").rglob("*.py"):
            if path.name == Path(__file__).name:
                continue
            assert not re.search(r"^import tomllib", path.read_text(encoding="utf-8"), re.M), path


def test_download_helper_fails_loudly():
    text = _read("tests/download_audio.py")
    assert "sys.exit(1)" in text or "raise" in text


def test_sdist_never_ships_compiled_binaries():
    # A local in-tree build leaves _C.*.pyd/.so in python/subq_audio; an sdist must not carry it.
    pyproject = _read("pyproject.toml")
    assert '"**/*.pyd"' in pyproject and '"**/*.so"' in pyproject
    assert "sdist.include" not in pyproject, "sdist.include overrides .gitignore and shipped the .pyd"


def test_pull_request_template_and_codeowners_exist():
    template = _read(".github/PULL_REQUEST_TEMPLATE.md")
    assert "Evidence" in template and "CI is green" in template
    assert _read(".github/CODEOWNERS").strip().splitlines()[-1].startswith("* @")


def test_contributing_documents_the_pull_request_policy():
    text = _read("CONTRIBUTING.md")
    assert "protected" in text and "pull request" in text.lower()


def test_research_claims_are_marked_proven_measured_or_open():
    text = _read("docs/research/README.md")
    for claim in ("H1", "H2", "H3", "H4", "H5", "H6"):
        row = next(ln for ln in text.splitlines() if ln.startswith(f"| {claim} "))
        assert any(tag in row for tag in ("proven by test", "measured", "**open**")), row
