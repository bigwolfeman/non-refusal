"""CPU tests for scripts/build_paper.py: values and tables resolve from result files, and a
directive that does not resolve stops the build."""
import importlib.util
import json

import pytest

from nonrefusal.paths import ROOT

spec = importlib.util.spec_from_file_location("build_paper", ROOT / "scripts" / "build_paper.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "ROOT", tmp_path)
    (tmp_path / "r.json").write_text(json.dumps({"main": {"d": -0.1228, "arms": [{"n": 904}]}}))
    (tmp_path / "s.md").write_text("# Title\n\n## Main prediction: x\n\nσ = 1\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nafter\n| z |\n")
    return tmp_path


def test_values_and_tables_resolve(repo):
    values = {"d": {"file": "r.json", "path": "main.d", "fmt": "{:+.3f}"},
              "n": {"file": "r.json", "path": "main.arms.0.n"}}
    out = bp.build("D {{v:d}}, n {{v:n}}\n{{md:s.md#Main prediction}}\n", values)
    assert out.startswith(bp.HEADER)
    assert "D −0.123, n 904" in out
    assert "| a | b |\n|---|---|\n| 1 | 2 |" in out and "| z |" not in out


@pytest.mark.parametrize("src, match", [
    ("{{v:missing}}", "no such key"),
    ("{{v:bad}}", "not in r.json"),
    ("{{md:s.md#Nope}}", "no heading"),
])
def test_unresolved_directive_stops_the_build(repo, src, match):
    with pytest.raises(KeyError, match=match):
        bp.build(src, {"bad": {"file": "r.json", "path": "main.x"}})


def _git(repo, *args):
    import subprocess
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_pinned_commit_sources_read_from_git(repo):
    """A results-branch file is read at a pinned sha, even after the working tree changes."""
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "root")
    _git(repo, "add", "r.json", "s.md")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "results")
    sha = _git(repo, "rev-parse", "HEAD")
    (repo / "r.json").write_text(json.dumps({"main": {"d": 9.0}}))
    out = bp.build(f"{{{{v:d}}}} {{{{md:{sha}:s.md#Main}}}}", {"d": {"file": f"{sha}:r.json", "path": "main.d", "fmt": "{:.4f}"}})
    assert "−0.1228" in out and "| 1 | 2 |" in out
    with pytest.raises(KeyError, match="not in git"):
        bp.build("{{v:x}}", {"x": {"file": f"{sha}:nope.json", "path": "a"}})
    with pytest.raises(KeyError, match="pin a full"):
        bp.build("{{v:x}}", {"x": {"file": "main:r.json", "path": "a"}})


def test_table_heading_matches_heading_lines_only(repo):
    """A prose line that starts with the heading text is not the heading."""
    (repo / "a.md").write_text("Main prediction: holds (see below)\n| prose | table |\n\n## Main prediction\n\n| real |\n|---|\n")
    out = bp.build("{{md:a.md#Main prediction}}", {})
    assert "| real |" in out and "prose" not in out
