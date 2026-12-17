from __future__ import annotations

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release-integrity.yml"


def test_release_integrity_workflow_canonical_build_path() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "workflow_dispatch" in text
    assert "refs/heads/master" in text
    assert "scripts/build_exe.py" in text
    assert "hatchling build -t wheel" in text
    assert "uv pip sync requirements-release.lock --python .venv-release\\Scripts\\python.exe" in text
    assert "uv pip install --python .venv-release\\Scripts\\python.exe --no-deps --no-build-isolation -e ." in text
    assert "Copy-Item dist/*.whl, dist/Model-Genome.exe, LICENSE dist/release/" in text
    assert "attest/*.whl" in text
    assert "attest/Model-Genome.exe" in text
    forbidden = (
        "H:\\CURSOR",
        "H:/CURSOR",
        "Model-Genome.ci.spec",
        "Model-Genome.spec",
        "-m pip install",
        "pyinstaller --noconfirm",
    )
    for needle in forbidden:
        assert needle not in text