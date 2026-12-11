"""Regression tests for working-directory-independent file paths."""
import json
import os
from pathlib import Path

import pytest

from src.paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT


def test_project_files_resolve_from_other_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert (DATA_DIR / "cloud_dataset.csv").is_file()
    assert (OUTPUTS_DIR / "serving_bundle.pkl").is_file()
    assert (OUTPUTS_DIR / "preprocessed_data.pkl").is_file()
    from src.models import load_model
    from backend.api import load_artifacts
    from backend.database import engine

    assert hasattr(load_model(), "predict")
    model, preprocessing = load_artifacts()
    assert hasattr(model, "predict")
    assert "scaler" in preprocessing
    if not os.getenv("DATABASE_URL"):
        assert Path(engine.url.database) == PROJECT_ROOT / "anomaly_db.sqlite3"


@pytest.mark.parametrize("notebook", sorted((PROJECT_ROOT / "notebooks").glob("0*.ipynb")))
@pytest.mark.parametrize("directory", [PROJECT_ROOT, PROJECT_ROOT / "notebooks"])
def test_notebook_path_setup(monkeypatch, notebook, directory):
    monkeypatch.chdir(directory)
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{notebook.name}:{i}", "exec")
    # Execute only the filesystem setup, never the training or plotting cells.
    source = "".join(cells[1]["source"])
    end = source.index('(OUTPUTS_DIR / "results").mkdir(parents=True, exist_ok=True)')
    end += len('(OUTPUTS_DIR / "results").mkdir(parents=True, exist_ok=True)')
    namespace = {}
    exec(source[:end], namespace)
    assert namespace["PROJECT_ROOT"] == PROJECT_ROOT
    assert namespace["OUTPUTS_DIR"] == OUTPUTS_DIR
    assert Path.cwd() == directory
