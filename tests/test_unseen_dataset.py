import hashlib
from zipfile import ZipFile

import pytest

from training.unseen_dataset import PACKS, install


def test_dataset_readme_and_conflicts(tmp_path, monkeypatch):
    zpath = tmp_path / "SO101-test-training.zip"
    with ZipFile(zpath, "w") as z:
        z.writestr("README.md", "archive")
        z.writestr("data/one", "trained")
    monkeypatch.setitem(PACKS, "test", "bad")
    with pytest.raises(ValueError):
        install(tmp_path, tmp_path, "test")
    monkeypatch.setitem(PACKS, "test", hashlib.sha256(zpath.read_bytes()).hexdigest())
    readme = tmp_path / "README.md"
    readme.write_text("project")
    assert install(tmp_path, tmp_path, "test") == (1, 0)
    assert readme.read_text() == "project"
    assert install(tmp_path, tmp_path, "test") == (0, 1)
    local = tmp_path / "data/one"
    local.write_text("local")
    with pytest.raises(FileExistsError):
        install(tmp_path, tmp_path, "test")
    assert local.read_text() == "local"
