from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from unittest import mock

import pytest

from model_genome.guard import sidecar_read as sr
from model_genome.guard.sidecar_read import read_bounded_text, read_tokenizer_config


def _model(tmp_path: Path) -> Path:
    p = tmp_path / "weights.bin"
    p.write_bytes(b"\x00")
    return p


def test_absent_sidecar(tmp_path: Path) -> None:
    r = read_bounded_text(_model(tmp_path), "Modelfile")
    assert r.status == "absent"


def test_disallowed_filename(tmp_path: Path) -> None:
    assert read_bounded_text(_model(tmp_path), "other.json").status == "malformed"
    assert read_bounded_text(_model(tmp_path), "tokenizer_config.JSON").status == "malformed"


def test_ok_modelfile(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "Modelfile").write_bytes(b"FROM base\n")
    r = read_bounded_text(model, "Modelfile")
    assert r.status == "ok"
    assert r.text == "FROM base\n"


def test_empty_json_malformed(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "tokenizer_config.json").write_bytes(b"")
    assert read_bounded_text(model, "tokenizer_config.json").status == "malformed"


def test_oversized_by_metadata(tmp_path: Path) -> None:
    model = _model(tmp_path)
    path = tmp_path / "Modelfile"
    path.write_text("x", encoding="utf-8")

    real_lstat = Path.lstat

    def padded_lstat(self: Path) -> os.stat_result:
        info = real_lstat(self)
        if self == path:
            return os.stat_result(
                (
                    info.st_mode,
                    info.st_ino,
                    info.st_dev,
                    info.st_nlink,
                    getattr(info, "st_uid", 0),
                    getattr(info, "st_gid", 0),
                    16,
                    info.st_atime,
                    info.st_mtime,
                    info.st_ctime,
                )
            )
        return info

    with mock.patch.object(Path, "lstat", padded_lstat):
        r = read_bounded_text(model, "Modelfile", max_bytes=8)
    assert r.status == "too_large"


def test_oversized_by_read(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "Modelfile").write_text("123456789", encoding="utf-8")
    r = read_bounded_text(model, "Modelfile", max_bytes=8)
    assert r.status == "too_large"


def test_fifo_not_regular(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("FIFO creation not portable on Windows")
    model = _model(tmp_path)
    fifo = tmp_path / "Modelfile"
    os.mkfifo(fifo)
    r = read_bounded_text(model, "Modelfile")
    assert r.status == "not_regular"


def test_symlink_rejected(tmp_path: Path) -> None:
    if os.name != "posix":
        pytest.skip("symlink test requires POSIX")
    model = _model(tmp_path)
    real = tmp_path / "real.txt"
    real.write_text("FROM x\n", encoding="utf-8")
    (tmp_path / "Modelfile").symlink_to(real)
    assert read_bounded_text(model, "Modelfile").status == "link"


def test_windows_reparse_denied_before_open(tmp_path: Path) -> None:
    """Reparse-point detection must not call os.open (TOCTOU / mock guard)."""
    model = _model(tmp_path)
    path = tmp_path / "Modelfile"
    path.write_text("FROM x\n", encoding="utf-8")

    real_lstat = Path.lstat
    mount = stat.IO_REPARSE_TAG_MOUNT_POINT

    def reparse_lstat(self: Path) -> os.stat_result:
        info = real_lstat(self)
        if self == path:
            return os.stat_result(
                (
                    stat.S_IFREG | stat.S_IRUSR,
                    info.st_ino,
                    info.st_dev,
                    info.st_nlink,
                    getattr(info, "st_uid", 0),
                    getattr(info, "st_gid", 0),
                    info.st_size,
                    info.st_atime,
                    info.st_mtime,
                    info.st_ctime,
                ),
                {"st_reparse_tag": mount},
            )
        return info

    open_mock = mock.Mock(side_effect=AssertionError("open must not run for reparse sidecar"))
    with (
        mock.patch.object(Path, "lstat", reparse_lstat),
        mock.patch.object(sr.os, "open", open_mock),
    ):
        r = read_bounded_text(model, "Modelfile")
    assert r.status == "link"
    open_mock.assert_not_called()


def test_tokenizer_config_ok(tmp_path: Path) -> None:
    model = _model(tmp_path)
    cfg = {"chat_template": "hello"}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    r = read_tokenizer_config(model)
    assert r.status == "ok"
    assert r.parsed_json == cfg


def test_tokenizer_config_malformed_json(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text("{not json", encoding="utf-8")
    assert read_tokenizer_config(model).status == "malformed"


def test_tokenizer_config_not_object(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text("[1,2]", encoding="utf-8")
    assert read_tokenizer_config(model).status == "malformed"


def test_invalid_utf8_bytes(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "Modelfile").write_bytes(b"\xff\xfe")
    assert read_bounded_text(model, "Modelfile").status == "malformed"


def test_surrogate_in_json_text(tmp_path: Path) -> None:
    model = _model(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text('{"a": "\\ud800"}', encoding="utf-8")
    r = read_tokenizer_config(model)
    assert r.status == "malformed"