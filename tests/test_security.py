from __future__ import annotations

import pickle
import struct
from pathlib import Path

import pytest

from model_genome.guard.pickle_scan import scan_pickle_bytes
from model_genome.guard.safetensors_scan import scan_safetensors_header
from model_genome.scan.pipeline import analyze_path
from tests.fixtures.gguf_builder import write_minimal_gguf


def test_pickle_malicious_global(tmp_path: Path):
    payload = pickle.dumps({"x": 1}, protocol=2)
    malicious = b"\x80\x02" + b"cos\nsystem\n."  # minimal GLOBAL pattern for scanner
    result = scan_pickle_bytes(malicious)
    assert not result.ok


def test_safetensors_header_ok(tmp_path: Path):
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    blob = struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"
    r = scan_safetensors_header(blob, len(blob))
    assert r.ok


def test_gguf_analyze_unchanged(tmp_path: Path):
    p = tmp_path / "demo.gguf"
    write_minimal_gguf(p)
    before = p.read_bytes()
    report = analyze_path(str(p))
    assert report.file_guard["unchanged"]
    assert before == p.read_bytes()


def test_chat_template_anomaly(tmp_path: Path):
    p = tmp_path / "tpl.gguf"
    write_minimal_gguf(p, include_chat_template="{% import os %}")
    report = analyze_path(str(p))
    assert report.axes.security_assessment.value == "template_anomaly"