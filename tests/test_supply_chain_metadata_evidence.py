from __future__ import annotations

import struct
from pathlib import Path

from model_genome.scan.supply_chain import inspect_supply_chain
from model_genome.schema.report import SupplyChainCheckId, SupplyChainStatus
from tests.fixtures.gguf_builder import write_gguf

_F32 = b"\x00" * 4
_TENSOR = ("blk.0.attn_q.weight", [32, 1], 12, b"\x00" * 34)


def _meta_row(path: Path, *, fmt: str | None = None, safetensors_meta: dict | None = None):
    rows = {r.id: r for r in inspect_supply_chain(path, fmt=fmt, safetensors_meta=safetensors_meta)}
    return rows[SupplyChainCheckId.metadata]


def test_gguf_metadata_key_only_evidence(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(
        path,
        metadata={"general.architecture": "test", "hook.download_exec": "inert marker"},
        tensors=[_TENSOR],
    )
    row = _meta_row(path)
    assert row.status == SupplyChainStatus.flagged
    assert row.evidence == ["gguf:metadata rule=metadata_key"]
    assert "download_exec" not in "".join(row.evidence)
    assert "inert" not in "".join(row.evidence)


def test_gguf_metadata_url_only_evidence(tmp_path: Path) -> None:
    secret = "https://lab.invalid/payload-reference"
    path = tmp_path / "m.gguf"
    write_gguf(
        path,
        metadata={"general.architecture": "test", "catalog.note": secret},
        tensors=[_TENSOR],
    )
    row = _meta_row(path)
    assert row.status == SupplyChainStatus.flagged
    assert row.evidence == ["gguf:metadata rule=metadata_url"]
    assert secret not in row.evidence


def test_gguf_metadata_key_and_url_both_tokens(tmp_path: Path) -> None:
    secret = "https://lab.invalid/combined"
    path = tmp_path / "m.gguf"
    write_gguf(
        path,
        metadata={"general.architecture": "test", "layer.payload_url": secret},
        tensors=[_TENSOR],
    )
    row = _meta_row(path)
    assert row.status == SupplyChainStatus.flagged
    assert row.evidence == [
        "gguf:metadata rule=metadata_url",
        "gguf:metadata rule=metadata_key",
    ]
    assert secret not in row.evidence
    assert "metadata_risk" not in row.evidence


def test_gguf_shard_metadata_risk_aggregated(tmp_path: Path) -> None:
    a = tmp_path / "m-00001-of-00002.gguf"
    b = tmp_path / "m-00002-of-00002.gguf"
    write_gguf(a, metadata={"general.architecture": "test"}, tensors=[_TENSOR])
    write_gguf(
        b,
        metadata={"general.architecture": "test", "model.remote_shell": "shard two"},
        tensors=[("blk.0.attn_v.weight", [32, 1], 12, b"\x00" * 34)],
    )
    row = _meta_row(a)
    assert row.status == SupplyChainStatus.flagged
    assert row.evidence == ["gguf:metadata rule=metadata_key"]


def test_safetensors_metadata_key_prefix(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    path.write_bytes(struct.pack("<Q", len(header)) + header + _F32)
    meta = {"general.architecture": "test", "hook.jailbreak_hook": "n/a"}
    row = _meta_row(path, fmt="safetensors", safetensors_meta=meta)
    assert row.status == SupplyChainStatus.flagged
    assert row.evidence == ["safetensors:metadata rule=metadata_key"]
    assert "jailbreak_hook" not in "".join(row.evidence)


def test_safe_general_url_stays_clear(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "general.url": "https://example.invalid/catalog",
        },
        tensors=[_TENSOR],
    )
    row = _meta_row(path)
    assert row.status == SupplyChainStatus.clear
    assert row.evidence == []