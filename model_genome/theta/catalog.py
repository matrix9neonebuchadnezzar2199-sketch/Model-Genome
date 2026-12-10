"""Catalog of analysis-engine (Theta) models installable from Hugging Face."""
from __future__ import annotations

from dataclasses import dataclass

HF_DATASET = "weightspacelabs/theta-embeddings"


@dataclass(frozen=True, slots=True)
class ThetaModelSpec:
    variant_id: str
    title: str
    size_gb: float
    effect: str
    recommended: bool
    hf_model_repo: str

    @property
    def model_files(self) -> tuple[str, ...]:
        return (
            "model/config.json",
            "model/model.safetensors",
            "preprocessing/lape.safetensors",
            "preprocessing/lape_config.json",
            "preprocessing/lape_index.json",
        )

    @property
    def population_dataset_path(self) -> str:
        return f"{self.variant_id}/population.parquet"


THETA_CATALOG: tuple[ThetaModelSpec, ...] = (
    ThetaModelSpec(
        variant_id="theta-200M",
        title="Theta 200M（軽量）",
        size_gb=2.6,
        effect="最小 GPU/RAM で Tier 2 準備。5 万モデル近傍マップ（population）との照合基盤。",
        recommended=False,
        hf_model_repo="weightspacelabs/theta-200M",
    ),
    ThetaModelSpec(
        variant_id="theta-1B",
        title="Theta 1B（推奨）",
        size_gb=5.5,
        effect="精度と速度のバランス。Gate C2（128D 潜在近傍・系統地図）の既定バックボーン。",
        recommended=True,
        hf_model_repo="weightspacelabs/theta-1B",
    ),
    ThetaModelSpec(
        variant_id="theta-3B",
        title="Theta 3B（高精度）",
        size_gb=14.9,
        effect="最高品質の重み空間エンコード。大容量ディスクと GPU メモリが必要。",
        recommended=False,
        hf_model_repo="weightspacelabs/theta-3B",
    ),
)

_CATALOG_BY_ID = {m.variant_id: m for m in THETA_CATALOG}


def get_spec(variant_id: str) -> ThetaModelSpec:
    spec = _CATALOG_BY_ID.get(variant_id)
    if spec is None:
        raise ValueError(f"unknown theta variant: {variant_id}")
    return spec


def all_variant_ids() -> frozenset[str]:
    return frozenset(_CATALOG_BY_ID.keys())