"""MultiMatch MLP ensemble 전용 classifier artifact."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .heads import MultiMatchMlpHeads

MULTIMATCH_MLP_HEAD_ARTIFACT_KIND = "multimatch_mlp_ensemble.v1"
MULTIMATCH_MLP_HEAD_ARTIFACT_SCHEMA_VERSION = "multimatch_mlp_head_artifact.v1"
MULTIMATCH_MLP_HEAD_ARTIFACT_INDEX_METADATA_KEY = "multimatch_mlp_head_index_json"


@dataclass(frozen=True, slots=True)
class MultiMatchMlpHeadsArtifact:
    """라벨 순서와 검증된 MultiMatch classifier ensemble."""

    label_schema: tuple[str, ...]
    classifier: MultiMatchMlpHeads


def save_multimatch_mlp_heads_artifact(
    *,
    path: Path,
    classifier: MultiMatchMlpHeads,
    label_schema: Sequence[str],
) -> None:
    """세 MLP head 전체를 safetensors와 메타데이터로 저장한다."""

    labels = _normalize_label_schema(label_schema)
    if classifier.num_classes != len(labels):
        raise ValueError(
            "MultiMatch classifier class count does not match label schema."
        )
    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in classifier.state_dict().items()
    }
    metadata = {
        MULTIMATCH_MLP_HEAD_ARTIFACT_INDEX_METADATA_KEY: json.dumps(
            {
                "schema_version": MULTIMATCH_MLP_HEAD_ARTIFACT_SCHEMA_VERSION,
                "artifact_kind": MULTIMATCH_MLP_HEAD_ARTIFACT_KIND,
                "label_schema": list(labels),
                "hidden_size": classifier.hidden_size,
                "num_classes": classifier.num_classes,
                "num_heads": classifier.num_heads,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, path, metadata=metadata)


def load_multimatch_mlp_heads_artifact(
    path: str | Path,
) -> MultiMatchMlpHeadsArtifact:
    """전용 artifact를 검증하고 독립 MLP head ensemble로 복원한다."""

    artifact_path = Path(path)
    with safe_open(artifact_path, framework="pt", device="cpu") as artifact:
        metadata = dict(artifact.metadata() or {})
    index = _load_index(metadata)
    if index.get("schema_version") != MULTIMATCH_MLP_HEAD_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Unsupported MultiMatch MLP artifact schema_version.")
    if index.get("artifact_kind") != MULTIMATCH_MLP_HEAD_ARTIFACT_KIND:
        raise ValueError("Artifact is not a MultiMatch MLP ensemble.")
    labels = _normalize_label_schema(index.get("label_schema", ()))
    hidden_size = _require_positive_int(index.get("hidden_size"), "hidden_size")
    num_classes = _require_positive_int(index.get("num_classes"), "num_classes")
    num_heads = _require_positive_int(index.get("num_heads"), "num_heads")
    if num_classes != len(labels):
        raise ValueError("MultiMatch artifact class count does not match label schema.")
    classifier = MultiMatchMlpHeads(
        hidden_size=hidden_size,
        num_classes=num_classes,
        num_heads=num_heads,
    )
    classifier.load_state_dict(dict(load_file(artifact_path, device="cpu")))
    return MultiMatchMlpHeadsArtifact(
        label_schema=labels,
        classifier=classifier,
    )


def _load_index(metadata: dict[str, str]) -> dict[str, object]:
    raw_index = metadata.get(MULTIMATCH_MLP_HEAD_ARTIFACT_INDEX_METADATA_KEY)
    if raw_index is None:
        raise ValueError("MultiMatch MLP artifact metadata index is missing.")
    try:
        index = json.loads(raw_index)
    except json.JSONDecodeError as exc:
        raise ValueError("MultiMatch MLP artifact metadata index is invalid.") from exc
    if not isinstance(index, dict):
        raise ValueError("MultiMatch MLP artifact metadata index must be an object.")
    return index


def _normalize_label_schema(raw_labels: object) -> tuple[str, ...]:
    if not isinstance(raw_labels, Sequence) or isinstance(raw_labels, str):
        raise ValueError("MultiMatch artifact label_schema must be a sequence.")
    labels = tuple(str(label).strip() for label in raw_labels)
    if not labels or any(not label for label in labels):
        raise ValueError("MultiMatch artifact label_schema must not contain blanks.")
    if len(set(labels)) != len(labels):
        raise ValueError("MultiMatch artifact label_schema must be unique.")
    return labels


def _require_positive_int(value: object, field_name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"MultiMatch artifact {field_name} must be positive.")
    return value
