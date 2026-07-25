"""Query-domain PEFT SSL 모델 산출물 exporter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from methods.adaptation.text_encoder_classifier.classifier_head_tensor_artifact import (
    save_classifier_head_state_tensor_artifact,
)
from methods.ssl.algorithms.multimatch.artifact import (
    MULTIMATCH_MLP_HEAD_ARTIFACT_KIND,
    save_multimatch_mlp_heads_artifact,
)
from methods.ssl.algorithms.multimatch.heads import MultiMatchMlpHeads
from scripts.support.query_ssl_text_encoder.io.artifact_paths import (
    QueryPeftRunArtifactPaths,
)


class QueryPeftModelArtifactExporter:
    """adapter/tokenizer/classifier 파일 저장만 담당한다."""

    def export(
        self,
        *,
        model: Any,
        tokenizer: Any,
        categories: list[str],
        paths: QueryPeftRunArtifactPaths,
    ) -> "ClassifierArtifactExport":
        model.backbone.save_pretrained(paths.adapter_output_dir)
        tokenizer.save_pretrained(paths.adapter_output_dir)
        return export_classifier_artifact(
            model=model,
            categories=categories,
            classifier_output_dir=paths.classifier_output_dir,
            linear_classifier_path=paths.classifier_path,
        )


@dataclass(frozen=True, slots=True)
class ClassifierArtifactExport:
    """저장된 classifier artifact의 경로와 concrete head kind."""

    path: Path
    artifact_kind: str

    def to_manifest(self) -> dict[str, str]:
        return {"kind": self.artifact_kind, "path": str(self.path)}


def export_classifier_artifact(
    *,
    model: Any,
    categories: list[str],
    classifier_output_dir: Path,
    linear_classifier_path: Path,
) -> ClassifierArtifactExport:
    """classifier concrete type에 맞는 중앙 run artifact를 저장한다."""

    classifier = model.classifier
    if isinstance(classifier, MultiMatchMlpHeads):
        path = classifier_output_dir / "multimatch_mlp_heads.safetensors"
        save_multimatch_mlp_heads_artifact(
            path=path,
            classifier=classifier,
            label_schema=categories,
        )
        return ClassifierArtifactExport(
            path=path,
            artifact_kind=MULTIMATCH_MLP_HEAD_ARTIFACT_KIND,
        )
    save_classifier_head_artifact(
        model=model,
        categories=categories,
        classifier_path=linear_classifier_path,
    )
    return ClassifierArtifactExport(
        path=linear_classifier_path,
        artifact_kind="linear_classifier_head.v1",
    )


def save_classifier_head_artifact(
    *,
    model: Any,
    categories: list[str],
    classifier_path,
) -> None:
    """linear classifier head checkpoint를 tensor artifact로 저장한다."""

    save_classifier_head_state_tensor_artifact(
        path=classifier_path,
        classifier_state_dict=model.classifier.state_dict(),
        label_schema=categories,
    )


def save_legacy_classifier_head_pt_artifact(
    *,
    model: Any,
    categories: list[str],
    classifier_path,
) -> None:
    """구버전 `.pt` classifier head bundle을 저장한다."""

    torch.save(
        {
            "classifier_state_dict": model.classifier.state_dict(),
            "categories": categories,
            "hidden_size": int(model.classifier.in_features),
        },
        classifier_path,
    )
