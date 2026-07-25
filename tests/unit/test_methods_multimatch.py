"""MultiMatch 핵심 수식과 Query SSL seam 연결 검증."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from methods.ssl.algorithms.multimatch.artifact import (
    load_multimatch_mlp_heads_artifact,
    save_multimatch_mlp_heads_artifact,
)
from methods.ssl.algorithms.multimatch.heads import MultiMatchMlpHeads
from methods.ssl.algorithms.multimatch.multimatch import (
    MultiMatchAlgorithm,
    build_multimatch_algorithm,
)
from methods.ssl.registry import (
    build_query_ssl_algorithm,
    resolve_query_ssl_algorithm_descriptor,
)


class _FeatureClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier: nn.Module = nn.Linear(2, 2, bias=False)
        self.dropout = nn.Identity()
        with torch.no_grad():
            assert isinstance(self.classifier, nn.Linear)
            self.classifier.weight.copy_(torch.eye(2))

    def extract_pooled_features(self, *, input_ids, attention_mask):
        del attention_mask
        return input_ids.float()

    def forward(self, *, input_ids, attention_mask):
        features = self.extract_pooled_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return self.classifier(features)


def _labeled_batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[3, 0], [0, 3]], dtype=torch.long),
        "attention_mask": torch.ones((2, 2), dtype=torch.long),
        "labels": torch.tensor([0, 1], dtype=torch.long),
    }


def _unlabeled_batch() -> dict[str, torch.Tensor]:
    return {
        "weak_input_ids": torch.tensor([[3, 0], [0, 3]], dtype=torch.long),
        "weak_attention_mask": torch.ones((2, 2), dtype=torch.long),
        "strong_input_ids": torch.tensor([[2, 0], [0, 2]], dtype=torch.long),
        "strong_attention_mask": torch.ones((2, 2), dtype=torch.long),
        "row_indices": torch.tensor([0, 1], dtype=torch.long),
    }


def test_query_ssl_algorithm_registry_builds_multimatch_algorithm() -> None:
    algorithm = build_query_ssl_algorithm(
        algorithm_name="multimatch",
        parameters={
            "ema_p": 0.999,
            "apm_smoothness": 0.997,
            "apm_percentile": 0.05,
            "disagreement_weight": 3.0,
            "lambda_u": 3.0,
        },
    )

    assert isinstance(algorithm, MultiMatchAlgorithm)
    assert algorithm.lambda_u == 3.0


def test_multimatch_descriptor_requires_usb_multiview_surface() -> None:
    descriptor = resolve_query_ssl_algorithm_descriptor("multimatch")

    assert descriptor.display_name == "MultiMatch"
    assert descriptor.required_views.view_names == ("text", "aug_0", "aug_1")
    assert descriptor.runtime_requirements.step_context_required is True


def test_multimatch_first_epoch_warms_apm_without_unsupervised_loss() -> None:
    model = _FeatureClassifier()
    algorithm = MultiMatchAlgorithm(ema_p=0.5)
    algorithm.configure_dataset(num_classes=2, unlabeled_row_count=4)
    algorithm.configure_model(model=model, device=torch.device("cpu"))

    output = algorithm.compute_step_with_context(
        model=model,
        labeled_batch=_labeled_batch(),
        unlabeled_batch=_unlabeled_batch(),
        step_context=_step_context(epoch_index=1),
    )

    assert isinstance(model.classifier, MultiMatchMlpHeads)
    assert output.loss_components["sup_loss"] > 0
    assert torch.isclose(output.loss_components["unsup_loss"], torch.tensor(0.0))
    assert torch.isclose(output.metrics["util_ratio"], torch.tensor(0.0))
    assert algorithm.apm is not None
    assert algorithm.apm[:, :2].abs().sum() > 0


def test_multimatch_uses_three_head_ensemble_and_roundtrips_apm_state() -> None:
    model = _FeatureClassifier()
    algorithm = MultiMatchAlgorithm(ema_p=0.5)
    algorithm.configure_dataset(num_classes=2, unlabeled_row_count=4)
    algorithm.configure_model(model=model, device=torch.device("cpu"))
    assert isinstance(model.classifier, MultiMatchMlpHeads)
    with torch.no_grad():
        for head in model.classifier.heads:
            first_linear = head[0]
            final_linear = head[2]
            assert isinstance(first_linear, nn.Linear)
            assert isinstance(final_linear, nn.Linear)
            first_linear.weight.copy_(torch.eye(2))
            first_linear.bias.zero_()
            final_linear.weight.copy_(torch.eye(2))
            final_linear.bias.zero_()

    algorithm.compute_step_with_context(
        model=model,
        labeled_batch=_labeled_batch(),
        unlabeled_batch=_unlabeled_batch(),
        step_context=_step_context(epoch_index=1),
    )
    algorithm.after_epoch(model=model, epoch_index=1)
    output = algorithm.compute_step_with_context(
        model=model,
        labeled_batch=_labeled_batch(),
        unlabeled_batch=_unlabeled_batch(),
        step_context=_step_context(epoch_index=2),
    )
    state = algorithm.export_state()

    assert output.metrics["util_ratio"] == 1.0
    classifier_features = torch.tensor([[1.0, 0.0]])
    assert torch.allclose(
        model(
            input_ids=torch.tensor([[1, 0]], dtype=torch.long),
            attention_mask=torch.ones((1, 2), dtype=torch.long),
        ),
        model.classifier.forward_all(classifier_features).mean(dim=0),
    )
    assert torch.allclose(
        model.classifier(classifier_features),
        F.gelu(classifier_features),
    )

    restored = MultiMatchAlgorithm(ema_p=0.5)
    restored.configure_dataset(num_classes=2, unlabeled_row_count=4)
    restored.load_state(state)

    assert restored.apm is not None
    assert algorithm.apm is not None
    assert torch.allclose(restored.apm, algorithm.apm)
    assert restored.apm_cutoff is not None
    assert algorithm.apm_cutoff is not None
    assert torch.allclose(restored.apm_cutoff, algorithm.apm_cutoff)


def test_multimatch_mlp_artifact_roundtrips_all_three_heads(tmp_path) -> None:
    classifier = MultiMatchMlpHeads(hidden_size=2, num_classes=2)
    with torch.no_grad():
        for head_index, head in enumerate(classifier.heads):
            for parameter in head.parameters():
                parameter.fill_(float(head_index + 1))
    path = tmp_path / "multimatch_mlp_heads.safetensors"

    save_multimatch_mlp_heads_artifact(
        path=path,
        classifier=classifier,
        label_schema=["anxiety", "normal"],
    )
    restored = load_multimatch_mlp_heads_artifact(path)

    features = torch.tensor([[0.25, -0.5]])
    assert restored.label_schema == ("anxiety", "normal")
    assert torch.allclose(
        restored.classifier.forward_all(features),
        classifier.forward_all(features),
    )
    assert not torch.allclose(
        restored.classifier.heads[0][0].weight,
        restored.classifier.heads[1][0].weight,
    )


def test_multimatch_no_low_keeps_negative_apm_cutoff() -> None:
    algorithm = MultiMatchAlgorithm(no_low=True)
    algorithm.configure_dataset(num_classes=2, unlabeled_row_count=2)
    assert algorithm.apm is not None
    assert algorithm.weak_labels is not None
    algorithm.apm.fill_(-0.25)
    algorithm.weak_labels.fill_(0)

    algorithm.after_epoch(model=_FeatureClassifier(), epoch_index=1)

    assert algorithm.apm_cutoff is not None
    assert torch.allclose(algorithm.apm_cutoff[:, 0], torch.full((3,), -0.25))
    assert torch.allclose(algorithm.apm_cutoff[:, 1], torch.zeros((3,)))


def test_multimatch_default_clamps_negative_apm_cutoff() -> None:
    algorithm = MultiMatchAlgorithm(no_low=False)
    algorithm.configure_dataset(num_classes=2, unlabeled_row_count=2)
    assert algorithm.apm is not None
    assert algorithm.weak_labels is not None
    algorithm.apm.fill_(-0.25)
    algorithm.weak_labels.fill_(0)

    algorithm.after_epoch(model=_FeatureClassifier(), epoch_index=1)

    assert algorithm.apm_cutoff is not None
    assert torch.allclose(algorithm.apm_cutoff, torch.zeros((3, 2)))


def test_multimatch_builder_passes_no_low_parameter() -> None:
    algorithm = build_multimatch_algorithm({"no_low": True})

    assert algorithm.no_low is True


def _step_context(*, epoch_index: int):
    from methods.ssl.base import QuerySslStepContext

    return QuerySslStepContext(
        epoch_index=epoch_index,
        step_index=1,
        global_step=epoch_index,
        total_train_steps=4,
        num_classes=2,
        device=torch.device("cpu"),
    )
