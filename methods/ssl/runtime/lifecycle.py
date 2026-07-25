"""Query SSL trainer lifecycle dispatch helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch import device as TorchDevice

from methods.ssl.base import (
    QuerySslAlgorithm,
    QuerySslStepContext,
    QuerySslStepResult,
    TextBatchClassifier,
)


def configure_query_ssl_algorithm_training(
    algorithm: QuerySslAlgorithm,
    *,
    num_train_iter: int,
) -> None:
    """algorithm이 필요로 할 때만 전체 train iteration 수를 전달한다."""

    if num_train_iter <= 0:
        raise ValueError("num_train_iter must be positive.")
    configure_training = getattr(algorithm, "configure_training", None)
    if callable(configure_training):
        configure_training(num_train_iter=num_train_iter)


def configure_query_ssl_algorithm_batching(
    algorithm: QuerySslAlgorithm,
    *,
    labeled_batch_size: int,
    unlabeled_batch_size: int,
) -> None:
    """algorithm이 필요로 할 때만 labeled/unlabeled batch 크기를 전달한다."""

    if labeled_batch_size < 0:
        raise ValueError("labeled_batch_size must not be negative.")
    if unlabeled_batch_size <= 0:
        raise ValueError("unlabeled_batch_size must be positive.")
    configure_batching = getattr(algorithm, "configure_batching", None)
    if callable(configure_batching):
        configure_batching(
            labeled_batch_size=labeled_batch_size,
            unlabeled_batch_size=unlabeled_batch_size,
        )


def configure_query_ssl_algorithm_dataset(
    algorithm: QuerySslAlgorithm,
    *,
    num_classes: int,
    unlabeled_row_count: int,
) -> None:
    """algorithm이 필요로 할 때만 dataset-level state 크기를 전달한다."""

    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")
    if unlabeled_row_count <= 0:
        raise ValueError("unlabeled_row_count must be positive.")
    configure_dataset = getattr(algorithm, "configure_dataset", None)
    if callable(configure_dataset):
        configure_dataset(
            num_classes=num_classes,
            unlabeled_row_count=unlabeled_row_count,
        )


def configure_query_ssl_algorithm_labeled_dataset(
    algorithm: QuerySslAlgorithm,
    *,
    labeled_row_count: int,
) -> None:
    """algorithm이 필요로 할 때만 labeled dataset row 수를 전달한다."""

    if labeled_row_count < 0:
        raise ValueError("labeled_row_count must not be negative.")
    configure_labeled_dataset = getattr(algorithm, "configure_labeled_dataset", None)
    if callable(configure_labeled_dataset):
        configure_labeled_dataset(labeled_row_count=labeled_row_count)


def configure_query_ssl_algorithm_labeled_distribution(
    algorithm: QuerySslAlgorithm,
    *,
    class_distribution: Tensor,
) -> None:
    """algorithm이 필요로 할 때만 labeled class distribution을 전달한다."""

    if class_distribution.ndim != 1:
        raise ValueError("class_distribution must be a 1D tensor.")
    if class_distribution.numel() <= 0:
        raise ValueError("class_distribution must not be empty.")
    if torch.any(class_distribution < 0):
        raise ValueError("class_distribution must not contain negative values.")
    if float(class_distribution.sum().item()) <= 0:
        raise ValueError("class_distribution must have positive mass.")
    configure_labeled_distribution = getattr(
        algorithm,
        "configure_labeled_distribution",
        None,
    )
    if callable(configure_labeled_distribution):
        configure_labeled_distribution(class_distribution=class_distribution)


def configure_query_ssl_algorithm_model(
    algorithm: QuerySslAlgorithm,
    *,
    model: TextBatchClassifier,
    device: TorchDevice,
) -> None:
    """algorithm이 필요로 할 때만 model-dependent runtime state를 준비한다."""

    configure_model = getattr(algorithm, "configure_model", None)
    if callable(configure_model):
        configure_model(model=model, device=device)


def configure_query_ssl_algorithm_initial_selection_loss(
    algorithm: QuerySslAlgorithm,
    *,
    selection_loss: float,
) -> None:
    """algorithm이 필요로 할 때만 초기 selection loss를 전달한다."""

    configure_initial_selection_loss = getattr(
        algorithm,
        "configure_initial_selection_loss",
        None,
    )
    if callable(configure_initial_selection_loss):
        configure_initial_selection_loss(selection_loss=selection_loss)


def compute_query_ssl_algorithm_step(
    algorithm: QuerySslAlgorithm,
    *,
    model: TextBatchClassifier,
    labeled_batch: dict[str, Tensor] | None,
    unlabeled_batch: dict[str, Any],
    step_context: QuerySslStepContext | None = None,
) -> QuerySslStepResult:
    """context-aware algorithm은 context seam으로, 기존 algorithm은 그대로 호출한다."""

    compute_step_with_context = getattr(algorithm, "compute_step_with_context", None)
    if step_context is not None and callable(compute_step_with_context):
        return compute_step_with_context(
            model=model,
            labeled_batch=labeled_batch,
            unlabeled_batch=unlabeled_batch,
            step_context=step_context,
        )
    return algorithm.compute_step(
        model=model,
        labeled_batch=labeled_batch,
        unlabeled_batch=unlabeled_batch,
    )


def after_query_ssl_optimizer_step(
    algorithm: QuerySslAlgorithm,
    *,
    model: TextBatchClassifier,
    step_context: QuerySslStepContext,
) -> None:
    """optimizer step 이후 필요한 algorithm runtime hook을 실행한다."""

    after_optimizer_step = getattr(algorithm, "after_optimizer_step", None)
    if callable(after_optimizer_step):
        after_optimizer_step(model=model, step_context=step_context)


def after_query_ssl_epoch(
    algorithm: QuerySslAlgorithm,
    *,
    model: TextBatchClassifier,
    epoch_index: int,
) -> None:
    """epoch 경계에서 필요한 algorithm-local state 갱신을 실행한다."""

    after_epoch = getattr(algorithm, "after_epoch", None)
    if callable(after_epoch):
        after_epoch(model=model, epoch_index=epoch_index)
