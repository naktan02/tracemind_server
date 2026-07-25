"""MultiMatch 핵심 수식을 TraceMind Query SSL seam에 맞춘 구현."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...base import (
    QUERY_SSL_ALGORITHM_STATE_ADAPTIVE_THRESHOLD,
    QUERY_SSL_ALGORITHM_STATE_DATASET_STATE,
    QUERY_SSL_ALGORITHM_STATE_STEP_COUNTER,
    QUERY_SSL_BATCH_SURFACE_WEAK_STRONG,
    QUERY_SSL_MODEL_OUTPUT_LOGITS,
    QUERY_SSL_MODEL_OUTPUT_POOLED_FEATURES,
    QUERY_SSL_OPTIMIZER_LIFECYCLE_SINGLE_LOSS_STEP,
    QuerySslRuntimeRequirements,
    QuerySslStepContext,
    QuerySslStepResult,
    TextBatchClassifier,
)
from ...model_capabilities import (
    FeatureMixingTextBatchClassifier,
    prepare_classifier_input_features,
    require_feature_mixing_classifier,
)
from ...registry import register_query_ssl_algorithm
from ...state import (
    build_query_ssl_algorithm_state,
    is_configured_query_ssl_algorithm_state,
    load_tensor_state_field,
    require_matching_int_state_value,
    require_query_ssl_algorithm_state,
)
from ..freematch.thresholding import FreeMatchThresholdingHook
from ..usb_consistency import (
    USB_MULTIVIEW_REQUIRED_VIEWS,
    validate_usb_consistency_loaders,
)
from .heads import MultiMatchMlpHeads


class MultiMatchAlgorithm:
    """3-head agreement, FreeMatch mask, APM weighting을 결합한 text SSL objective."""

    algorithm_name = "multimatch"

    def __init__(
        self,
        *,
        ema_p: float = 0.999,
        apm_smoothness: float = 0.997,
        apm_percentile: float = 0.05,
        disagreement_weight: float = 3.0,
        lambda_u: float = 3.0,
        supervised_loss_weight: float = 1.0,
        no_low: bool = False,
        use_quantile: bool = False,
        clip_thresh: bool = False,
    ) -> None:
        self.ema_p = _require_unit_interval(ema_p, "ema_p")
        self.apm_smoothness = _require_unit_interval(
            apm_smoothness,
            "apm_smoothness",
        )
        self.apm_percentile = _require_unit_interval(
            apm_percentile,
            "apm_percentile",
        )
        self.disagreement_weight = _require_nonnegative_float(
            disagreement_weight,
            "disagreement_weight",
        )
        self.lambda_u = _require_nonnegative_float(lambda_u, "lambda_u")
        self.supervised_loss_weight = _require_nonnegative_float(
            supervised_loss_weight,
            "supervised_loss_weight",
        )
        self.no_low = bool(no_low)
        self.use_quantile = bool(use_quantile)
        self.clip_thresh = bool(clip_thresh)
        self.num_classes: int | None = None
        self.unlabeled_row_count: int | None = None
        self.apm: Tensor | None = None
        self.apm_cutoff: Tensor | None = None
        self.weak_labels: Tensor | None = None
        self.threshold_hooks: tuple[FreeMatchThresholdingHook, ...] = ()
        # FreeMatch hook protocol compatibility. 저장은 head별 hook state가 소유한다.
        self.p_model: Tensor | None = None
        self.label_hist: Tensor | None = None
        self.time_p: Tensor | None = None

    @property
    def uses_labeled_batches(self) -> bool:
        return self.supervised_loss_weight > 0

    def configure_dataset(
        self,
        *,
        num_classes: int,
        unlabeled_row_count: int,
    ) -> None:
        self.num_classes = _require_positive_int(num_classes, "num_classes")
        self.unlabeled_row_count = _require_positive_int(
            unlabeled_row_count,
            "unlabeled_row_count",
        )
        self.threshold_hooks = tuple(
            FreeMatchThresholdingHook(
                num_classes=self.num_classes,
                momentum=self.ema_p,
            )
            for _ in range(3)
        )
        self.apm = torch.zeros((3, self.unlabeled_row_count, self.num_classes))
        self.apm_cutoff = torch.zeros((3, self.num_classes))
        self.weak_labels = torch.full(
            (3, self.unlabeled_row_count),
            -1,
            dtype=torch.long,
        )

    def configure_model(
        self,
        *,
        model: TextBatchClassifier,
        device: torch.device,
    ) -> None:
        classifier_model = require_feature_mixing_classifier(model)
        classifier = classifier_model.classifier
        if isinstance(classifier, MultiMatchMlpHeads):
            classifier.to(device)
            return
        if not isinstance(classifier, nn.Linear):
            raise TypeError("MultiMatch requires an nn.Linear base classifier head.")
        classifier_model.classifier = MultiMatchMlpHeads(
            hidden_size=classifier.in_features,
            num_classes=classifier.out_features,
        ).to(device)

    def validate_loaders(
        self,
        *,
        train_loader_length: int,
        unlabeled_loader_length: int,
    ) -> None:
        validate_usb_consistency_loaders(
            algorithm_name="MultiMatch",
            train_loader_length=train_loader_length,
            unlabeled_loader_length=unlabeled_loader_length,
            supervised_loss_weight=self.supervised_loss_weight,
        )

    def compute_step(
        self,
        *,
        model: TextBatchClassifier,
        labeled_batch: dict[str, Tensor] | None,
        unlabeled_batch: dict[str, Tensor],
    ) -> QuerySslStepResult:
        return self.compute_step_with_context(
            model=model,
            labeled_batch=labeled_batch,
            unlabeled_batch=unlabeled_batch,
            step_context=None,
        )

    def compute_step_with_context(
        self,
        *,
        model: TextBatchClassifier,
        labeled_batch: dict[str, Tensor] | None,
        unlabeled_batch: dict[str, Tensor],
        step_context: QuerySslStepContext | None,
    ) -> QuerySslStepResult:
        if labeled_batch is None:
            raise ValueError("MultiMatch requires a labeled_batch.")
        self._require_configured()
        classifier_model = require_feature_mixing_classifier(model)
        if not isinstance(classifier_model.classifier, MultiMatchMlpHeads):
            raise TypeError("MultiMatch classifier heads were not configured.")
        head_logits_lb = _forward_all_head_logits(
            model=classifier_model,
            input_ids=labeled_batch["input_ids"],
            attention_mask=labeled_batch["attention_mask"],
        )
        head_logits_s = _forward_all_head_logits(
            model=classifier_model,
            input_ids=unlabeled_batch["strong_input_ids"],
            attention_mask=unlabeled_batch["strong_attention_mask"],
        )
        with torch.no_grad():
            head_logits_w = _forward_all_head_logits(
                model=classifier_model,
                input_ids=unlabeled_batch["weak_input_ids"],
                attention_mask=unlabeled_batch["weak_attention_mask"],
            )

        labels = labeled_batch["labels"].long()
        sup_loss = sum(
            F.cross_entropy(head_logits_lb[head_index], labels)
            for head_index in range(3)
        )
        row_indices = _require_row_indices(unlabeled_batch).to(head_logits_w.device)
        epoch_index = 1 if step_context is None else step_context.epoch_index
        self._update_apm(
            head_logits_w=head_logits_w.detach(),
            row_indices=row_indices,
            epoch_index=epoch_index,
        )
        pseudo_labels = head_logits_w.detach().argmax(dim=-1)
        head_losses: list[Tensor] = []
        masks: list[Tensor] = []
        weights: list[Tensor] = []
        for head_index in range(3):
            other_head_indices = tuple(
                index for index in range(3) if index != head_index
            )
            target_labels, sample_weights = self._build_targets_and_weights(
                target_head_index=head_index,
                first_other_head_index=other_head_indices[0],
                second_other_head_index=other_head_indices[1],
                pseudo_labels=pseudo_labels,
                row_indices=row_indices,
                epoch_index=epoch_index,
            )
            auxiliary_mask = self._build_auxiliary_mask(
                head_logits_w=head_logits_w.detach(),
                first_other_head_index=other_head_indices[0],
                second_other_head_index=other_head_indices[1],
            )
            final_weights = sample_weights * auxiliary_mask
            safe_targets = target_labels.masked_fill(target_labels.lt(0), 0)
            head_loss = (
                F.cross_entropy(
                    head_logits_s[head_index],
                    safe_targets,
                    reduction="none",
                )
                * final_weights
            ).mean()
            head_losses.append(head_loss)
            masks.append(auxiliary_mask)
            weights.append(final_weights)
        unsup_loss = torch.stack(head_losses).mean()
        total_loss = self.supervised_loss_weight * sup_loss + self.lambda_u * unsup_loss
        final_weight_tensor = torch.stack(weights)
        return QuerySslStepResult(
            total_loss=total_loss,
            loss_components={
                "sup_loss": sup_loss,
                "unsup_loss": unsup_loss,
            },
            metrics={
                "util_ratio": final_weight_tensor.ne(0).float().mean(),
                "easy_ratio": final_weight_tensor.eq(1).float().mean(),
                "difficult_ratio": final_weight_tensor.eq(self.disagreement_weight)
                .float()
                .mean(),
                "auxiliary_mask_ratio": torch.stack(masks).float().mean(),
            },
            debug_tensors={
                "final_weights": final_weight_tensor,
                "pseudo_labels": pseudo_labels,
            },
        )

    def after_epoch(
        self,
        *,
        model: TextBatchClassifier,
        epoch_index: int,
    ) -> None:
        del model, epoch_index
        self._require_configured()
        assert self.apm is not None
        assert self.apm_cutoff is not None
        assert self.weak_labels is not None
        for target_head_index in range(3):
            other_head_indices = tuple(
                index for index in range(3) if index != target_head_index
            )
            for class_index in range(self.num_classes or 0):
                mask = self.weak_labels[other_head_indices[0]].eq(
                    self.weak_labels[other_head_indices[1]]
                ) & self.weak_labels[other_head_indices[0]].eq(class_index)
                if not bool(mask.any()):
                    self.apm_cutoff[target_head_index, class_index] = 0.0
                    continue
                values = torch.cat(
                    (
                        self.apm[other_head_indices[0], mask, class_index],
                        self.apm[other_head_indices[1], mask, class_index],
                    )
                )
                cutoff = torch.quantile(
                    values.float(),
                    self.apm_percentile,
                )
                self.apm_cutoff[target_head_index, class_index] = (
                    cutoff if self.no_low else cutoff.clamp_min(0.0)
                )

    def export_state(self) -> Mapping[str, Any]:
        if self.num_classes is None or self.unlabeled_row_count is None:
            return build_query_ssl_algorithm_state(
                algorithm_name=self.algorithm_name,
                configured=False,
            )
        self._require_configured()
        assert self.apm is not None
        assert self.apm_cutoff is not None
        assert self.weak_labels is not None
        tensors: dict[str, Tensor] = {
            "apm": self.apm,
            "apm_cutoff": self.apm_cutoff,
            "weak_labels": self.weak_labels,
        }
        for head_index, hook in enumerate(self.threshold_hooks):
            tensors[f"p_model_{head_index}"] = hook.p_model
            tensors[f"label_hist_{head_index}"] = hook.label_hist
            tensors[f"time_p_{head_index}"] = hook.time_p
        return build_query_ssl_algorithm_state(
            algorithm_name=self.algorithm_name,
            configured=True,
            metadata={
                "num_classes": self.num_classes,
                "unlabeled_row_count": self.unlabeled_row_count,
                "num_heads": 3,
            },
            tensors=tensors,
        )

    def load_state(self, state: Mapping[str, Any]) -> None:
        self._require_configured()
        state = require_query_ssl_algorithm_state(
            state=state,
            algorithm_name=self.algorithm_name,
        )
        if not is_configured_query_ssl_algorithm_state(state):
            return
        require_matching_int_state_value(
            state=state,
            field_name="num_classes",
            expected=self.num_classes or 0,
            algorithm_name="MultiMatch",
        )
        require_matching_int_state_value(
            state=state,
            field_name="unlabeled_row_count",
            expected=self.unlabeled_row_count or 0,
            algorithm_name="MultiMatch",
        )
        device = self.apm.device if self.apm is not None else torch.device("cpu")
        self.apm = _require_tensor_state(state, "apm", device)
        self.apm_cutoff = _require_tensor_state(state, "apm_cutoff", device)
        self.weak_labels = _require_tensor_state(state, "weak_labels", device).long()
        for head_index, hook in enumerate(self.threshold_hooks):
            hook.p_model = _require_tensor_state(state, f"p_model_{head_index}", device)
            hook.label_hist = _require_tensor_state(
                state,
                f"label_hist_{head_index}",
                device,
            )
            hook.time_p = _require_tensor_state(state, f"time_p_{head_index}", device)

    def _update_apm(
        self,
        *,
        head_logits_w: Tensor,
        row_indices: Tensor,
        epoch_index: int,
    ) -> None:
        self._require_configured()
        assert self.apm is not None
        assert self.weak_labels is not None
        self._move_state_to_device(head_logits_w.device)
        top_values, top_indices = torch.topk(head_logits_w, k=2, dim=-1)
        pseudo_labels = top_indices[..., 0]
        pseudo_margins = head_logits_w - top_values[..., :1]
        pseudo_margins.scatter_(
            dim=-1,
            index=pseudo_labels.unsqueeze(-1),
            src=(top_values[..., :1] - top_values[..., 1:2]),
        )
        update_weight = self.apm_smoothness / float(epoch_index)
        self.apm[:, row_indices] = pseudo_margins * update_weight + self.apm[
            :, row_indices
        ] * (1.0 - update_weight)
        self.weak_labels[:, row_indices] = pseudo_labels

    def _build_targets_and_weights(
        self,
        *,
        target_head_index: int,
        first_other_head_index: int,
        second_other_head_index: int,
        pseudo_labels: Tensor,
        row_indices: Tensor,
        epoch_index: int,
    ) -> tuple[Tensor, Tensor]:
        self._require_configured()
        assert self.apm is not None
        assert self.apm_cutoff is not None
        first_labels = pseudo_labels[first_other_head_index]
        second_labels = pseudo_labels[second_other_head_index]
        batch_size = first_labels.shape[0]
        targets = torch.full_like(first_labels, -1)
        weights = torch.zeros(batch_size, device=first_labels.device)
        if epoch_index == 1:
            return targets, weights
        first_apm = self.apm[first_other_head_index, row_indices, first_labels]
        second_apm = self.apm[second_other_head_index, row_indices, second_labels]
        first_pass = first_apm.ge(self.apm_cutoff[target_head_index, first_labels])
        second_pass = second_apm.ge(self.apm_cutoff[target_head_index, second_labels])
        agreed = first_labels.eq(second_labels)
        both_high = first_pass & second_pass
        first_only_high = first_pass & ~second_pass
        second_only_high = ~first_pass & second_pass

        easy = agreed & both_high
        difficult_agreed = agreed & (first_only_high | second_only_high)
        difficult_first = ~agreed & first_only_high
        difficult_second = ~agreed & second_only_high
        targets[easy | difficult_agreed | difficult_first] = first_labels[
            easy | difficult_agreed | difficult_first
        ]
        targets[difficult_second] = second_labels[difficult_second]
        weights[easy] = 1.0
        weights[difficult_agreed | difficult_first | difficult_second] = (
            self.disagreement_weight
        )
        return targets, weights

    def _build_auxiliary_mask(
        self,
        *,
        head_logits_w: Tensor,
        first_other_head_index: int,
        second_other_head_index: int,
    ) -> Tensor:
        first_mask = self._mask_with_head(
            head_index=first_other_head_index,
            logits=head_logits_w[first_other_head_index],
        )
        second_mask = self._mask_with_head(
            head_index=second_other_head_index,
            logits=head_logits_w[second_other_head_index],
        )
        return torch.maximum(first_mask, second_mask)

    def _mask_with_head(self, *, head_index: int, logits: Tensor) -> Tensor:
        hook = self.threshold_hooks[head_index]
        mask = hook.masking(self, logits_x_ulb=logits, softmax_x_ulb=True)
        return mask.to(logits.device)

    def _move_state_to_device(self, device: torch.device) -> None:
        if self.apm is not None and self.apm.device != device:
            self.apm = self.apm.to(device)
        if self.apm_cutoff is not None and self.apm_cutoff.device != device:
            self.apm_cutoff = self.apm_cutoff.to(device)
        if self.weak_labels is not None and self.weak_labels.device != device:
            self.weak_labels = self.weak_labels.to(device)

    def _require_configured(self) -> None:
        if (
            self.num_classes is None
            or self.unlabeled_row_count is None
            or self.apm is None
            or self.apm_cutoff is None
            or self.weak_labels is None
            or len(self.threshold_hooks) != 3
        ):
            raise ValueError("MultiMatch requires configure_dataset before training.")


def _forward_all_head_logits(
    *,
    model: FeatureMixingTextBatchClassifier,
    input_ids: Tensor,
    attention_mask: Tensor,
) -> Tensor:
    classifier = model.classifier
    if not isinstance(classifier, MultiMatchMlpHeads):
        raise TypeError("MultiMatch requires MultiMatchMlpHeads.")
    pooled_features = model.extract_pooled_features(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    classifier_features = prepare_classifier_input_features(model, pooled_features)
    return classifier.forward_all(classifier_features)


def _require_row_indices(unlabeled_batch: Mapping[str, Any]) -> Tensor:
    row_indices = unlabeled_batch.get("row_indices")
    if not isinstance(row_indices, Tensor):
        raise ValueError("MultiMatch requires unlabeled_batch['row_indices'].")
    return row_indices.long()


def _require_tensor_state(
    state: Mapping[str, Any],
    field_name: str,
    device: torch.device,
) -> Tensor:
    tensor = load_tensor_state_field(
        state=state,
        field_name=field_name,
        device=device,
        algorithm_name="MultiMatch",
    )
    assert tensor is not None
    return tensor


def _require_positive_int(value: int, field_name: str) -> int:
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return normalized


def _require_nonnegative_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if normalized < 0:
        raise ValueError(f"{field_name} must not be negative.")
    return normalized


def _require_unit_interval(value: float, field_name: str) -> float:
    normalized = float(value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1.")
    return normalized


@register_query_ssl_algorithm(
    "multimatch",
    display_name="MultiMatch",
    required_views=USB_MULTIVIEW_REQUIRED_VIEWS,
    default_uses_labeled_batches=True,
    runtime_requirements=QuerySslRuntimeRequirements(
        batch_surface=QUERY_SSL_BATCH_SURFACE_WEAK_STRONG,
        model_outputs=frozenset(
            {
                QUERY_SSL_MODEL_OUTPUT_LOGITS,
                QUERY_SSL_MODEL_OUTPUT_POOLED_FEATURES,
            }
        ),
        algorithm_state_surface=frozenset(
            {
                QUERY_SSL_ALGORITHM_STATE_ADAPTIVE_THRESHOLD,
                QUERY_SSL_ALGORITHM_STATE_DATASET_STATE,
                QUERY_SSL_ALGORITHM_STATE_STEP_COUNTER,
            }
        ),
        optimizer_lifecycle=frozenset({QUERY_SSL_OPTIMIZER_LIFECYCLE_SINGLE_LOSS_STEP}),
        step_context_required=True,
    ),
)
def build_multimatch_algorithm(parameters: Mapping[str, Any]) -> MultiMatchAlgorithm:
    """Hydra parameter mapping으로 MultiMatch algorithm을 만든다."""

    return MultiMatchAlgorithm(
        ema_p=float(parameters.get("ema_p", 0.999)),
        apm_smoothness=float(parameters.get("apm_smoothness", 0.997)),
        apm_percentile=float(parameters.get("apm_percentile", 0.05)),
        disagreement_weight=float(parameters.get("disagreement_weight", 3.0)),
        lambda_u=float(parameters.get("lambda_u", 3.0)),
        supervised_loss_weight=float(parameters.get("supervised_loss_weight", 1.0)),
        no_low=bool(parameters.get("no_low", False)),
        use_quantile=bool(parameters.get("use_quantile", False)),
        clip_thresh=bool(parameters.get("clip_thresh", False)),
    )
