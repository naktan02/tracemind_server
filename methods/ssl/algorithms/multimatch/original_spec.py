"""USB MultiMatch 원문 구현과의 비교 기준.

원문 기준은 microsoft/Semi-supervised-learning의 main branch commit
1ef4cbebcc0b368158315aeb425053858cf6c845에 포함된
``semilearn/algorithms/multimatch``다.
"""

USB_MULTIMATCH_REFERENCE_COMMIT = "1ef4cbebcc0b368158315aeb425053858cf6c845"
USB_MULTIMATCH_REFERENCE_PATH = "semilearn/algorithms/multimatch"

PRESERVED_CORE = (
    "three_independent_linear_gelu_linear_classifier_heads",
    "three_head_supervised_cross_entropy",
    "per_head_freematch_selection",
    "agreement_and_confidence_pseudo_label_weighting",
    "adaptive_pseudo_margin_memory",
    "per_head_cutoff_recalibration",
    "recipe_no_low_apm_cutoff",
    "mean_logit_inference_ensemble",
)

TRACEMIND_ADAPTATIONS = (
    (
        "공통 text encoder의 pooled feature와 기존 dropout 경로를 USB MLP heads에 "
        "연결한다."
    ),
    "비선형 ensemble은 전용 safetensors artifact로 저장한다.",
    "APM, cutoff, weak label, head별 FreeMatch 상태를 checkpoint에 모두 저장한다.",
)
