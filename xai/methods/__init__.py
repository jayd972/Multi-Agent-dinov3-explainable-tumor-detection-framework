from xai.methods.attention import last_layer_attention, run_attention_rollout
from xai.methods.gradcam import GRADCAM_DEFAULTS, HIRESCAM_DEFAULTS, run_gradcam, run_hirescam
from xai.methods.integrated_gradients import IG_DEFAULTS, run_integrated_gradients
from xai.methods.legrad import LEGRAD_DEFAULTS, run_legrad
from xai.methods.occlusion import OCCLUSION_DEFAULTS, run_occlusion
from xai.methods.reference import CENTER_DEFAULTS, RANDOM_DEFAULTS, run_center_bias_baseline, run_random_baseline
from xai.methods.rollout import GW_ROLLOUT_DEFAULTS, ROLLOUT_DEFAULTS, run_gradient_weighted_attention_rollout
from xai.methods.vanilla_grad import VANILLA_DEFAULTS, run_vanilla_gradient

METHOD_REGISTRY = {
    "gradcam": run_gradcam,
    "gradient_weighted_attention_rollout": run_gradient_weighted_attention_rollout,
    "legrad": run_legrad,
    "integrated_gradients": run_integrated_gradients,
    "occlusion": run_occlusion,
    "hirescam": run_hirescam,
    "attention_rollout": run_attention_rollout,
    "last_layer_attention": last_layer_attention,
    "vanilla_gradient": run_vanilla_gradient,
    "random_baseline": run_random_baseline,
    "center_bias_baseline": run_center_bias_baseline,
}

# Every tunable default, so a run fingerprint can record the complete configuration of each method.
METHOD_DEFAULTS = {
    "gradcam": GRADCAM_DEFAULTS,
    "gradient_weighted_attention_rollout": GW_ROLLOUT_DEFAULTS,
    "legrad": LEGRAD_DEFAULTS,
    "integrated_gradients": IG_DEFAULTS,
    "occlusion": OCCLUSION_DEFAULTS,
    "hirescam": HIRESCAM_DEFAULTS,
    "attention_rollout": ROLLOUT_DEFAULTS,
    "last_layer_attention": {},
    "vanilla_gradient": VANILLA_DEFAULTS,
    "random_baseline": RANDOM_DEFAULTS,
    "center_bias_baseline": CENTER_DEFAULTS,
}

# Single source of truth for the method lists used by the paper tables, the
# evaluation CLI, the explainer server and the reporter agent.
PRIMARY_METHODS = [
    "gradcam",
    "gradient_weighted_attention_rollout",
    "legrad",
    "integrated_gradients",
    "occlusion",
]
SUPPLEMENTARY_METHODS = [
    "hirescam",
    "attention_rollout",
    "last_layer_attention",
    "vanilla_gradient",
]
REFERENCE_BASELINES = [
    "random_baseline",
    "center_bias_baseline",
]
# The reporter LLM sees exactly the maps that were quantitatively evaluated.
REPORTER_METHODS = list(PRIMARY_METHODS)

METHOD_LABELS = {
    "gradcam": "Grad-CAM",
    "gradient_weighted_attention_rollout": "Gradient-weighted attention rollout",
    "legrad": "LeGrad",
    "integrated_gradients": "Integrated Gradients",
    "occlusion": "Occlusion",
    "hirescam": "HiResCAM",
    "attention_rollout": "Attention rollout",
    "last_layer_attention": "Last-layer attention",
    "vanilla_gradient": "Vanilla gradient",
    "random_baseline": "Random baseline",
    "center_bias_baseline": "Center-bias baseline",
}


def resolve_method_config(name: str, config: dict | None = None) -> dict:
    """Defaults merged with overrides: the complete configuration a method runs with."""
    if name not in METHOD_DEFAULTS:
        raise KeyError(f"Unknown XAI method {name}")
    return {**METHOD_DEFAULTS[name], **(config or {})}


def method_role(name: str) -> str:
    if name in PRIMARY_METHODS:
        return "primary"
    if name in SUPPLEMENTARY_METHODS:
        return "supplementary"
    if name in REFERENCE_BASELINES:
        return "reference"
    return "unknown"
