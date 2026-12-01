"""Configuration loading and runner-argument translation."""

from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError:
    yaml = None

from .simple_yaml import loads as simple_yaml_loads


ROOT = Path(__file__).resolve().parents[1]


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str, _seen=None) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    seen = set() if _seen is None else set(_seen)
    if str(config_path) in seen:
        raise ValueError("Cyclic configuration inheritance: %s" % config_path)
    seen.add(str(config_path))
    text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(text) if yaml is not None else simple_yaml_loads(text)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping")
    if config.get("base"):
        base_path = (config_path.parent / config["base"]).resolve()
        config = deep_update(load_config(str(base_path), seen), config)
    config["_config_path"] = str(config_path)
    return config


def resolve_path(value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def runner_argv(
    config: Dict[str, Any],
    seed: int,
    data_path: str,
    output_dir: str,
    device: str = "cuda",
    extra_args: List[str] = None,
) -> List[str]:
    model = config["model"]
    training = config["training"]
    selective = config.get("selective_updating", {})
    policy = str(training.get("update_policy", "full"))
    gate_mode = "hard" if policy == "entropy" else "none"
    gamma = float(selective.get("gamma", 0.16))
    argv = [
        "--model-file", resolve_path(model.get("file", "models/hismac.py")),
        "--pamap2-data", str(Path(data_path).expanduser().resolve()),
        "--dataset-name", str(config["dataset"].get("name", "PAMAP2")),
        "--model-label", str(model.get("label", "HISMAC")),
        "--epochs", str(int(training["epochs"])),
        "--batch-size", str(int(training["batch_size"])),
        "--test-batch-size", str(int(training.get("test_batch_size", 64))),
        "--num-workers", str(int(training.get("num_workers", 2))),
        "--lr", str(float(training["learning_rate"])),
        "--weight-decay", str(float(training["weight_decay"])),
        "--grad-clip", str(float(training["grad_clip"])),
        "--device", device,
        "--gpu-index", str(int(training.get("gpu_index", 0))),
        "--seed", str(int(seed)),
        "--output-dir", str(Path(output_dir).expanduser().resolve()),
        "--energy-interval", str(float(training.get("energy_interval", 0.05))),
        "--mode-dim", str(int(model.get("mode_dim", 4))),
        "--ec-dim", str(int(model.get("ec_dim", 64))),
        "--dropout", str(float(model.get("dropout", 0.1))),
        "--dg-neurons", str(int(model.get("dg_neurons", 128))),
        "--dg-tau", str(float(model.get("dg_tau", 1.5))),
        "--dg-dt", str(float(model.get("dg_dt", 0.05))),
        "--dg-v-th", str(float(model.get("dg_v_th", 0.08))),
        "--dg-threshold-beta", str(float(model.get("dg_threshold_beta", 0.02))),
        "--dg-threshold-decay", str(float(model.get("dg_threshold_decay", 0.95))),
        "--dg-refractory-steps", str(int(model.get("dg_refractory_steps", 0))),
        "--spike-count-window", str(int(model.get("spike_count_window", 8))),
        "--ec-to-ca3-dim", str(int(model.get("ec_to_ca3_dim", 0))),
        "--ec-to-ca1-dim", str(int(model.get("ec_to_ca1_dim", 0))),
        "--ca3-type", str(model.get("ca3_type", "gru")),
        "--ca3-hidden", str(int(model.get("ca3_hidden", 128))),
        "--ca3-layers", str(int(model.get("ca3_layers", 1))),
        "--ca1-hidden", str(int(model.get("ca1_hidden", 96))),
        "--ca1-layers", str(int(model.get("ca1_layers", 2))),
        "--entropy-threshold", str(gamma),
        "--gate-mode", gate_mode,
        "--update-policy", policy,
        "--random-update-ratio", str(float(training.get("random_update_ratio", 0.25))),
        "--ca1-ablation-mode", str(model.get("ca1_ablation_mode", "full")),
        "--aux-mode-weight", str(float(training.get("aux_mode_weight", 0.1))),
        "--spike-sparsity-weight", str(float(training.get("spike_sparsity_weight", 0.001))),
        "--ca1-signal-sparsity-weight", str(float(training.get("ca1_signal_sparsity_weight", 0.01))),
    ]
    if model.get("adaptive_threshold", True) is False:
        argv.append("--no-adaptive-threshold")
    if model.get("membrane_trace", True) is False:
        argv.append("--no-membrane-trace")
    if model.get("dg_layernorm", True) is False:
        argv.append("--no-dg-layernorm")
    if model.get("ca1_correction", True) is False:
        argv.append("--no-ca1-correction")
    if training.get("measure_energy", True) is False or device == "cpu":
        argv.append("--no-measure-energy")
    if not training.get("pin_memory", True):
        argv.append("--no-pin-memory")
    if config["experiment"].get("skip_test_evaluation", False):
        argv.append("--skip-test-evaluation")
    if extra_args:
        argv.extend(extra_args)
    return argv
