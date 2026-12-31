"""Compare float weights with an 8-bit weight-only storage export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from model import VigilCNN
from train import DATA_DIR, OUTPUT_DIR, probability_outputs, score_logits, seed_everything


FLOAT_PATH = Path("vigil_weights.safetensors")
INT8_PATH = Path("vigil_weights_int8.safetensors")
INT8_META_PATH = Path("quantization_metadata.json")


def pack_state(state):
    packed, scales = {}, {}
    for name, tensor in state.items():
        if tensor.is_floating_point():
            peak = float(tensor.abs().max())
            scale = peak / 127.0 if peak else 1.0
            values = torch.clamp(torch.round(tensor / scale), -127, 127).to(torch.int8)
            packed[name] = values
            scales[name] = scale
        else:
            packed[name] = tensor
    return packed, scales


def unpack_state(packed, scales):
    state = {}
    for name, value in packed.items():
        state[name] = (value.float() * scales[name] if name in scales else value)
    return state


def main():
    seed_everything(2027)
    base = VigilCNN()
    base.load_state_dict(load_file(str(FLOAT_PATH), device="cpu"))
    packed, scales = pack_state(base.state_dict())
    save_file({key: value.contiguous() for key, value in packed.items()}, str(INT8_PATH))
    INT8_META_PATH.write_text(json.dumps({"scales": scales}, indent=2), encoding="utf-8")
    quantized = VigilCNN()
    quantized.load_state_dict(unpack_state(load_file(str(INT8_PATH), device="cpu"), scales))
    quantized.eval()
    rows = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))["rows"]
    float_probs, float_labels, _ = probability_outputs(base, rows, "test_familiar", torch.device("cpu"))
    float_metrics = score_logits(float_probs, float_labels)
    probs, labels, _ = probability_outputs(quantized, rows, "test_familiar", torch.device("cpu"))
    metrics = score_logits(probs, labels)
    float_size, int8_size = FLOAT_PATH.stat().st_size, INT8_PATH.stat().st_size
    comparison = [
        {"representation": "float32 final checkpoint", "weights_bytes": float_size,
         "weights_mib": float_size / (1024 * 1024),
         "familiar_test_accuracy": float_metrics["accuracy"], "familiar_test_macro_f1": float_metrics["macro_f1"],
         "size_reduction_percent_vs_float32": 0.0,
         "note": "Full precision checkpoint, measured on the familiar test set."},
        {"representation": "symmetric int8 weight-only storage", "weights_bytes": int8_size,
         "weights_mib": int8_size / (1024 * 1024),
         "familiar_test_accuracy": metrics["accuracy"], "familiar_test_macro_f1": metrics["macro_f1"],
         "size_reduction_percent_vs_float32": 100 * (1 - int8_size / float_size),
         "note": "One scale per tensor; weights are dequantized to float32 at load time, so this measures storage reduction, not int8 compute speed."},
    ]
    OUTPUT_DIR.mkdir(exist_ok=True)
    with (OUTPUT_DIR / "size_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    result_path = OUTPUT_DIR / "results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    results["size_accuracy"] = comparison
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
