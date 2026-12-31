"""Verify Vigil's assignment limits for the actual final checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from inference import MAX_IMAGES_PER_INFERENCE, METADATA_PATH, WEIGHTS_PATH
from model import IMAGE_SIZE, VigilCNN


MAX_PARAMETERS = 1_000_000
MAX_WEIGHT_BYTES = 5 * 1024 * 1024
MAX_MACS = 100_000_000


def count_macs(model: nn.Module, input_size: int = IMAGE_SIZE) -> int:
    total = 0
    hooks = []

    def conv_hook(module, inputs, output):
        nonlocal total
        batch, out_channels, out_h, out_w = output.shape
        macs_per_output = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        total += int(batch * out_channels * out_h * out_w * macs_per_output)

    def linear_hook(module, inputs, output):
        nonlocal total
        total += int(output.numel() * module.in_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(1, 3, input_size, input_size))
    for hook in hooks:
        hook.remove()
    return total


def main():
    if not WEIGHTS_PATH.is_file() or not METADATA_PATH.is_file():
        raise SystemExit("Missing final weights or metadata. Run train.py first.")
    state = load_file(str(WEIGHTS_PATH), device="cpu")
    model = VigilCNN()
    model.load_state_dict(state)
    params = sum(parameter.numel() for parameter in model.parameters())
    size = WEIGHTS_PATH.stat().st_size
    macs = count_macs(model)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    compressed_zip = WEIGHTS_PATH.read_bytes()[:2] == b"PK"
    checks = {
        "one_image_per_inference": MAX_IMAGES_PER_INFERENCE == 1,
        "input_is_128_square": IMAGE_SIZE <= 128 and metadata["input_size"] <= 128,
        "parameters_including_frozen": params <= MAX_PARAMETERS,
        "weights_at_most_5_mib": size <= MAX_WEIGHT_BYTES,
        "weights_are_not_zip_compressed": not compressed_zip,
        "macs_per_image": macs <= MAX_MACS,
    }
    report = {"checks": checks, "parameters_including_frozen": params,
              "weights_bytes": size, "weights_mib": size / (1024 * 1024),
              "macs_per_image": macs, "max_images_per_inference": MAX_IMAGES_PER_INFERENCE,
              "model_input": [1, 3, IMAGE_SIZE, IMAGE_SIZE]}
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("One or more hard limits failed.")


if __name__ == "__main__":
    main()
