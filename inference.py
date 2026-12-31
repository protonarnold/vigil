"""One-image CPU inference: a familiar confident animal is SKIP; otherwise RECORD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from model import CLASS_NAMES, IMAGE_SIZE, VigilCNN, preprocess_image


MAX_IMAGES_PER_INFERENCE = 1
WEIGHTS_PATH = Path(__file__).with_name("vigil_weights.safetensors")
METADATA_PATH = Path(__file__).with_name("metadata.json")


def classify(image_path: str | Path):
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = VigilCNN()
    state = load_file(str(WEIGHTS_PATH), device="cpu")
    model.load_state_dict(state)
    model.eval()
    if isinstance(image_path, Image.Image):
        tensor = preprocess_image(image_path)
    else:
        with Image.open(image_path) as source:
            tensor = preprocess_image(source)
    # A one-item batch is the model's maximum supported inference batch.
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor.unsqueeze(0)), dim=1)[0]
    confidence, index = probabilities.max(dim=0)
    confidence = float(confidence)
    if confidence < float(metadata["record_threshold"]):
        return "unfamiliar", confidence, "RECORD"
    return CLASS_NAMES[int(index)], confidence, "SKIP"


def main():
    parser = argparse.ArgumentParser(description="Vigil: offline farm-camera animal triage")
    parser.add_argument("image", help="path to one image; it is center-cropped and resized to 128x128")
    args = parser.parse_args()
    label, confidence, action = classify(args.image)
    print(f"class: {label}")
    print(f"confidence: {confidence:.4f}")
    print(f"action: {action}")


if __name__ == "__main__":
    main()
