"""Train two controlled experiments and write measured evaluation artifacts."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import save_file
from PIL import Image, ImageEnhance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import CLASS_NAMES, IMAGE_SIZE, VigilCNN, preprocess_image


SEED = 2027
EPOCHS = int(os.environ.get("VIGIL_EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("VIGIL_BATCH_SIZE", "64"))
DATA_DIR = Path(os.environ.get("VIGIL_DATA_DIR", "data"))
OUTPUT_DIR = Path("artifacts")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


class Animals(Dataset):
    def __init__(self, rows, data_dir: Path, augment=False, brightness=1.0):
        self.rows = rows
        self.data_dir = data_dir
        self.augment = augment
        self.brightness = brightness
        self.class_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.data_dir / row["path"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.brightness != 1.0:
            image = ImageEnhance.Brightness(image).enhance(self.brightness)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # Unfamiliar test labels intentionally have no known-class index.
        return preprocess_image(image), self.class_to_id.get(row["name"], -1), row["row_id"]


def rows_for(rows, split):
    return [row for row in rows if row["split"] == split]


def logits_for(model, loader, device):
    model.eval()
    all_logits, all_labels, all_ids = [], [], []
    with torch.inference_mode():
        for images, labels, row_ids in loader:
            batch_logits = model(images.to(device)).cpu()
            all_logits.append(batch_logits)
            all_labels.extend(labels.numpy().tolist())
            all_ids.extend(row_ids.numpy().tolist())
    return torch.cat(all_logits).numpy(), np.asarray(all_labels), np.asarray(all_ids)


def score_logits(logits, labels):
    predicted = logits.argmax(axis=1)
    return {"accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0))}


def train_one(name, augment, rows, device):
    seed_everything(SEED)
    train_data = Animals(rows_for(rows, "train"), DATA_DIR, augment=augment)
    val_data = Animals(rows_for(rows, "val"), DATA_DIR)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = VigilCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_state = None
    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)
        model.eval()
        vloss, vcorrect, vtotal = 0.0, 0, 0
        with torch.inference_mode():
            for images, labels, _ in val_loader:
                logits = model(images.to(device))
                labels_device = labels.to(device)
                vloss += criterion(logits, labels_device).item() * labels.size(0)
                vcorrect += (logits.argmax(1) == labels_device).sum().item()
                vtotal += labels.size(0)
        val_loss, val_accuracy = vloss / max(vtotal, 1), vcorrect / max(vtotal, 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{name} epoch {epoch + 1}/{EPOCHS}: train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, history, best_val_loss


def probability_outputs(model, rows, split, device, brightness=1.0):
    data = Animals(rows_for(rows, split), DATA_DIR, brightness=brightness)
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    logits, labels, ids = logits_for(model, loader, device)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs, labels, ids


def threshold_from_validation(model, rows, device):
    probabilities, _, _ = probability_outputs(model, rows, "val", device)
    confidence = probabilities.max(axis=1)
    # The 10th percentile of familiar validation confidence is the only input
    # to this threshold. No butterfly/spider score is consulted.
    threshold = float(np.quantile(confidence, 0.10, method="linear"))
    return threshold, float(np.mean(confidence < threshold))


def time_one_image(model, device):
    sample = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.inference_mode():
        for _ in range(12):
            model(sample)
        start = time.perf_counter()
        repetitions = 50
        for _ in range(repetitions):
            model(sample)
        elapsed = time.perf_counter() - start
    return elapsed * 1000 / repetitions


def evaluate_model(name, model, rows, device, threshold):
    known, known_labels, known_ids = probability_outputs(model, rows, "test_familiar", device)
    predicted = known.argmax(axis=1)
    confidence = known.max(axis=1)
    unknown_data = rows_for(rows, "test_unfamiliar")
    unknown_loader = DataLoader(Animals(unknown_data, DATA_DIR), batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=0)
    unknown_logits, _, unknown_ids = logits_for(model, unknown_loader, device)
    unknown_logits -= unknown_logits.max(axis=1, keepdims=True)
    unknown_probs = np.exp(unknown_logits)
    unknown_probs /= unknown_probs.sum(axis=1, keepdims=True)
    unknown_confidence = unknown_probs.max(axis=1)
    known_record = confidence < threshold
    unknown_missed = unknown_confidence >= threshold
    metrics = score_logits(known, known_labels)
    metrics.update({"threshold": threshold,
                    "familiar_unnecessary_record_pct": float(100 * known_record.mean()),
                    "unfamiliar_missed_pct": float(100 * unknown_missed.mean()),
                    "familiar_test_count": int(len(known_labels)),
                    "unfamiliar_test_count": int(len(unknown_ids)),
                    "mean_cpu_ms_per_image": time_one_image(model, device)})

    names_by_id = {row["row_id"]: row["name"] for row in rows}
    row_by_id = {row["row_id"]: row for row in rows}
    familiar_bad = np.flatnonzero(known_record)
    unfamiliar_bad = np.flatnonzero(unknown_missed)
    metrics["examples"] = {
        "familiar_recorded": (None if len(familiar_bad) == 0 else {
            "row_id": int(known_ids[familiar_bad[0]]),
            "true_class": names_by_id[int(known_ids[familiar_bad[0]])],
            "predicted_class": CLASS_NAMES[int(predicted[familiar_bad[0]])],
            "confidence": float(confidence[familiar_bad[0]])}),
        "unfamiliar_missed": (None if len(unfamiliar_bad) == 0 else {
            "row_id": int(unknown_ids[unfamiliar_bad[0]]),
            "true_class": names_by_id[int(unknown_ids[unfamiliar_bad[0]])],
            "predicted_class": CLASS_NAMES[int(unknown_probs.argmax(axis=1)[unfamiliar_bad[0]])],
            "confidence": float(unknown_confidence[unfamiliar_bad[0]])})}
    return metrics, known, known_labels, predicted, known_ids, unknown_confidence, unknown_ids


def evaluate_brightness(model, rows, device):
    output = []
    for brightness in (0.25, 0.50, 0.75, 1.00):
        probs, labels, _ = probability_outputs(model, rows, "test_familiar", device,
                                                brightness=brightness)
        metrics = score_logits(probs, labels)
        output.append({"brightness_multiplier": brightness, **metrics})
    return output


def simulate_night_shift(model, rows, device, threshold):
    rng = random.Random(SEED)
    familiar = rows_for(rows, "test_familiar")
    unfamiliar = rows_for(rows, "test_unfamiliar")
    stream = rng.sample(familiar, min(500, len(familiar))) + rng.sample(unfamiliar, min(25, len(unfamiliar)))
    rng.shuffle(stream)
    dataset = Animals(stream, DATA_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    logits, labels, ids = logits_for(model, loader, device)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    confidences = probs.max(axis=1)
    records = confidences < threshold
    unknown_mask = np.asarray([row["name"] in ("butterfly", "spider") for row in stream])
    return {"label": "SIMULATION, not a field deployment",
            "stream_total": len(stream), "familiar_events": int((~unknown_mask).sum()),
            "unfamiliar_events": int(unknown_mask.sum()),
            "recordings_saved": int(records.sum()),
            "familiar_recordings_saved_unnecessarily": int((records & ~unknown_mask).sum()),
            "unfamiliar_events_recorded": int((records & unknown_mask).sum()),
            "unfamiliar_events_missed": int((~records & unknown_mask).sum())}


def write_confusion_plot(model, rows, device, predictions, labels, ids, threshold):
    wrong = np.flatnonzero(predictions != labels)
    if not len(wrong):
        return []
    wrong = wrong[:min(6, len(wrong))]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    by_id = {row["row_id"]: row for row in rows}
    mistakes = []
    for ax, idx in zip(axes.flat, wrong):
        row_id = int(ids[idx])
        row = by_id[row_id]
        with Image.open(DATA_DIR / row["path"]) as source:
            ax.imshow(source.convert("RGB"))
        ax.set_title(f"true: {CLASS_NAMES[int(labels[idx])] }\npred: {CLASS_NAMES[int(predictions[idx])]}")
        ax.axis("off")
        mistakes.append({"row_id": row_id, "true_class": CLASS_NAMES[int(labels[idx])],
                         "predicted_class": CLASS_NAMES[int(predictions[idx])],
                         "note": "The crop/pose/background resembles the predicted class; inspect the displayed image."})
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confused_images.png", dpi=150)
    plt.close(fig)
    return mistakes


def run():
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    rows = manifest["rows"]
    device = torch.device("cpu")
    experiments = []
    histories = {}
    candidates = []
    for name, augmentation in (("scratch_baseline", False), ("scratch_horizontal_flip", True)):
        model, history, best_val_loss = train_one(name, augmentation, rows, device)
        histories[name] = history
        threshold, val_record_rate = threshold_from_validation(model, rows, device)
        result, known, labels, predicted, ids, unknown_conf, unknown_ids = evaluate_model(
            name, model, rows, device, threshold)
        result["name"] = name
        result["augmentation"] = "horizontal_flip_p=0.5" if augmentation else "none"
        result["validation_record_rate_pct"] = val_record_rate * 100
        result["best_val_loss"] = float(best_val_loss)
        result["parameters"] = int(sum(parameter.numel() for parameter in model.parameters()))
        experiments.append(result)
        candidates.append((best_val_loss, model, result, known, labels, predicted, ids, threshold))

    # Final checkpoint is selected by familiar validation loss only. The
    # butterfly/spider test is not consulted to pick a model or threshold.
    _, final_model, selected_result, final_known, final_labels, final_predicted, final_ids, final_threshold = min(
        candidates, key=lambda item: item[0])
    final_examples = selected_result["examples"]
    # Safetensors is a raw, uncompressed tensor format and avoids pickle loading.
    save_file({key: value.contiguous() for key, value in final_model.cpu().state_dict().items()},
              "vigil_weights.safetensors")
    Path("metadata.json").write_text(json.dumps({"record_threshold": final_threshold,
                                                   "input_size": IMAGE_SIZE,
                                                   "classes": CLASS_NAMES,
                                                   "decision_rule": "RECORD if max-softmax confidence is below the familiar-validation threshold"},
                                                  indent=2), encoding="utf-8")
    brightness = evaluate_brightness(final_model, rows, device)
    simulation = simulate_night_shift(final_model, rows, device, final_threshold)
    mistakes = write_confusion_plot(final_model, rows, device, final_predicted,
                                    final_labels, final_ids, final_threshold)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, history in histories.items():
        label = "Baseline" if name == "scratch_baseline" else "Flip augmentation"
        axes[0].plot(history["train_loss"], label=f"{label} train")
        axes[0].plot(history["val_loss"], linestyle="--", label=f"{label} validation")
        axes[1].plot(history["val_accuracy"], marker="o", label=label)
    axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    for experiment in experiments:
        experiment.pop("examples", None)
    result = {"dataset": "Rapidata/Animals-10", "seed": SEED, "epochs": EPOCHS,
              "input_size": IMAGE_SIZE, "device": str(device), "experiments": experiments,
              "final_model": selected_result["name"], "record_threshold": final_threshold,
              "threshold_rule": "10th percentile of familiar validation max-softmax confidence; unknown classes never consulted",
              "brightness_test": brightness, "night_shift_simulation": simulation,
              "mistakes": final_examples, "confused_test_examples": mistakes}
    (OUTPUT_DIR / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["name", "augmentation", "best_val_loss", "parameters", "threshold", "accuracy", "macro_f1",
                  "familiar_unnecessary_record_pct", "unfamiliar_missed_pct", "mean_cpu_ms_per_image",
                  "familiar_test_count", "unfamiliar_test_count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: item[field] for field in fields} for item in experiments)
    with (OUTPUT_DIR / "brightness.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(brightness[0]))
        writer.writeheader()
        writer.writerows(brightness)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    run()
