# Vigil — small enough for the farm

Vigil is a CPU-only, one-image-at-a-time farm-camera triage demo. It recognizes eight familiar animals. A confident familiar result is **SKIP**. Low confidence becomes **unfamiliar / RECORD**, so the camera errs toward saving uncertain events.

## Dataset

The images come from the public [Rapidata Animals-10 dataset on Hugging Face](https://huggingface.co/datasets/Rapidata/Animals-10), a cleaned version of [Animals-10 on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10). It contains the eight familiar classes plus butterfly and spider and is published under GPL-2.0. `prepare_data.py` downloads it without a Kaggle token, removes exact duplicate pixel images (including duplicates with different JPEG encodings), and writes data under the ignored `data/` directory. No dataset images are committed.

Familiar classes: `dog`, `cat`, `cow`, `sheep`, `horse`, `chicken`, `squirrel`, `elephant`.

Butterfly and spider are reserved for the final unfamiliar test. They do not enter training, validation, model selection, or the confidence threshold.

## Setup and reproduce

Python 3.10 or newer is recommended. Install CPU PyTorch and the listed packages for your platform:

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python train.py
python size_accuracy.py
python check_limits.py
```

The split seed is `2027`. After exact-pixel deduplication, there were 23,554 images and zero duplicate groups. Familiar train/validation/test counts were 12,324 / 2,637 / 2,650. Butterfly and spider contributed 5,943 images to the unfamiliar test only. Per-class distinct counts are recorded below. `VIGIL_EPOCHS` can change the run length; the reported run used four epochs per experiment.

| Class | Distinct images |
| --- | ---: |
| dog | 4,811 |
| cat | 1,199 |
| cow | 1,797 |
| sheep | 1,376 |
| horse | 2,598 |
| chicken | 2,993 |
| squirrel | 1,800 |
| elephant | 1,037 |
| butterfly (unfamiliar test only) | 1,603 |
| spider (unfamiliar test only) | 4,340 |

## Run inference

Put `inference.py`, `model.py`, `metadata.json`, and `vigil_weights.safetensors` together. Pass one image path:

```bash
python inference.py path/to/camera_frame.jpg
```

The program prints a class (or `unfamiliar`), its max-softmax confidence, and `RECORD` or `SKIP`. Each input is center-cropped and resized to one 128×128 RGB tensor. Inference is offline on CPU.

## Interactive demo

For a simple local browser demo, run:

```bash
python demo.py
```

Open `http://127.0.0.1:8000/`, choose one photo, and click **Run one-image check**. The page uses the same model and threshold as `inference.py`; it binds only to localhost and sends the photo only to that local process. Press `Ctrl+C` in the terminal to stop the demo.

## Experiments and results

The notebook runs two from-scratch models on the same fixed split: (1) the small CNN without augmentation and (2) the identical CNN with horizontal-flip augmentation as its only change. The checkpoint with lower familiar validation loss is selected as final. The RECORD threshold is the 10th percentile of max-softmax confidence on familiar validation images; this targets about 10% unnecessary familiar recordings on validation. Butterfly and spider are never used for training, validation, threshold selection, or model selection.

| Experiment | Best familiar val loss | Test accuracy | Macro F1 | Familiar unnecessarily recorded | Unfamiliar missed | CPU forward ms/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch baseline | 1.1896 | 59.06% | 52.75% | 9.74% | 88.56% | 2.29 |
| Scratch + horizontal flip | 1.2313 | 57.55% | 52.68% | 10.26% | 87.94% | 2.16 |

![Training loss and validation accuracy curves](artifacts/training_curves.png)

The validation-only threshold for the selected baseline was `0.3089`. The test reveals a serious limitation: the closed-set softmax model is overconfident on these unfamiliar images, so it missed 88.56% of butterfly/spider test events at this operating point. The experiment is honest and reproducible, but this result is not suitable for unsupervised farm deployment. Horizontal flips did not improve validation loss or familiar test accuracy, so the baseline was selected without looking at unfamiliar test performance.

Example errors from the selected baseline:

- Familiar cat, dataset row `1699`: predicted dog at confidence `0.3071`, just below the threshold, so it was recorded. This is a very tight, dim crop with much of the cat's face hidden in shadow/furniture; recording an uncertain familiar image is the intended safety behavior.
- Unfamiliar butterfly, dataset row `0`: predicted dog at confidence `0.4155`, above the threshold, so it was skipped. The image is a small decorative butterfly collage on a pale background rather than a clear whole-animal photograph; the classifier confidently forced it into a known class. This illustrates the main open-set failure.

The night-shift simulation is explicitly synthetic: 500 familiar test events and 25 unfamiliar test events were shuffled. It saved 55 events: 54 familiar false recordings and 1 unfamiliar event; 24 unfamiliar events were missed.

Dim-light familiar test accuracy / macro F1:

| Brightness multiplier | Accuracy | Macro F1 |
| ---: | ---: | ---: |
| 0.25 | 11.74% | 8.45% |
| 0.50 | 31.40% | 25.61% |
| 0.75 | 50.04% | 43.66% |
| 1.00 | 59.06% | 52.75% |

The 8-bit weight-only storage export is `82,488` bytes versus `323,672` bytes for the float32 checkpoint, a `74.51%` reduction. Familiar test accuracy changed from `59.06%` to `58.87%` (macro F1 `52.75%` to `52.55%`). The int8 tensors are dequantized to float32 at load time; the size comparison makes no claim about faster inference.

The final checkpoint has `79,960` parameters, `58,983,168` MACs per 128×128 image, and `323,672` raw bytes (`0.309 MiB`). The measured average forward-only CPU time was `2.29 ms/image` for the selected model in this environment. `check_limits.py` passed all six checks, including one image per call and non-ZIP weights.

Run the pipeline to reproduce measured values in `artifacts/results.json` and `artifacts/model_comparison.csv`, plus loss/accuracy curves, a confused-image grid, dim-light results, a size-versus-accuracy table, and a clearly labeled night-shift simulation. The confused-image grid is generated locally from the test split and is ignored by Git, so no dataset images are committed.

## Files

- `notebook.ipynb` — reproducible data, training, comparison, and visual review.
- `model.py`, `prepare_data.py`, `train.py` — model, fixed split pipeline, and evaluation.
- `inference.py`, `vigil_weights.safetensors`, `metadata.json` — one-image triage.
- `size_accuracy.py` — compares the final float32 weights to a smaller weight-only int8 storage export. The int8 export is dequantized at load, so it measures storage savings rather than faster compute.
- `check_limits.py` — counts every model parameter, analytic convolution/linear MACs, uncompressed weight bytes, and one 128×128 input. The checkpoint uses the raw safetensors format, not a ZIP or pickle archive.
- `AI_USE.md` — AI assistance disclosure.

## Limits

`check_limits.py` verifies the actual checkpoint for parameters (including frozen parameters), raw file size and ZIP compression, and multiply-accumulates for one 128×128 image. The input pipeline and CLI are deliberately one-image-at-a-time. Run the checker after training before using the result.
