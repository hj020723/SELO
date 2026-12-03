# SELO: Robust Semantic Segmentation in Adverse Weather

SELO is a source-free domain adaptation framework for semantic segmentation in adverse weather. It uses local patch similarities from DINOv3 to train a lightweight adapter in the third stage of the SegFormer encoder. We evaluate SELO on the ACDC dataset across four conditions: fog, night, rain, and snow.

## Installation

SELO requires Python 3.10 or later. From the repository root, run:

```bash
python -m pip install -e .
```

For CKA analysis and layer visualization, install the optional dependencies:

```bash
python -m pip install -e '.[experiments]'
```

## Training, evaluation, and diagnostics

You'll need the ACDC images, ground-truth labels for the validation split, and pretrained weights for SegFormer and DINOv3. By default, SELO loads both models from Hugging Face.

```bash
export ACDC_ROOT=/path/to/ACDC
EXP_ID=first-run bash scripts/run_pipeline.sh
```

The script trains the adapter, evaluates it on the validation split, and runs diagnostics. It uses CUDA by default. Set `DEVICE=cpu` to run on CPU. To load local weights, set `SEGFORMER_MODEL` and `DINO_MODEL` to the corresponding model directories.

This run saves the adapter checkpoint to `runs/first-run/adapter.pth` and evaluation metrics to `runs/first-run/results.csv`.

To run each step separately, use `selo-train`, `selo-eval`, or `selo-diagnose`. Each command accepts `--segformer_model` and `--dino_model` for local model directories. Run any command with `--help` to see all model, dataset, and device options.

## Tests

```bash
python -m unittest discover -s tests -v
```

The offline smoke test creates small SegFormer and DINOv3 models and synthetic ACDC images and labels in a temporary directory. It trains the adapter on CPU, reloads the checkpoint for evaluation and diagnostics, and checks the outputs.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/selo/` | Models, datasets, loss functions, and the bundled table of baseline metrics |
| `src/selo/cli/` | Training, evaluation, and diagnostics commands |
| `scripts/` | End-to-end run script, GPU checks, and wrappers for legacy commands |
| `configs/sweeps/` | Weights & Biases hyperparameter sweep configurations |
| `experiments/` | Stage 3 CKA experiments and tools for comparing DINOv3 layers with SegFormer stages |
| `reports/` | Experiment comparisons and per-layer metrics |
| `tests/` | Offline smoke tests |

## Experiments and results

[Stage 3 CKA guide](experiments/stage3_cka/README.md) · [Model architecture](experiments/stage3_cka/ARCHITECTURE.md) · [Run comparison](reports/stage3_cka_comparison.md)

[DINOv3–SegFormer layer matches](reports/dino_segformer_layer_match/README.md) · [Gradio over SSH](experiments/dino_segformer_layer_match/GRADIO_SSH.md)
