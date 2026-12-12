# Experiments — RealWaste Foundation Models Benchmark

This directory contains the reproducible training, evaluation, few-shot, and summary pipelines for comparing foundation models on the **RealWaste** dataset (4,752 images, 9 classes, deterministic 80/10/10 stratified split with `seed=42`: 3,800 train / 476 val / 476 test).

> **Zero data-leakage protocol**: The stratified split is always computed **before** any augmentation or balancing. Validation (`476`) and test (`476`) splits remain 100% original, unaugmented images across all experiments.

---

## Overview of Experiments

| Experiment | Script / Config | Backbone | Trainable Params | Test Acc. | Macro-F1 | Weighted-F1 | Top-2 Acc. | Latency (ms/img) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_000_frozen_dinov3_base` | `train.py` + `configs/exp_000_frozen_dinov3_base.yaml` | `facebook/dinov3-vitb16-pretrain-lvd1689m` (frozen) | 527,881 (0.61%) | 95.17% | 95.31% | 95.20% | 97.90% | 5.47 |
| `exp_001_clip_zeroshot` | `clip_zeroshot.py` | `openai/clip-vit-base-patch16` (zero-shot) | 0 (0.00%) | 68.07% | 65.35% | 64.87% | 81.30% | 4.68 |
| `exp_002_frozen_dinov2_base` | `train_dinov2.py` | `facebook/dinov2-base` (frozen, cached features) | 527,881 (0.61%) | 94.12% | 94.06% | 94.13% | 97.69% | 5.62 |
| `exp_003_lora_dinov3_base` | `train.py` + `configs/exp_003_lora_dinov3_base.yaml` | `facebook/dinov3-vitb16-pretrain-lvd1689m` + PEFT LoRA (`r=8`) | 822,793 (0.95%) | **96.43%** | **96.36%** | **96.42%** | **98.74%** | 7.33 |

Literature baseline (Single et al., MDPI *Information* 2023): InceptionV3 full supervised fine-tuning (~21.8M trainable params) = **89.19%** test accuracy.

---

## Architectures & Training Parameters

### Shared Projection MLP Head (527,881 params)
- Input: backbone pooled CLS representation (`768`-D).
- Projector: `Linear(768, 512) -> GELU -> Dropout(0.20) -> Linear(512, 256) -> LayerNorm(256)` (`525,568` params).
- Classifier: `Linear(256, 9)` (`2,313` params).
- Output: `(logits, embedding)` where the `256`-D embedding is reused for cosine k-NN retrieval and t-SNE visualization.

### `exp_000_frozen_dinov3_base` (Frozen DINOv3 ViT-B/16)
- Config: `experiments/configs/exp_000_frozen_dinov3_base.yaml`.
- Training split balanced to `1,200` images/class (`10,800` total) via 5 PIL augmentations (`color`, `noise`, `blur`, `horizontal_flip`, `random_resized_crop`), each preceded by random rotation `[-20°, +20°]` with border-median fill.
- Optimizer: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), cosine schedule with `1` warmup epoch, `CrossEntropyLoss(label_smoothing=0.10)`, gradient clipping `1.0`, FP16 AMP on CUDA.
- **Early stopping & checkpoint selection**: The current `train.py` and YAML config use **validation accuracy** with `early_stopping_patience: 3` (stopping after 3 epochs without a new validation accuracy maximum).  
  *(Historical note: the saved `exp_000` checkpoint on disk was trained with an earlier run using `early_stopping_patience: 5` monitored on validation loss — min val loss at epoch 13, stopped at epoch 18 — as recorded in `outputs/exp_000_frozen_dinov3_base/resolved_config.json`.)*

### `exp_001_clip_zeroshot` (Zero-Shot CLIP ViT-B/16)
- Script: `experiments/clip_zeroshot.py`.
- Prompt ensembling over 9 waste classes (0 training images, 0 trainable parameters).
- Evaluates directly on the 476-image test split and outputs `eval_metrics.json`, `confusion_matrix.png`, and `per_class_f1.png`.

### `exp_002_frozen_dinov2_base` (Frozen DINOv2 ViT-B/14)
- Script: `experiments/train_dinov2.py`.
- Extracts and caches `768`-D CLS features from `facebook/dinov2-base` across the balanced `10,800` training samples, `476` val samples, and `476` test samples, then trains the identical 527,881-param MLP head.

### `exp_003_lora_dinov3_base` (PEFT LoRA on DINOv3 ViT-B/16)
- Config: `experiments/configs/exp_003_lora_dinov3_base.yaml`.
- Injects LoRA adapters (`r=8`, `lora_alpha=16`, `lora_dropout=0.10`) into attention `q_proj` and `v_proj` layers (`294,912` LoRA params + `527,881` MLP head = **822,793** trainable params, `0.95%` of total).
- Uses **on-the-fly augmentation** on the 3,800 training images (`balance_target_per_class: null`, `on_the_fly_augmentation: true`), `10` epochs, differential learning rates (`lora_learning_rate=2e-4`, head `lr=1e-3`), and early stopping on **validation accuracy** (`early_stopping_patience: 3`).
- Saves both `best_head.pt` and the PEFT adapter folder `lora_adapter/` (`adapter_config.json`, `adapter_model.safetensors`).

---

## Utility Scripts

- **`experiments/evaluate.py`**: Computes full test metrics (`test_accuracy`, `macro_f1`, `weighted_f1`, `top2_accuracy`, per-class precision/recall/F1, inference latency in ms/img, error catalog), generates `confusion_matrix.png`, `per_class_f1.png`, `embeddings_tsne.png`, and optionally exports `embeddings_index.npz` (`--build-index`) for 256-D k-NN retrieval in the Streamlit app.
- **`experiments/few_shot.py`**: Trains the MLP head on cached unaugmented DINOv3 features at `1%`, `5%`, `10%`, `25%`, `50%`, and `100%` of the training pool (37 to 3,800 images), writing `outputs/few_shot_results.json` and `outputs/few_shot_curve.png`.
- **`experiments/build_summary.py`**: Aggregates all experiment `eval_metrics.json` files + the MDPI 2023 InceptionV3 baseline into `outputs/benchmark_summary.json` and `outputs/benchmark_comparison.png`.

---

## Running Commands

Authenticate with Hugging Face (only required if `facebook/dinov3-vitb16-pretrain-lvd1689m` is not already in `~/.cache/huggingface/hub/`):

```bash
uv run hf auth login
```

### 1. Validate dataset & config (no model download)
```bash
uv run python -m experiments.train \
  --config experiments/configs/exp_000_frozen_dinov3_base.yaml \
  --validate-only
```

### 2. Run experiments
```bash
# exp_000: Frozen DINOv3 ViT-B/16 + MLP
uv run python -m experiments.train --config experiments/configs/exp_000_frozen_dinov3_base.yaml

# exp_001: CLIP Zero-Shot
uv run python -m experiments.clip_zeroshot

# exp_002: Frozen DINOv2 ViT-B/14 + MLP
uv run python -m experiments.train_dinov2

# exp_003: DINOv3 ViT-B/16 + PEFT LoRA (r=8) + MLP
uv run python -m experiments.train --config experiments/configs/exp_003_lora_dinov3_base.yaml
```

### 3. Evaluate, build k-NN index, run Few-Shot & aggregate benchmark
```bash
# Evaluate exp_000 and build the 256-D k-NN index for Streamlit
uv run python -m experiments.evaluate \
  --config experiments/configs/exp_000_frozen_dinov3_base.yaml \
  --build-index

# Evaluate exp_003 (LoRA)
uv run python -m experiments.evaluate \
  --config experiments/configs/exp_003_lora_dinov3_base.yaml

# Few-Shot data efficiency curve (1% -> 100%)
uv run python -m experiments.few_shot

# Unified benchmark JSON + comparison figure
uv run python -m experiments.build_summary
```

### 4. Run unit tests
```bash
uv run python -m unittest discover -s experiments/tests -v
```

---

## References
- [Hugging Face DINOv3 Documentation](https://huggingface.co/docs/transformers/model_doc/dinov3)
- [Meta DINOv3 ViT-B/16 Checkpoint](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
- [Meta DINOv2 ViT-B/14 Checkpoint](https://huggingface.co/facebook/dinov2-base)
- [OpenAI CLIP ViT-B/16 Checkpoint](https://huggingface.co/openai/clip-vit-base-patch16)
