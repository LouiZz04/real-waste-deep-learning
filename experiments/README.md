# DINOv3 experiments

This folder keeps experiment configuration separate from reusable training code. To add an experiment, copy a YAML file under `configs/`, change only the parameters being tested, and give it a new name/output directory.

## Architecture 0

`exp_000_frozen_dinov3_base.yaml` uses Meta's 86M-parameter DINOv3 ViT-B/16 checkpoint:

- Backbone: `facebook/dinov3-vitb16-pretrain-lvd1689m`
- Input: 224 × 224 RGB images
- Feature: DINOv3 `pooler_output` (the pooled CLS representation)
- Backbone parameters: frozen and always kept in evaluation mode
- Projection MLP: backbone width → 512 → 256, using GELU, dropout, and LayerNorm
- Classifier: 256 → 9 waste classes
- Saved checkpoint: trainable projection/classifier head only

The 256-vector is available as the second output from the model. The classifier is necessary because a 256-dimensional embedding alone does not produce class probabilities.

## Chosen training parameters

| Parameter         |                    Value | Reason                                                                                  |
| ----------------- | -----------------------: | --------------------------------------------------------------------------------------- |
| Split             |          80% / 10% / 10% | Enough training data while retaining untouched validation and test sets                 |
| Balance target    | 1,200 per training class | Uses the requested target and augments every class, including Plastic                   |
| Batch size        |                       32 | Reasonable starting point with a frozen backbone; reduce to 16 if GPU memory is limited |
| Epochs            |                       20 | The small head should converge much faster than full fine-tuning                        |
| Optimizer         |                    AdamW | Stable default for MLP heads                                                            |
| Learning rate     |                     1e-3 | Higher than fine-tuning rates because only the randomly initialized head learns         |
| Weight decay      |                     1e-4 | Mild regularization without strongly shrinking the small head                           |
| Scheduler         |  Cosine + 1 warmup epoch | Avoids a harsh first update and gradually reduces the learning rate                     |
| Label smoothing   |                     0.10 | Reduces overconfidence on visually ambiguous waste classes                              |
| Dropout           |                     0.20 | Regularizes the 512 → 256 projection MLP                                               |
| Gradient clipping |                      1.0 | Protects against occasional unstable head updates                                       |
| Early stopping    |                 5 epochs | Stops when validation loss no longer improves                                           |
| Mixed precision   |                CUDA only | Speeds backbone inference and reduces GPU memory use                                    |

The split happens **before augmentation**. Only the training split is balanced; validation and test images remain real and untouched.

## Running

First accept the model's gated license on the [DINOv3 ViT-B/16 model page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m), then authenticate:

```bash
uv run hf auth login
```

Validate the local dataset and config without downloading model weights:

```bash
uv run python -m experiments.train \
  --config experiments/configs/exp_000_frozen_dinov3_base.yaml \
  --validate-only
```

Start training:

```bash
uv run python -m experiments.train \
  --config experiments/configs/exp_000_frozen_dinov3_base.yaml
```

Outputs go to `experiments/outputs/<experiment-name>/` and are ignored by Git. The best-validation-accuracy head, resolved config, history, class mapping, final test metrics, and presentation-ready PNG training curves are kept together.

Every completed run creates `loss_curve.png`, `accuracy_curve.png`, and a combined `training_curves.png`. Early stopping and checkpoint selection use validation accuracy; `early_stopping_patience` controls how many epochs without a new accuracy maximum are allowed.

Official references: [Hugging Face DINOv3 documentation](https://huggingface.co/docs/transformers/model_doc/dinov3) and [Meta&#39;s DINOv3 ViT-B/16 checkpoint](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m).
