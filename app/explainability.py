"""Explainability utilities for DINOv3 / DINOv2 waste classification.

Provides:
- Spatial patch token extraction (dynamically handling CLS + register tokens)
- Unsupervised 3-component Patch-Token PCA RGB visualization (numpy SVD)
- CLS-to-Patch cosine similarity saliency heatmap overlay
- k-NN visual retrieval in the 256-D L2-normalized embedding space
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image


def extract_patch_tokens(
    last_hidden_state: np.ndarray,
    config: Any | None = None,
    image_size: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the CLS token and spatial patch token grid from ViT hidden states.

    Dynamically skips ``1 + num_register_tokens`` prefix tokens (e.g., 1 CLS +
    4 register tokens = 5 prefix tokens for DINOv3 ViT-B/16, leaving 14x14=196
    spatial patch tokens; or 1 CLS + 0 register tokens for DINOv2 ViT-B/14,
    leaving 16x16=256 spatial patch tokens).

    Args:
        last_hidden_state: Array of shape ``(N_tokens, D)`` or ``(1, N_tokens, D)``.
        config: Optional Hugging Face model config with ``num_register_tokens``
            and ``patch_size`` attributes.
        image_size: Square input image size in pixels (default: 224).

    Returns:
        Tuple ``(cls_token, patch_grid)`` where ``cls_token`` has shape ``(D,)``
        and ``patch_grid`` has shape ``(H_p, W_p, D)``.
    """
    tokens = np.asarray(last_hidden_state, dtype=np.float32)
    if tokens.ndim == 3:
        tokens = tokens[0]
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2D or 3D hidden state, got shape {tokens.shape}")

    n_tokens, hidden_dim = tokens.shape
    cls_token = tokens[0]

    num_register_tokens = int(getattr(config, "num_register_tokens", 0) or 0)
    patch_size = int(getattr(config, "patch_size", 16) or 16)

    expected_grid = max(1, image_size // patch_size)
    expected_patches = expected_grid * expected_grid
    prefix_tokens = 1 + num_register_tokens

    if n_tokens - prefix_tokens == expected_patches:
        patch_tokens = tokens[prefix_tokens:]
        grid_h = grid_w = expected_grid
    elif n_tokens - 1 == expected_patches:
        patch_tokens = tokens[1:]
        grid_h = grid_w = expected_grid
    elif n_tokens >= expected_patches:
        # Fallback: take the last expected_patches tokens as spatial patches
        patch_tokens = tokens[n_tokens - expected_patches :]
        grid_h = grid_w = expected_grid
    else:
        # Generic square fallback
        patch_tokens = tokens[prefix_tokens:] if n_tokens > prefix_tokens else tokens[1:]
        side = max(1, int(math.isqrt(patch_tokens.shape[0])))
        patch_tokens = patch_tokens[: side * side]
        grid_h = grid_w = side

    patch_grid = patch_tokens.reshape(grid_h, grid_w, hidden_dim)
    return cls_token, patch_grid


def compute_patch_pca_rgb(
    patch_tokens: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
    percentile_clip: tuple[float, float] = (2.0, 98.0),
) -> Image.Image:
    """Compute a 3-component PCA RGB visualization of spatial patch tokens.

    Uses pure NumPy SVD (no scikit-learn dependency) to project the patch tokens
    onto their top 3 principal components, normalizes each channel to ``[0, 255]``,
    and smoothly upsamples to ``target_size`` using bicubic interpolation.

    Args:
        patch_tokens: Array of shape ``(H_p, W_p, D)``.
        target_size: Output ``(width, height)`` in pixels.
        percentile_clip: Low/high percentiles for robust contrast normalization.

    Returns:
        RGB ``PIL.Image.Image`` showing emergent unsupervised object segmentation.
    """
    if patch_tokens.ndim != 3:
        raise ValueError(
            f"Expected patch_tokens of shape (H_p, W_p, D), got {patch_tokens.shape}"
        )

    h_p, w_p, dim = patch_tokens.shape
    flat = patch_tokens.reshape(h_p * w_p, dim).astype(np.float64)
    centered = flat - flat.mean(axis=0, keepdims=True)

    # Pure NumPy SVD: centered = U @ diag(S) @ Vt
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n_components = min(3, vt.shape[0])
    proj = centered @ vt[:n_components].T

    if n_components < 3:
        pad = np.zeros((proj.shape[0], 3 - n_components), dtype=np.float64)
        proj = np.concatenate([proj, pad], axis=1)

    # Robust per-channel normalization to [0, 1]
    rgb = np.zeros_like(proj, dtype=np.float32)
    low_p, high_p = percentile_clip
    for ch in range(3):
        channel = proj[:, ch]
        lo = float(np.percentile(channel, low_p))
        hi = float(np.percentile(channel, high_p))
        if hi - lo < 1e-8:
            lo = float(channel.min())
            hi = float(channel.max())
        if hi - lo < 1e-8:
            rgb[:, ch] = 0.5
        else:
            rgb[:, ch] = np.clip((channel - lo) / (hi - lo), 0.0, 1.0)

    rgb_grid = (rgb.reshape(h_p, w_p, 3) * 255.0).round().astype(np.uint8)
    pca_image = Image.fromarray(rgb_grid, mode="RGB")
    return pca_image.resize(target_size, Image.Resampling.BICUBIC)


def compute_cls_saliency_map(
    cls_token: np.ndarray,
    patch_tokens: np.ndarray,
    original_image: Image.Image,
    alpha: float = 0.50,
    colormap: str = "inferno",
) -> tuple[Image.Image, np.ndarray]:
    """Compute a CLS-to-Patch cosine similarity saliency heatmap overlay.

    Args:
        cls_token: CLS token vector of shape ``(D,)``.
        patch_tokens: Spatial patch tokens of shape ``(H_p, W_p, D)``.
        original_image: Source ``PIL.Image.Image`` to overlay the heatmap onto.
        alpha: Blending factor for the heatmap in ``[0, 1]``.
        colormap: Matplotlib colormap name (e.g., ``"inferno"`` or ``"jet"``).

    Returns:
        Tuple ``(overlay_image, normalized_saliency_grid)`` where
        ``overlay_image`` is an RGB ``PIL.Image.Image`` matching ``original_image.size``
        and ``normalized_saliency_grid`` has shape ``(H_p, W_p)`` in ``[0, 1]``.
    """
    cls_vec = np.asarray(cls_token, dtype=np.float32)
    cls_norm = cls_vec / (np.linalg.norm(cls_vec) + 1e-8)

    patches = np.asarray(patch_tokens, dtype=np.float32)
    patch_norms = np.linalg.norm(patches, axis=-1, keepdims=True) + 1e-8
    patches_unit = patches / patch_norms

    # Cosine similarity between CLS token and each spatial patch
    sim_grid = np.tensordot(patches_unit, cls_norm, axes=([-1], [0]))

    sim_min = float(sim_grid.min())
    sim_max = float(sim_grid.max())
    if sim_max - sim_min < 1e-8:
        norm_grid = np.zeros_like(sim_grid, dtype=np.float32)
    else:
        norm_grid = ((sim_grid - sim_min) / (sim_max - sim_min)).astype(np.float32)

    base_rgb = original_image.convert("RGB")
    target_size = base_rgb.size  # (W, H)

    # Smooth upsampling of saliency grid to original image resolution
    sal_uint8 = (np.clip(norm_grid, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    sal_upsampled = (
        np.asarray(
            Image.fromarray(sal_uint8, mode="L").resize(
                target_size, Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        / 255.0
    )

    cmap = matplotlib.colormaps[colormap]
    heat_rgb = (cmap(sal_upsampled)[..., :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(base_rgb, dtype=np.float32)

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - alpha_clamped) * base_arr + alpha_clamped * heat_rgb
    overlay_image = Image.fromarray(
        np.clip(blended, 0.0, 255.0).round().astype(np.uint8), mode="RGB"
    )
    return overlay_image, norm_grid


def load_embeddings_index(index_path: str | Path) -> dict[str, Any] | None:
    """Load and L2-normalize the precomputed embeddings index (``.npz``).

    Returns ``None`` if the file does not exist so the UI can degrade gracefully.
    """
    path = Path(index_path)
    if not path.is_file():
        return None

    with np.load(path, allow_pickle=True) as data:
        payload: dict[str, Any] = {key: data[key] for key in data.files}

    if "train_embeddings" in payload:
        emb = np.asarray(payload["train_embeddings"], dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        payload["train_embeddings_norm"] = emb / norms

    if "test_embeddings" in payload:
        test_emb = np.asarray(payload["test_embeddings"], dtype=np.float32)
        test_norms = np.linalg.norm(test_emb, axis=1, keepdims=True) + 1e-8
        payload["test_embeddings_norm"] = test_emb / test_norms

    return payload


def _resolve_sample_path(raw_path: str, workspace_root: Path | None) -> Path:
    path = Path(str(raw_path))
    if path.is_file():
        return path
    if workspace_root is not None:
        candidate = workspace_root / path
        if candidate.is_file():
            return candidate
    return path


def retrieve_knn_neighbors(
    embedding_256d: np.ndarray,
    index_data: dict[str, Any] | str | Path,
    top_k: int = 3,
    workspace_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the Top-K most similar training images via cosine similarity.

    Args:
        embedding_256d: 1D query embedding vector of shape ``(256,)`` (or ``(1, 256)``).
        index_data: Either a loaded dictionary from ``load_embeddings_index`` or
            the path to ``embeddings_index.npz``.
        top_k: Number of nearest neighbors to return.
        workspace_root: Optional root directory to resolve relative image paths.

    Returns:
        List of dicts with keys ``path``, ``class_name``, ``label_id``, and ``similarity``.
    """
    if isinstance(index_data, (str, Path)):
        loaded = load_embeddings_index(index_data)
        if loaded is None:
            return []
        index_dict = loaded
    else:
        index_dict = index_data

    if "train_embeddings_norm" in index_dict:
        train_norm = index_dict["train_embeddings_norm"]
    elif "train_embeddings" in index_dict:
        emb = np.asarray(index_dict["train_embeddings"], dtype=np.float32)
        train_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    else:
        return []

    query = np.asarray(embedding_256d, dtype=np.float32).reshape(-1)
    query_norm = query / (np.linalg.norm(query) + 1e-8)

    if train_norm.shape[1] != query_norm.shape[0]:
        return []

    similarities = train_norm @ query_norm
    k = min(int(top_k), similarities.shape[0])
    top_indices = np.argsort(-similarities)[:k]

    train_paths = index_dict.get("train_paths", [])
    train_labels = index_dict.get("train_labels", [])
    class_names = [str(c) for c in index_dict.get("class_names", [])]
    root = Path(workspace_root) if workspace_root is not None else None

    neighbors: list[dict[str, Any]] = []
    for idx in top_indices:
        idx_int = int(idx)
        raw_path = str(train_paths[idx_int]) if idx_int < len(train_paths) else ""
        label_val = train_labels[idx_int] if idx_int < len(train_labels) else -1
        if isinstance(label_val, (int, np.integer)) and 0 <= int(label_val) < len(class_names):
            class_name = class_names[int(label_val)]
            label_id = int(label_val)
        else:
            class_name = str(label_val)
            label_id = class_names.index(class_name) if class_name in class_names else -1

        neighbors.append(
            {
                "path": _resolve_sample_path(raw_path, root),
                "raw_path": raw_path,
                "class_name": class_name,
                "label_id": label_id,
                "similarity": float(similarities[idx_int]),
            }
        )

    return neighbors
