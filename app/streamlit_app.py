"""SmartSort AI — Interactive Streamlit Demo for Foundation Model Waste Sorting.

ENSTA Bretagne — SOIA · Groupe 8 : Colin Ghanem & Mohammad Swaydan
Sujet 5 : Modèles de Fondation (DINOv3 / DINOv2 / CLIP) sur le dataset RealWaste.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.explainability import load_embeddings_index, retrieve_knn_neighbors
from app.inference import (
    CLASS_LABELS_FR,
    DATASET_DIR,
    DEFAULT_CLIP_PROMPTS,
    OUTPUTS_DIR,
    REALWASTE_CLASSES,
    CLIPZeroShotClassifier,
    PredictionResult,
    VisionHeadClassifier,
    discover_available_models,
    get_hardware_info,
    get_recycling_info,
    load_clip_classifier,
    load_vision_classifier,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SmartSort AI — ENSTA Bretagne SOIA",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #065F46 100%);
        color: #F8FAFC;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #CBD5E1;
    }
    .bin-badge {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin: 0.6rem 0 1rem 0;
    }
    .bin-badge-title {
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .bin-badge-desc {
        font-size: 0.9rem;
        margin: 0;
        opacity: 0.92;
    }
    .alert-manual {
        background-color: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 6px solid #DC2626;
        color: #991B1B;
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        margin: 0.6rem 0;
        font-weight: 600;
    }
    .knn-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.65rem;
        text-align: center;
    }
    .metric-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: #E2E8F0;
        color: #1E293B;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

REALWASTE_CLASS_COUNTS: dict[str, int] = {
    "Plastic": 921,
    "Metal": 790,
    "Paper": 500,
    "Miscellaneous Trash": 495,
    "Cardboard": 461,
    "Vegetation": 436,
    "Glass": 420,
    "Food Organics": 411,
    "Textile Trash": 318,
}

# Literature baseline from Single et al. (MDPI Information, 2023)
LITERATURE_BASELINE = {
    "model": "InceptionV3 / DenseNet (RealWaste MDPI 2023)",
    "accuracy": 0.8919,
    "macro_f1": None,
    "weighted_f1": None,
    "trainable_params": "~23M (Fine-tuning complet)",
    "source": "Single et al., MDPI 2023",
}


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement du modèle de fondation...")
def get_cached_vision_model(model_key: str) -> VisionHeadClassifier:
    return load_vision_classifier(model_key, outputs_dir=OUTPUTS_DIR)


@st.cache_resource(show_spinner="Chargement de CLIP Zero-Shot...")
def get_cached_clip_model() -> CLIPZeroShotClassifier:
    return load_clip_classifier(outputs_dir=OUTPUTS_DIR)


@st.cache_data(show_spinner=False)
def get_cached_embeddings_index() -> dict[str, Any] | None:
    index_path = OUTPUTS_DIR / "exp_000_frozen_dinov3_base" / "embeddings_index.npz"
    return load_embeddings_index(index_path)


@st.cache_data(show_spinner=False)
def read_json_cached(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_curated_test_samples() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build curated easy (1 per class) and misclassified/hard test sample lists."""
    easy_samples: list[dict[str, Any]] = []
    hard_samples: list[dict[str, Any]] = []

    index_data = get_cached_embeddings_index()
    eval_metrics = read_json_cached(
        str(OUTPUTS_DIR / "exp_000_frozen_dinov3_base" / "eval_metrics.json")
    )

    # 1) Try to populate hard/misclassified samples from eval_metrics.json or embeddings_index.npz
    if eval_metrics and isinstance(eval_metrics.get("misclassified"), list):
        for item in eval_metrics["misclassified"]:
            raw_path = str(item.get("path", ""))
            resolved = _resolve_image_path(raw_path)
            if resolved and resolved.is_file():
                hard_samples.append(
                    {
                        "path": str(resolved),
                        "true_class": str(item.get("true_label", item.get("true_class", "?"))),
                        "pred_class": str(item.get("pred_label", item.get("pred_class", "?"))),
                        "confidence": item.get("confidence"),
                    }
                )
    elif index_data is not None and all(
        k in index_data for k in ("test_paths", "test_labels", "test_preds", "class_names")
    ):
        class_names = [str(c) for c in index_data["class_names"]]
        for path_raw, y_true, y_pred in zip(
            index_data["test_paths"],
            index_data["test_labels"],
            index_data["test_preds"],
        ):
            t_idx, p_idx = int(y_true), int(y_pred)
            if t_idx != p_idx:
                resolved = _resolve_image_path(str(path_raw))
                if resolved and resolved.is_file():
                    hard_samples.append(
                        {
                            "path": str(resolved),
                            "true_class": class_names[t_idx] if t_idx < len(class_names) else str(t_idx),
                            "pred_class": class_names[p_idx] if p_idx < len(class_names) else str(p_idx),
                            "confidence": None,
                        }
                    )

    # 2) Build 1 representative test sample per class
    seen_classes: set[str] = set()
    if index_data is not None and all(
        k in index_data for k in ("test_paths", "test_labels", "class_names")
    ):
        class_names = [str(c) for c in index_data["class_names"]]
        test_preds = index_data.get("test_preds")
        for i, (path_raw, y_true) in enumerate(
            zip(index_data["test_paths"], index_data["test_labels"])
        ):
            t_idx = int(y_true)
            cname = class_names[t_idx] if t_idx < len(class_names) else str(t_idx)
            if cname in seen_classes:
                continue
            if test_preds is not None and int(test_preds[i]) != t_idx:
                continue
            resolved = _resolve_image_path(str(path_raw))
            if resolved and resolved.is_file():
                seen_classes.add(cname)
                easy_samples.append(
                    {
                        "path": str(resolved),
                        "true_class": cname,
                    }
                )

    # Fallback directly to RealWaste stratified test split if index isn't ready yet
    if len(easy_samples) < len(REALWASTE_CLASSES) and DATASET_DIR.is_dir():
        try:
            from experiments.data import discover_samples, stratified_split

            samples, _ = discover_samples(DATASET_DIR)
            test_split = stratified_split(samples, 0.8, 0.1, 0.1, seed=42)["test"]
            for s in test_split:
                if s.class_name not in seen_classes and s.path.is_file():
                    seen_classes.add(s.class_name)
                    easy_samples.append(
                        {"path": str(s.path), "true_class": s.class_name}
                    )
        except Exception:
            for cname in REALWASTE_CLASSES:
                if cname in seen_classes:
                    continue
                class_dir = DATASET_DIR / cname
                if class_dir.is_dir():
                    imgs = sorted(class_dir.glob("*.jpg"))
                    if imgs:
                        seen_classes.add(cname)
                        easy_samples.append({"path": str(imgs[0]), "true_class": cname})

    easy_samples.sort(key=lambda x: x["true_class"])
    return easy_samples, hard_samples


def _resolve_image_path(raw_path: str) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    candidate = PROJECT_ROOT / p
    if candidate.is_file():
        return candidate
    return None


# ---------------------------------------------------------------------------
# UI Helper Components
# ---------------------------------------------------------------------------


def render_recycling_badge(pred_class: str) -> None:
    info = get_recycling_info(pred_class)
    st.markdown(
        f"""
        <div class="bin-badge" style="background:{info['bg']}; border-left-color:{info['border']}; color:{info['color']};">
            <div class="bin-badge-title">{info['icon']} {info['bin']}</div>
            <div class="bin-badge-desc">{info['instruction']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(
    probabilities: dict[str, float],
    threshold: float,
    title: str = "Distribution des probabilités par classe",
) -> None:
    df = pd.DataFrame(
        [
            {
                "Classe": f"{CLASS_LABELS_FR.get(k, k)} ({k})" if k in CLASS_LABELS_FR else k,
                "Probabilité": v * 100.0,
                "EstTop": False,
            }
            for k, v in probabilities.items()
        ]
    ).sort_values("Probabilité", ascending=True)
    if not df.empty:
        df.iloc[-1, df.columns.get_loc("EstTop")] = True

    fig = px.bar(
        df,
        x="Probabilité",
        y="Classe",
        orientation="h",
        text=df["Probabilité"].map(lambda x: f"{x:.1f}%"),
        color="EstTop",
        color_discrete_map={True: "#059669", False: "#94A3B8"},
    )
    fig.add_vline(
        x=threshold * 100.0,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Seuil ({threshold * 100:.0f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        showlegend=False,
        xaxis_title="Probabilité (%)",
        yaxis_title="",
        xaxis_range=[0, 105],
        height=340,
        margin=dict(l=10, r=20, t=40, b=20),
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, width="stretch")


def run_selected_model(
    model_key: str,
    image: Image.Image,
    confidence_threshold: float,
    saliency_alpha: float,
) -> PredictionResult:
    if model_key == "clip_zeroshot":
        clf = get_cached_clip_model()
        return clf.predict(image, prompts=DEFAULT_CLIP_PROMPTS, confidence_threshold=confidence_threshold)
    clf = get_cached_vision_model(model_key)
    return clf.predict(
        image,
        confidence_threshold=confidence_threshold,
        return_explainability=True,
        saliency_alpha=saliency_alpha,
    )


def select_image_widget(key_prefix: str) -> tuple[Image.Image | None, str, str | None]:
    """Unified image picker: curated RealWaste test samples, hard errors, or upload."""
    easy_samples, hard_samples = get_curated_test_samples()

    source_options = ["Exemples RealWaste (Test)", "Téléverser une image"]
    if hard_samples:
        source_options.insert(1, f"Cas difficiles / Erreurs ({len(hard_samples)})")

    source_mode = st.radio(
        "Source de l'image",
        options=source_options,
        horizontal=True,
        key=f"{key_prefix}_source_mode",
    )

    image: Image.Image | None = None
    caption = ""
    true_class: str | None = None

    if source_mode == "Téléverser une image":
        uploaded = st.file_uploader(
            "Déposez une photo de déchet (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key_prefix}_uploader",
        )
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            caption = f"Image téléversée : {uploaded.name}"
    elif source_mode.startswith("Cas difficiles") and hard_samples:
        labels = [
            f"#{i + 1} · Vrai: {s['true_class']} → Prédit: {s['pred_class']} ({Path(s['path']).name})"
            for i, s in enumerate(hard_samples)
        ]
        chosen_idx = st.selectbox(
            "Choisir un cas ambigu / mal classé du jeu de test",
            options=list(range(len(hard_samples))),
            format_func=lambda i: labels[i],
            key=f"{key_prefix}_hard_select",
        )
        chosen = hard_samples[chosen_idx]
        image = Image.open(chosen["path"]).convert("RGB")
        true_class = chosen["true_class"]
        caption = f"Test RealWaste (cas difficile) — Vérité terrain : {true_class}"
    else:
        if not easy_samples:
            st.warning(
                "Aucun échantillon RealWaste trouvé localement. Utilisez le téléversement d'image."
            )
            return None, "", None
        labels = [
            f"{CLASS_LABELS_FR.get(s['true_class'], s['true_class'])} ({s['true_class']}) — {Path(s['path']).name}"
            for s in easy_samples
        ]
        chosen_idx = st.selectbox(
            "Choisir une image du jeu de test RealWaste (1 exemple par classe)",
            options=list(range(len(easy_samples))),
            format_func=lambda i: labels[i],
            key=f"{key_prefix}_easy_select",
        )
        chosen = easy_samples[chosen_idx]
        image = Image.open(chosen["path"]).convert("RGB")
        true_class = chosen["true_class"]
        caption = f"Test RealWaste — Vérité terrain : {true_class} ({CLASS_LABELS_FR.get(true_class, true_class)})"

    return image, caption, true_class


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

models_registry = discover_available_models(OUTPUTS_DIR)
available_keys = [k for k, v in models_registry.items() if v["available"]]
if not available_keys:
    available_keys = ["clip_zeroshot"]

with st.sidebar:
    st.markdown("### ♻️ SmartSort AI")
    st.caption(
        "ENSTA Bretagne — SOIA (Groupe 8)\n\n"
        "Colin Ghanem & Mohammad Swaydan\n\n"
        "Sujet 5 : Modèles de Fondation"
    )
    st.divider()

    selected_model_key = st.selectbox(
        "Modèle actif (Onglet 1)",
        options=available_keys,
        format_func=lambda k: models_registry[k]["label"],
        index=0,
    )

    with st.expander("État des modèles disponibles", expanded=False):
        for k, meta in models_registry.items():
            badge = "🟢 Prêt" if meta["available"] else "⏳ En cours / absent"
            st.markdown(f"- **{meta['short_label']}** : {badge}")

    confidence_threshold = st.slider(
        "Seuil de confiance (Tri manuel)",
        min_value=0.30,
        max_value=0.99,
        value=0.70,
        step=0.01,
        help="Si la probabilité maximale est inférieure à ce seuil, le système recommande un tri manuel.",
    )

    saliency_alpha = st.slider(
        "Opacité de la carte de saillance",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
    )

    st.divider()
    hw = get_hardware_info()
    st.markdown("#### ⚙️ Matériel & Runtime")
    if hw["cuda_available"]:
        vram_txt = (
            f"{hw['vram_free_gb']:.1f} / {hw['vram_total_gb']:.1f} Go VRAM libre"
            if hw["vram_free_gb"] is not None
            else f"{hw['vram_total_gb']:.1f} Go VRAM"
        )
        st.success(f"**GPU CUDA actif**\n\n{hw['gpu_name']}\n\n{vram_txt}")
    else:
        st.info("**CPU actif** (CUDA indisponible)")
    st.caption(f"PyTorch {hw['torch_version']}")


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>♻️ SmartSort AI — Tri de Déchets par Modèles de Fondation (DINOv3 / DINOv2 / CLIP)</h1>
        <p>ENSTA Bretagne · Majeure SOIA · Groupe 8 : Colin Ghanem &amp; Mohammad Swaydan · Dataset RealWaste (4 752 images, 9 classes)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 Tri en direct & Explicabilité",
        "⚔️ Duel DINOv3 vs CLIP Zero-Shot",
        "📊 Benchmark & Analyse Académique",
        "📚 Projet, Dataset & Méthodologie",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1 — Live Sorting & Explainability
# ---------------------------------------------------------------------------

with tab1:
    st.subheader("Inférence temps réel, détection d'incertitude et explicabilité visuelle")

    image, img_caption, true_class = select_image_widget("tab1")

    if image is None:
        st.info("Sélectionnez ou téléversez une image ci-dessus pour lancer l'analyse.")
    else:
        # Store active image in session state so Tab 2 can reuse it seamlessly
        st.session_state["active_image"] = image
        st.session_state["active_caption"] = img_caption
        st.session_state["active_true_class"] = true_class

        try:
            result = run_selected_model(
                selected_model_key,
                image=image,
                confidence_threshold=confidence_threshold,
                saliency_alpha=saliency_alpha,
            )
        except Exception as exc:
            st.error(f"Erreur lors de l'inférence avec `{selected_model_key}` : {exc}")
            result = None

        if result is not None:
            col_pred, col_chart = st.columns([1.05, 1.25], gap="large")

            with col_pred:
                st.markdown(
                    f"### Classe prédite : **{result.predicted_class_fr}** "
                    f"<span class='metric-pill'>{result.predicted_class}</span>",
                    unsafe_allow_html=True,
                )

                if true_class is not None:
                    if true_class == result.predicted_class:
                        st.success(f"Vérité terrain : **{true_class}** — Prédiction exacte ✅")
                    else:
                        st.warning(
                            f"Vérité terrain : **{true_class}** ({CLASS_LABELS_FR.get(true_class, true_class)}) "
                            f"— Divergence détectée ⚠️"
                        )

                render_recycling_badge(result.predicted_class)

                if result.needs_manual_sort:
                    st.markdown(
                        f"""
                        <div class="alert-manual">
                            ⚠️ Tri manuel recommandé — Confiance ({result.confidence * 100:.1f}%) inférieure au seuil configuré ({confidence_threshold * 100:.0f}%).
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                m1, m2, m3 = st.columns(3)
                m1.metric("Confiance", f"{result.confidence * 100:.1f}%")
                m2.metric("Entropie norm.", f"{result.normalized_entropy:.3f}")
                m3.metric("Latence", f"{result.latency_ms:.1f} ms")

            with col_chart:
                render_probability_chart(
                    result.probabilities,
                    threshold=confidence_threshold,
                    title=f"Probabilités — {result.model_label}",
                )

            # Visual Explainability Section
            st.divider()
            st.markdown("### 🧠 Explicabilité visuelle des représentations DINO")

            if result.saliency_overlay is not None and result.pca_rgb is not None:
                c1, c2, c3 = st.columns(3, gap="medium")
                with c1:
                    st.image(image, caption="1. Image originale", width="stretch")
                with c2:
                    st.image(
                        result.saliency_overlay,
                        caption="2. Carte de saillance (Similarité cosinus CLS → Patches)",
                        width="stretch",
                    )
                with c3:
                    st.image(
                        result.pca_rgb,
                        caption="3. PCA RGB des patch tokens (Segmentation émergente)",
                        width="stretch",
                    )
                st.caption(
                    "Sans aucune supervision par boîte englobante ni masque de segmentation, les patch tokens "
                    "du backbone auto-supervisé séparent naturellement le déchet de son arrière-plan (PCA 3 composantes) "
                    "et focalisent le token CLS sur les zones discriminantes du matériau."
                )
            else:
                st.info(
                    "Les cartes de saillance et la PCA RGB des patch tokens sont disponibles pour les modèles "
                    "DINOv3 et DINOv2 (sélectionnez DINOv3 ou DINOv2 dans la barre latérale)."
                )

            # k-NN Visual Retrieval Section
            st.divider()
            st.markdown("### 🔎 Voisins visuels les plus proches (k-NN dans l'espace latent 256-D)")

            index_data = get_cached_embeddings_index()
            if result.embedding_256d is None:
                st.info(
                    "La recherche k-NN 256-D est disponible avec le modèle **DINOv3 ViT-B/16 (Gelé + MLP 256-D)**."
                )
            elif selected_model_key != "dinov3_frozen":
                st.info(
                    "L'index k-NN (`embeddings_index.npz`) correspond à l'espace latent 256-D de **DINOv3 Frozen**. "
                    "Sélectionnez **DINOv3 ViT-B/16 (Gelé + MLP 256-D)** pour afficher les voisins les plus proches."
                )
            elif index_data is None:
                st.info(
                    "L'index d'embeddings (`experiments/outputs/exp_000_frozen_dinov3_base/embeddings_index.npz`) "
                    "n'est pas encore généré. Il apparaîtra automatiquement dès la fin de l'évaluation."
                )
            else:
                neighbors = retrieve_knn_neighbors(
                    result.embedding_256d,
                    index_data=index_data,
                    top_k=3,
                    workspace_root=PROJECT_ROOT,
                )
                if not neighbors:
                    st.info("Aucun voisin k-NN disponible pour cet embedding.")
                else:
                    cols = st.columns(len(neighbors), gap="medium")
                    for col, nb in zip(cols, neighbors):
                        with col:
                            nb_path = Path(nb["path"])
                            sim_pct = nb["similarity"] * 100.0
                            cname = nb["class_name"]
                            cfr = CLASS_LABELS_FR.get(cname, cname)
                            if nb_path.is_file():
                                st.image(
                                    Image.open(nb_path).convert("RGB"),
                                    width="stretch",
                                )
                            st.markdown(
                                f"**{cfr}** (`{cname}`)\n\n"
                                f"Similarité cosinus : **{sim_pct:.1f}%**"
                            )


# ---------------------------------------------------------------------------
# TAB 2 — Duel DINOv3 vs CLIP Zero-Shot
# ---------------------------------------------------------------------------

with tab2:
    st.subheader("⚔️ Duel en direct : DINOv3 (Spécialisé) vs CLIP Zero-Shot (Vocabulaire ouvert)")
    st.caption(
        "Comparez un modèle auto-supervisé spécialisé sur RealWaste (DINOv3 + MLP) face à un modèle "
        "vision-langage Zero-Shot (CLIP) pilotable en temps réel par des prompts textuels."
    )

    duel_img = st.session_state.get("active_image")
    duel_caption = st.session_state.get("active_caption", "")
    duel_true = st.session_state.get("active_true_class")

    use_other = st.checkbox(
        "Choisir une autre image pour le duel", value=(duel_img is None), key="duel_pick_other"
    )
    if use_other or duel_img is None:
        duel_img, duel_caption, duel_true = select_image_widget("tab2")

    if duel_img is None:
        st.info("Sélectionnez une image pour lancer le duel DINOv3 vs CLIP.")
    else:
        c_img, c_cfg = st.columns([1, 1.5], gap="large")
        with c_img:
            st.image(duel_img, caption=duel_caption or "Image du duel", width="stretch")

        with c_cfg:
            prompt_mode = st.radio(
                "Mode de prompts CLIP",
                options=[
                    "9 classes RealWaste (éditables)",
                    "Prompts libres personnalisés (Open-Vocabulary)",
                ],
                horizontal=True,
            )

            custom_prompts: dict[str, str] | list[str]
            if prompt_mode.startswith("9 classes"):
                edited_prompts: dict[str, str] = {}
                with st.expander("Personnaliser les 9 prompts CLIP (en temps réel)", expanded=False):
                    for cls_name in REALWASTE_CLASSES:
                        edited_prompts[cls_name] = st.text_input(
                            f"{cls_name} ({CLASS_LABELS_FR[cls_name]})",
                            value=DEFAULT_CLIP_PROMPTS[cls_name],
                            key=f"clip_prompt_{cls_name}",
                        )
                custom_prompts = edited_prompts
            else:
                default_free = "\n".join(
                    [
                        "a crushed aluminum soda can",
                        "a transparent plastic water bottle",
                        "a brown cardboard shipping box",
                        "organic fruit or vegetable kitchen scraps",
                        "a glass jar or glass bottle",
                        "crumpled white office paper",
                        "old cotton clothes or textile fabric",
                        "green leaves and garden vegetation",
                        "non-recyclable mixed landfill trash",
                    ]
                )
                raw_text = st.text_area(
                    "Entrez vos propres prompts (un par ligne) :",
                    value=default_free,
                    height=200,
                )
                custom_prompts = [line.strip() for line in raw_text.splitlines() if line.strip()]

        if st.button("🚀 Lancer le duel DINOv3 vs CLIP", type="primary"):
            st.session_state["run_duel"] = True

        if not st.session_state.get("run_duel", False):
            st.info(
                "Cliquez sur **🚀 Lancer le duel DINOv3 vs CLIP** pour exécuter la comparaison en direct "
                "(le modèle CLIP Zero-Shot n'est chargé qu'à la demande pour garder le démarrage instantané)."
            )
        else:
            col_dino, col_clip = st.columns(2, gap="large")

            dino_res: PredictionResult | None = None
            clip_res: PredictionResult | None = None

            with col_dino:
                st.markdown("#### 🦖 DINOv3 ViT-B/16 (Gelé + MLP)")
                if models_registry["dinov3_frozen"]["available"]:
                    try:
                        dino_clf = get_cached_vision_model("dinov3_frozen")
                        dino_res = dino_clf.predict(
                            duel_img,
                            confidence_threshold=confidence_threshold,
                            return_explainability=False,
                        )
                        st.metric(
                            "Prédiction DINOv3",
                            f"{dino_res.predicted_class_fr} ({dino_res.predicted_class})",
                            f"Confiance : {dino_res.confidence * 100:.1f}% · {dino_res.latency_ms:.1f} ms",
                        )
                        render_recycling_badge(dino_res.predicted_class)
                        top3 = sorted(
                            dino_res.probabilities.items(), key=lambda x: -x[1]
                        )[:3]
                        st.markdown("**Top-3 DINOv3 :**")
                        for name, p in top3:
                            st.progress(float(p), text=f"{CLASS_LABELS_FR.get(name, name)} ({name}) — {p * 100:.1f}%")
                    except Exception as exc:
                        st.error(f"Erreur DINOv3 : {exc}")
                else:
                    st.warning("Modèle DINOv3 non disponible.")

            with col_clip:
                st.markdown("#### 🔤 CLIP Zero-Shot (Sans entraînement sur RealWaste)")
                try:
                    clip_clf = get_cached_clip_model()
                    clip_res = clip_clf.predict(
                        duel_img,
                        prompts=custom_prompts,
                        confidence_threshold=confidence_threshold,
                    )
                    st.metric(
                        "Prédiction CLIP Zero-Shot",
                        clip_res.predicted_class_fr,
                        f"Confiance : {clip_res.confidence * 100:.1f}% · {clip_res.latency_ms:.1f} ms",
                    )
                    if clip_res.predicted_class in REALWASTE_CLASSES:
                        render_recycling_badge(clip_res.predicted_class)
                    top3_clip = sorted(
                        clip_res.probabilities.items(), key=lambda x: -x[1]
                    )[:3]
                    st.markdown("**Top-3 CLIP Zero-Shot :**")
                    for name, p in top3_clip:
                        label_disp = (
                            f"{CLASS_LABELS_FR[name]} ({name})"
                            if name in CLASS_LABELS_FR
                            else name
                        )
                        st.progress(float(p), text=f"{label_disp} — {p * 100:.1f}%")
                except Exception as exc:
                    st.error(f"Erreur CLIP : {exc}")

            # Side-by-side probability comparison when both use the 9 RealWaste classes
            if (
                dino_res is not None
                and clip_res is not None
                and isinstance(custom_prompts, dict)
            ):
                st.divider()
                comp_rows = []
                for cname in REALWASTE_CLASSES:
                    comp_rows.append(
                        {
                            "Classe": f"{CLASS_LABELS_FR[cname]}",
                            "DINOv3 (Spécialisé)": dino_res.probabilities.get(cname, 0.0) * 100.0,
                            "CLIP Zero-Shot": clip_res.probabilities.get(cname, 0.0) * 100.0,
                        }
                    )
                df_comp = pd.DataFrame(comp_rows).melt(
                    id_vars="Classe", var_name="Modèle", value_name="Probabilité (%)"
                )
                fig_duel = px.bar(
                    df_comp,
                    x="Classe",
                    y="Probabilité (%)",
                    color="Modèle",
                    barmode="group",
                    color_discrete_map={
                        "DINOv3 (Spécialisé)": "#059669",
                        "CLIP Zero-Shot": "#2563EB",
                    },
                    title="Comparaison directe des probabilités (DINOv3 vs CLIP Zero-Shot)",
                )
                fig_duel.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=20))
                st.plotly_chart(fig_duel, width="stretch")

            st.info(
                "**Enseignement clé :** CLIP Zero-Shot offre une flexibilité remarquable (0 image d'entraînement, "
                "catégories modifiables par texte en direct), tandis que DINOv3 adapté par une légère tête MLP "
                "(528k paramètres) capture finement les textures et matériaux spécifiques au tri industriel."
            )


# ---------------------------------------------------------------------------
# TAB 3 — Benchmark & Academic Analysis
# ---------------------------------------------------------------------------


EXPERIMENT_DISPLAY_NAMES: dict[str, str] = {
    "exp_001_clip_zeroshot": "CLIP Zero-Shot (ViT-B/16)",
    "exp_002_frozen_dinov2_base": "DINOv2 ViT-B/14 (Gelé + MLP)",
    "exp_000_frozen_dinov3_base": "DINOv3 ViT-B/16 (Gelé + MLP)",
    "exp_003_lora_dinov3_base": "DINOv3 ViT-B/16 + LoRA",
    "realwaste_mdpi_2023_inceptionv3": "InceptionV3 (RealWaste MDPI 2023)",
}


def _format_params(val: Any) -> str:
    if val is None or val == "—":
        return "—"
    if isinstance(val, (int, float)):
        return f"{int(val):,}".replace(",", " ")
    return str(val)


def _format_latency(item: dict[str, Any]) -> float | None:
    lat = item.get("avg_inference_ms")
    if lat is None:
        lat = item.get("latency_ms")
    if lat is None:
        return None
    try:
        return round(float(lat), 2)
    except Exception:
        return None


def _collect_benchmark_rows() -> list[dict[str, Any]]:
    """Aggregate metrics from benchmark_summary.json and individual eval_metrics.json files."""
    rows: list[dict[str, Any]] = []

    summary = read_json_cached(str(OUTPUTS_DIR / "benchmark_summary.json"))
    if isinstance(summary, dict):
        entries = summary.get("models") or summary.get("experiments") or summary.get("results")
        if isinstance(entries, list):
            for item in entries:
                raw_name = str(
                    item.get("experiment_name")
                    or item.get("name")
                    or item.get("model")
                    or item.get("experiment")
                    or item.get("model_id")
                    or "Modèle"
                )
                display_name = EXPERIMENT_DISPLAY_NAMES.get(raw_name, raw_name)
                rows.append(
                    {
                        "Modèle": display_name,
                        "Accuracy (%)": _to_pct(item.get("accuracy") or item.get("test_accuracy")),
                        "Macro-F1 (%)": _to_pct(item.get("macro_f1")),
                        "Weighted-F1 (%)": _to_pct(item.get("weighted_f1")),
                        "Top-2 Acc (%)": _to_pct(item.get("top2_accuracy")),
                        "Params entraînables": _format_params(item.get("trainable_params")),
                        "Latence (ms/img)": _format_latency(item),
                    }
                )
        elif isinstance(entries, dict):
            for name, item in entries.items():
                if not isinstance(item, dict):
                    continue
                display_name = EXPERIMENT_DISPLAY_NAMES.get(
                    name, str(item.get("display_name", name))
                )
                rows.append(
                    {
                        "Modèle": display_name,
                        "Accuracy (%)": _to_pct(item.get("accuracy") or item.get("test_accuracy")),
                        "Macro-F1 (%)": _to_pct(item.get("macro_f1")),
                        "Weighted-F1 (%)": _to_pct(item.get("weighted_f1")),
                        "Top-2 Acc (%)": _to_pct(item.get("top2_accuracy")),
                        "Params entraînables": _format_params(item.get("trainable_params")),
                        "Latence (ms/img)": _format_latency(item),
                    }
                )

    # Also scan individual experiment directories if summary is missing or incomplete
    exp_specs = [
        ("exp_001_clip_zeroshot", "CLIP Zero-Shot (ViT-B/16)", "0"),
        ("exp_002_frozen_dinov2_base", "DINOv2 ViT-B/14 (Gelé + MLP)", "527 881"),
        ("exp_000_frozen_dinov3_base", "DINOv3 ViT-B/16 (Gelé + MLP)", "527 881"),
        ("exp_003_lora_dinov3_base", "DINOv3 ViT-B/16 + LoRA", "822 793"),
    ]
    if not rows:
        for exp_folder, display_name, default_params in exp_specs:
            exp_dir = OUTPUTS_DIR / exp_folder
            m = read_json_cached(str(exp_dir / "eval_metrics.json"))
            if m is None:
                m = read_json_cached(str(exp_dir / "test_metrics.json"))
            if m is not None:
                rows.append(
                    {
                        "Modèle": display_name,
                        "Accuracy (%)": _to_pct(m.get("accuracy") or m.get("test_accuracy")),
                        "Macro-F1 (%)": _to_pct(m.get("macro_f1")),
                        "Weighted-F1 (%)": _to_pct(m.get("weighted_f1")),
                        "Top-2 Acc (%)": _to_pct(m.get("top2_accuracy")),
                        "Params entraînables": _format_params(m.get("trainable_params", default_params)),
                        "Latence (ms/img)": _format_latency(m),
                    }
                )

    # Always append literature baseline if not already present
    if not any("MDPI" in str(r["Modèle"]) or "Single" in str(r["Modèle"]) for r in rows):
        rows.append(
            {
                "Modèle": LITERATURE_BASELINE["model"],
                "Accuracy (%)": round(LITERATURE_BASELINE["accuracy"] * 100.0, 2),
                "Macro-F1 (%)": None,
                "Weighted-F1 (%)": None,
                "Top-2 Acc (%)": None,
                "Params entraînables": LITERATURE_BASELINE["trainable_params"],
                "Latence (ms/img)": None,
            }
        )

    return rows


def _to_pct(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f * 100.0 if f <= 1.0 else f, 2)
    except Exception:
        return None


with tab3:
    st.subheader("📊 Benchmark comparatif & Analyse des erreurs")

    bench_rows = _collect_benchmark_rows()
    df_bench = pd.DataFrame(bench_rows)

    st.markdown("#### 1. Tableau comparatif des modèles (Jeu de test RealWaste — 476 images)")
    st.dataframe(df_bench, width="stretch", hide_index=True)

    bench_png = OUTPUTS_DIR / "benchmark_comparison.png"
    col_b1, col_b2 = st.columns([1.15, 1.0], gap="large")
    with col_b1:
        # Interactive Plotly benchmark chart from available numbers
        plot_df = df_bench.dropna(subset=["Accuracy (%)"]).copy()
        if not plot_df.empty:
            fig_b = go.Figure()
            fig_b.add_trace(
                go.Bar(
                    name="Accuracy (%)",
                    x=plot_df["Modèle"],
                    y=plot_df["Accuracy (%)"],
                    marker_color="#059669",
                    text=plot_df["Accuracy (%)"].map(lambda x: f"{x:.2f}%"),
                    textposition="outside",
                )
            )
            if plot_df["Macro-F1 (%)"].notna().any():
                fig_b.add_trace(
                    go.Bar(
                        name="Macro-F1 (%)",
                        x=plot_df["Modèle"],
                        y=plot_df["Macro-F1 (%)"],
                        marker_color="#2563EB",
                        text=plot_df["Macro-F1 (%)"].map(
                            lambda x: f"{x:.2f}%" if pd.notna(x) else ""
                        ),
                        textposition="outside",
                    )
                )
            fig_b.update_layout(
                title="Accuracy & Macro-F1 sur RealWaste (Test)",
                barmode="group",
                yaxis_range=[0, 108],
                height=380,
                margin=dict(l=10, r=10, t=45, b=40),
            )
            st.plotly_chart(fig_b, width="stretch")
    with col_b2:
        if bench_png.is_file():
            st.image(str(bench_png), caption="Graphique de benchmark généré", width="stretch")
        else:
            st.info(
                "Le graphique `benchmark_comparison.png` sera affiché ici automatiquement dès la fin "
                "du pipeline de benchmark complet."
            )

    st.divider()
    st.markdown("#### 2. Matrice de confusion, F1 par classe & Courbes d'entraînement")

    exp_options = {
        "exp_000_frozen_dinov3_base": "DINOv3 ViT-B/16 (Gelé + MLP)",
        "exp_003_lora_dinov3_base": "DINOv3 ViT-B/16 + LoRA",
        "exp_002_frozen_dinov2_base": "DINOv2 ViT-B/14 (Gelé + MLP)",
        "exp_001_clip_zeroshot": "CLIP Zero-Shot",
    }
    chosen_exp = st.selectbox(
        "Sélectionner une expérience à inspecter",
        options=list(exp_options.keys()),
        format_func=lambda k: exp_options[k],
    )
    chosen_dir = OUTPUTS_DIR / chosen_exp

    c_cm, c_f1 = st.columns(2, gap="large")
    with c_cm:
        cm_path = chosen_dir / "confusion_matrix.png"
        if cm_path.is_file():
            st.image(str(cm_path), caption=f"Matrice de confusion — {exp_options[chosen_exp]}", width="stretch")
        else:
            st.info(f"Matrice de confusion non encore générée pour `{chosen_exp}`.")

    with c_f1:
        f1_path = chosen_dir / "per_class_f1.png"
        curves_path = chosen_dir / "training_curves.png"
        exp_eval = read_json_cached(str(chosen_dir / "eval_metrics.json"))

        if f1_path.is_file():
            st.image(str(f1_path), caption=f"F1 par classe — {exp_options[chosen_exp]}", width="stretch")
        elif exp_eval and isinstance(exp_eval.get("per_class"), dict):
            per_cls_rows = [
                {
                    "Classe": cname,
                    "F1 (%)": float(vals.get("f1-score", vals.get("f1", 0.0))) * 100.0,
                }
                for cname, vals in exp_eval["per_class"].items()
                if isinstance(vals, dict)
            ]
            if per_cls_rows:
                fig_f1 = px.bar(
                    pd.DataFrame(per_cls_rows).sort_values("F1 (%)"),
                    x="F1 (%)",
                    y="Classe",
                    orientation="h",
                    title=f"Score F1 par classe — {exp_options[chosen_exp]}",
                    color_discrete_sequence=["#059669"],
                )
                fig_f1.update_layout(xaxis_range=[0, 105], height=360)
                st.plotly_chart(fig_f1, width="stretch")
        elif curves_path.is_file():
            st.image(str(curves_path), caption=f"Courbes d'entraînement — {exp_options[chosen_exp]}", width="stretch")
        else:
            st.info(f"Métriques par classe / courbes non encore disponibles pour `{chosen_exp}`.")

    if (chosen_dir / "training_curves.png").is_file() and (chosen_dir / "per_class_f1.png").is_file():
        with st.expander("Voir les courbes d'entraînement (Loss & Accuracy)", expanded=False):
            st.image(str(chosen_dir / "training_curves.png"), width="stretch")

    st.divider()
    st.markdown("#### 3. Efficacité en données (Few-Shot Learning) & Espace Latent 2D (t-SNE)")

    c_fs, c_tsne = st.columns(2, gap="large")
    with c_fs:
        fs_png = OUTPUTS_DIR / "few_shot_curve.png"
        fs_json = read_json_cached(str(OUTPUTS_DIR / "few_shot_results.json"))
        if fs_png.is_file():
            st.image(
                str(fs_png),
                caption="Courbe Few-Shot : Accuracy / Macro-F1 selon le nombre d'exemples par classe",
                width="stretch",
            )
        elif fs_json is not None:
            st.json(fs_json)
        else:
            st.info(
                "Les résultats Few-Shot (`few_shot_curve.png` / `few_shot_results.json`) "
                "apparaîtront ici automatiquement dès leur génération."
            )

    with c_tsne:
        tsne_png = OUTPUTS_DIR / "exp_000_frozen_dinov3_base" / "embeddings_tsne.png"
        if tsne_png.is_file():
            st.image(
                str(tsne_png),
                caption="Projection t-SNE 2D des embeddings 256-D (DINOv3 Frozen — Jeu de test)",
                width="stretch",
            )
        else:
            st.info(
                "La visualisation t-SNE (`embeddings_tsne.png`) apparaîtra ici automatiquement "
                "dès la fin de l'évaluation de DINOv3."
            )

    st.divider()
    st.markdown("#### 4. Explorateur d'erreurs (Jeu de test RealWaste)")
    _, hard_samples = get_curated_test_samples()
    if not hard_samples:
        st.info(
            "L'explorateur d'erreurs s'activera automatiquement dès que `eval_metrics.json` "
            "ou `embeddings_index.npz` sera généré."
        )
    else:
        true_classes_present = sorted({s["true_class"] for s in hard_samples})
        filter_cls = st.selectbox(
            "Filtrer par classe réelle",
            options=["Toutes les classes"] + true_classes_present,
        )
        filtered = (
            hard_samples
            if filter_cls == "Toutes les classes"
            else [s for s in hard_samples if s["true_class"] == filter_cls]
        )
        st.caption(f"**{len(filtered)}** erreur(s) affichée(s) sur {len(hard_samples)} au total (jeu de test de 476 images).")

        max_show = min(len(filtered), 12)
        cols_per_row = 4
        for start in range(0, max_show, cols_per_row):
            row_cols = st.columns(cols_per_row, gap="medium")
            for col, item in zip(row_cols, filtered[start : start + cols_per_row]):
                with col:
                    p = Path(item["path"])
                    if p.is_file():
                        st.image(Image.open(p).convert("RGB"), width="stretch")
                    conf_str = (
                        f" · Conf: {float(item['confidence']) * 100:.1f}%"
                        if item.get("confidence") is not None
                        else ""
                    )
                    st.markdown(
                        f"**Vrai :** `{item['true_class']}`\n\n"
                        f"**Prédit :** `{item['pred_class']}`{conf_str}"
                    )


# ---------------------------------------------------------------------------
# TAB 4 — Project, Dataset & Methodology
# ---------------------------------------------------------------------------

with tab4:
    st.subheader("📚 Projet Académique — ENSTA Bretagne (SOIA · Groupe 8)")

    col_p1, col_p2 = st.columns([1.2, 1.0], gap="large")

    with col_p1:
        st.markdown(
            """
            ### 🎯 Problématique & Enjeux
            Le tri automatique des déchets en centre de tri fait face à une forte variabilité visuelle
            (déformations, salissures, éclairages, matériaux composites) et à un coût élevé d'annotation.
            Les CNN supervisés classiques nécessitent un ré-entraînement complet (tens of millions de paramètres)
            et généralisent difficilement hors distribution.

            Ce projet évalue l'apport des **Modèles de Fondation visuels et vision-langage** (**DINOv3**, **DINOv2**, **CLIP**) :
            - **Représentations auto-supervisées riches** (DINOv3 ViT-B/16 pré-entraîné sur LVD-1689M) permettant d'atteindre **>95 % d'accuracy** avec seulement **527 881 paramètres entraînables** (backbone gelé).
            - **Adaptation légère par LoRA** pour comparer le gel complet vs le fine-tuning paramétriquement efficace.
            - **Classification Zero-Shot (CLIP)** pour le tri à vocabulaire ouvert sans aucune donnée d'entraînement.
            - **Explicabilité intrinsèque** (PCA RGB des patch tokens, saillance CLS, recherche k-NN 256-D) et **détection d'incertitude** pour sécuriser le tri industriel.
            """
        )

        st.markdown(
            """
            ### 🗂️ Carte du Dataset — RealWaste
            - **Origine** : Whyte's Gully Waste and Resource Recovery facility, Wollongong, NSW, Australie.
            - **Volume** : **4 752 images** réelles en conditions de centre de tri, **9 classes**, résolution uniforme **524 × 524 px** (RGB JPEG, 0 image corrompue).
            - **Déséquilibre** : ratio max/min de **2,90×** (`Plastic`: 921 vs `Textile Trash`: 318).
            - **Référence** : Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. Information (MDPI), 14(12), 633.
            - **Licence** : `CC BY-NC-SA 4.0`
            - **Liens** :
              [Article MDPI (DOI 10.3390/info14120633)](https://www.mdpi.com/2078-2489/14/12/633) ·
              [Dépôt GitHub officiel](https://github.com/sam-single/realwaste) ·
              [UCI ML Repository (#908)](https://archive.ics.uci.edu/dataset/908/realwaste)
            """
        )

    with col_p2:
        df_dist = pd.DataFrame(
            [
                {
                    "Classe": f"{CLASS_LABELS_FR[k]} ({k})",
                    "Images": v,
                    "Filière": get_recycling_info(k)["short_bin"],
                }
                for k, v in REALWASTE_CLASS_COUNTS.items()
            ]
        ).sort_values("Images", ascending=True)
        fig_dist = px.bar(
            df_dist,
            x="Images",
            y="Classe",
            color="Filière",
            orientation="h",
            text="Images",
            title="Distribution des 4 752 images de RealWaste",
        )
        fig_dist.update_layout(height=400, margin=dict(l=10, r=20, t=45, b=20))
        fig_dist.update_traces(textposition="outside")
        st.plotly_chart(fig_dist, width="stretch")

    st.divider()
    st.markdown(
        """
        ### 🏗️ Architecture & Protocole Expérimental
        1. **Split stratifié sans fuite de données (`seed=42`)** : séparation stricte **80 % Train (3 800) / 10 % Validation (476) / 10 % Test (476)** *avant* toute augmentation.
        2. **Équilibrage du Train uniquement** : sur-échantillonnage à **1 200 images/classe** (10 800 au total) via 5 augmentations (`color`, `noise`, `blur`, `horizontal_flip`, `random_resized_crop` + rotation `[-20°, +20°]`). Validation et Test restent 100 % originaux.
        3. **Architecture 0 — DINOv3 Frozen + MLP 256-D** :
           - Backbone gelé : `facebook/dinov3-vitb16-pretrain-lvd1689m` (86M paramètres, mode `eval()`).
           - Tête entraînable : `Linear(768 → 512) → GELU → Dropout(0.2) → Linear(512 → 256) → LayerNorm(256) → Linear(256 → 9)` (**527 881 paramètres**, checkpoint de **2,02 Mo**).
           - Optimisation : AdamW (`lr=1e-3`, `wd=1e-4`), Cosine Annealing + Warmup 1 epoch, Label Smoothing `0.10`, FP16 AMP.
        4. **Comparaisons** : DINOv3 + LoRA (`peft`), DINOv2 ViT-B/14 Frozen, CLIP Zero-Shot (`ViT-B/32`), et courbe d'apprentissage Few-Shot.
        """
    )

    with st.expander("🔁 Commandes de reproductibilité (`uv`)", expanded=False):
        st.code(
            """# 1. Installer l'environnement
uv sync

# 2. Entraîner DINOv3 Frozen + MLP
uv run python -m experiments.train --config experiments/configs/exp_000_frozen_dinov3_base.yaml

# 3. Lancer la démonstration interactive SmartSort AI
uv run streamlit run app/streamlit_app.py
""",
            language="bash",
        )
