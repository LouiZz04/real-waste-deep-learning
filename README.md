# SmartSort AI — Classification de Déchets par Modèles de Fondation (DINOv3, DINOv2, CLIP & LoRA)

**ENSTA Bretagne — Majeure SOIA (Systèmes d'Observation et d'Intelligence Artificielle)**  
**Groupe 8** : Colin Ghanem & Mohammad Swaydan  
**Sujet 5** : Modèles de fondation en vision par ordinateur (*DINOv2 / DINOv3, CLIP, adaptation PEFT/LoRA*)  
**Dataset** : [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) (Single et al., MDPI *Information*, 2023)

---

## 1. Problématique & Enjeux

Le tri sélectif en centre de valorisation repose sur l'identification rapide et fiable de flux de déchets hétérogènes, souvent froissés, souillés ou partiellement occlus. Les approches classiques par réseaux convolutifs (CNN) entraînés en *fine-tuning* complet (comme InceptionV3 sur RealWaste, **89,19 %** d'accuracy pour ~21,8 M de paramètres entraînables) se heurtent à trois verrous opérationnels :

1. **Coût d'annotation élevé** : collecter et étiqueter des milliers d'images par nouvelle catégorie de déchet est long et coûteux.
2. **Coût de calcul et d'adaptation** : ré-entraîner un backbone complet pour chaque site de tri est lourd à maintenir.
3. **Opacité et gestion de l'incertitude** : une ligne industrielle a besoin de savoir *pourquoi* un objet est classé ainsi et *quand* basculer un déchet ambigu vers un opérateur humain.

Ce projet évalue comment les **modèles de fondation visuels et vision-langage** (DINOv3, DINOv2, CLIP) répondent à ces enjeux :
- **Zero-Shot (CLIP)** : classification immédiate par prompts textuels sans aucune image d'entraînement.
- **Représentations auto-supervisées gelées (DINOv2 / DINOv3)** : entraînement d'une tête MLP légère (**527 881 paramètres**, soit **0,61 %** du réseau) atteignant **95,17 %** d'accuracy.
- **Adaptation PEFT / LoRA sur DINOv3** : ajout d'adaptateurs bas-rang (`r=8` sur `q_proj`/`v_proj`, **822 793 paramètres entraînables**, soit **0,95 %**) atteignant **96,43 %** d'accuracy (**+7,24 points** au-dessus de la référence CNN MDPI 2023).
- **Frugalité en données (Few-Shot)** : avec seulement **25 %** des données d'entraînement (950 images), DINOv3 gelé atteint **91,39 %** d'accuracy et surpasse déjà le CNN entraîné sur 100 % du dataset.

---

## 2. Fiche du Dataset — RealWaste

| Caractéristique | Valeur vérifiée |
| --- | --- |
| **Origine terrain** | Whyte's Gully Waste and Resource Recovery Facility, Wollongong, NSW, Australie |
| **Nombre d'images** | **4 752 images** (0 image corrompue, 0 doublon de nom de fichier) |
| **Nombre de classes** | **9 classes** de déchets réels |
| **Format & résolution** | 100 % JPEG RGB, résolution uniforme **524 × 524 px** |
| **Ratio de déséquilibre** | **2,90×** (classe majoritaire *Plastic* : 921 images ; classe minoritaire *Textile Trash* : 318 images) |
| **Découpage expérimental** | Stratifié **80 % / 10 % / 10 %** (`seed=42`) → **3 800 train / 476 val / 476 test** |
| **Protocole anti-fuite** | Split stratifié réalisé **strictement avant** toute augmentation ; les jeux validation et test restent 100 % réels et intacts |
| **Licence** | `CC BY-NC-SA 4.0` |

### Répartition par classe

| Classe (EN) | Traduction (FR) | Images | Part (%) |
| --- | --- | ---: | ---: |
| `Plastic` | Plastique | 921 | 19,38 % |
| `Metal` | Métal | 790 | 16,62 % |
| `Paper` | Papier | 500 | 10,52 % |
| `Miscellaneous Trash` | Déchets divers | 495 | 10,42 % |
| `Cardboard` | Carton | 461 | 9,70 % |
| `Vegetation` | Végétaux | 436 | 9,18 % |
| `Glass` | Verre | 420 | 8,84 % |
| `Food Organics` | Biodéchets alimentaires | 411 | 8,65 % |
| `Textile Trash` | Textiles | 318 | 6,69 % |
| **Total** | | **4 752** | **100,00 %** |

### Citation & Liens officiels

> Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. **Information** (MDPI), 14(12), 633. DOI : [`10.3390/info14120633`](https://doi.org/10.3390/info14120633)

- **Article MDPI** : https://www.mdpi.com/2078-2489/14/12/633
- **Dépôt GitHub officiel** : https://github.com/sam-single/realwaste
- **UCI ML Repository (ID 908)** : https://archive.ics.uci.edu/dataset/908/realwaste

---

## 3. Résultats du Benchmark & Étude Few-Shot

Toutes nos expériences sont évaluées sur exactement le même jeu de test stratifié de **476 images réelles non augmentées** (`seed=42`), sur NVIDIA GeForce RTX 3070 Laptop GPU (8 Go VRAM).

### Benchmark principal (jeu de test RealWaste, n = 476)

| Expérience | Modèle | Stratégie | Params entraînables | Test Acc. | Macro-F1 | Weighted-F1 | Top-2 Acc. | Latence (ms/img) | Erreurs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_001_clip_zeroshot` | `openai/clip-vit-base-patch16` | Zero-Shot CLIP (prompt ensembling, 0 image d'entraînement) | 0 (0,00 %) | 68,07 % | 65,35 % | 64,87 % | 81,30 % | 4,68 | 152 / 476 |
| *Baseline Littérature* | *InceptionV3 (MDPI 2023)* | *Fine-tuning CNN supervisé complet* | *21 800 000* | *89,19 %* | *—* | *—* | *—* | *—* | *—* |
| `exp_002_frozen_dinov2_base` | `facebook/dinov2-base` | Backbone ViT-B/14 gelé + tête MLP | 527 881 (0,61 %) | 94,12 % | 94,06 % | 94,13 % | 97,69 % | 5,62 | 28 / 476 |
| `exp_000_frozen_dinov3_base` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | Backbone ViT-B/16 gelé + tête MLP | 527 881 (0,61 %) | 95,17 % | 95,31 % | 95,20 % | 97,90 % | 5,47 | 23 / 476 |
| **`exp_003_lora_dinov3_base`** | **`facebook/dinov3-vitb16-pretrain-lvd1689m`** | **PEFT LoRA (`r=8`, `q_proj`/`v_proj`) + tête MLP** | **822 793 (0,95 %)** | **96,43 %** | **96,36 %** | **96,42 %** | **98,74 %** | **7,33** | **17 / 476** |

> **Gain clé de LoRA (`exp_003` vs `exp_000`)** : sur la classe la plus difficile (*Miscellaneous Trash*), le score F1 passe de **86,79 %** (DINOv3 gelé) à **93,07 %** (+6,28 pts), tandis que *Paper* atteint **99,01 %** et *Glass* **98,82 %** (100 % de rappel).

### Efficacité en données — Courbe Few-Shot (DINOv3 ViT-B/16 gelé, features non augmentées)

| Fraction du train | Images d'entraînement | Moy. images / classe | Val Acc. | Test Acc. | Macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 % | 37 | 4,1 | 69,75 % | 62,61 % | 61,76 % |
| 5 % | 190 | 21,1 | 83,40 % | 80,67 % | 79,90 % |
| 10 % | 381 | 42,3 | 86,55 % | 83,61 % | 83,70 % |
| **25 %** | **950** | **105,6** | **92,02 %** | **91,39 %** | **91,32 %** |
| 50 % | 1 899 | 211,0 | 93,70 % | 93,07 % | 93,10 % |
| 100 % | 3 800 | 422,2 | 95,80 % | 94,12 % | 94,16 % |

**Enseignement majeur** : avec seulement **25 %** des données annotées (950 images, ~106/classe), DINOv3 gelé atteint **91,39 %** d'accuracy test et dépasse déjà la baseline supervisée InceptionV3 de Single et al. (2023) entraînée sur 100 % du dataset (**89,19 %**).

---

## 4. Architecture & Explicabilité (SmartSort AI)

### Architectures entraînées
- **Tête MLP de projection (527 881 paramètres)** :
  `pooler_output (768)` → `Linear(768, 512)` → `GELU` → `Dropout(0.20)` → `Linear(512, 256)` → `LayerNorm(256)` → `Linear(256, 9)`.  
  La sortie intermédiaire **256-D normalisée** sert simultanément à la classification et à la recherche par similarité (k-NN) / visualisation t-SNE.
- **Adaptation PEFT / LoRA (822 793 paramètres au total)** :
  Injection d'adaptateurs bas-rang (`r=8`, `lora_alpha=16`, `lora_dropout=0.10`) sur les projections d'attention `q_proj` et `v_proj` de DINOv3 ViT-B/16, entraînés avec un taux d'apprentissage différencié (`2e-4` pour LoRA, `1e-3` pour la tête MLP) et augmentation à la volée (*on-the-fly*).

### Explicabilité & Sécurité industrielle (application Streamlit)
L'application `app/streamlit_app.py` combine 4 briques d'explicabilité temps réel :
1. **Carte de saillance CLS-Patch** : similarité cosinus entre le token `[CLS]` et la grille de patches spatiaux (14×14 pour DINOv3, 16×16 pour DINOv2, en ignorant dynamiquement les *register tokens*), superposée en palette `inferno`.
2. **Segmentation émergente par PCA RGB des patches** : projection SVD sur les 3 premières composantes principales des tokens spatiaux, révélant la structure objet/fond apprise sans aucune supervision de segmentation.
3. **Voisinage sémantique k-NN (Top-3 dans l'espace 256-D)** : recherche cosinus dans l'index des 3 800 images d'entraînement (`embeddings_index.npz`) pour justifier la décision par analogie visuelle.
4. **Détection d'incertitude & routage vers bac de tri** : calcul de la confiance maximale et de l'entropie de Shannon normalisée ; si la confiance passe sous le seuil réglable (défaut `0,70`), une alerte **« Tri manuel recommandé »** est déclenchée.

---

## 5. Structure du dépôt

```text
.
├── README.md                              # Ce document
├── pyproject.toml / uv.lock               # Environnement reproductible Python >= 3.14 (uv)
├── main.ipynb                             # Notebook initial d'EDA et d'augmentation PIL
├── app/
│   ├── inference.py                       # Chargeurs DINOv3/LoRA/DINOv2/CLIP, incertitude & bacs de tri
│   ├── explainability.py                  # Saillance CLS-Patch, PCA RGB des patches, k-NN 256-D
│   └── streamlit_app.py                   # Démo interactive SmartSort AI (4 onglets)
├── experiments/
│   ├── README.md                          # Documentation technique détaillée des expériences
│   ├── configs/                           # Configurations YAML (exp_000, exp_003)
│   ├── train.py                           # Entraînement DINOv3 gelé & DINOv3 + LoRA
│   ├── train_dinov2.py                    # Entraînement DINOv2 gelé (features cachées)
│   ├── clip_zeroshot.py                   # Évaluation CLIP Zero-Shot (prompt ensembling)
│   ├── few_shot.py                        # Étude d'efficacité en données (1% → 100%)
│   ├── evaluate.py                        # Métriques complètes, matrices de confusion, t-SNE, index k-NN
│   ├── build_summary.py                   # Agrégation benchmark_summary.json & benchmark_comparison.png
│   ├── tests/                             # Suite de tests unitaires (10 tests)
│   └── outputs/                           # Poids légers, métriques JSON, courbes et figures PNG
├── scripts/
│   └── package_submission.py              # Empaquetage propre Moodle (vérification limite <= 1 Go)
└── docs/
    └── soutenance_guide.md                # Trame 15 min, scénario démo 4 min, Q&A & checklist Moodle
```

---

## 6. Installation & Commandes `uv`

### Prérequis & installation
```bash
# Synchroniser l'environnement virtuel avec uv
uv sync

# (Pour télécharger DINOv3 si non présent dans le cache Hugging Face local)
uv run hf auth login
```

### Lancer les tests unitaires (10 tests)
```bash
uv run python -m unittest discover -s experiments/tests -v
```

### Lancer l'application de démonstration Streamlit
```bash
uv run streamlit run app/streamlit_app.py
```

### Reproduire l'évaluation et le benchmark
```bash
# Valider la configuration et les splits sans entraîner
uv run python -m experiments.train --config experiments/configs/exp_000_frozen_dinov3_base.yaml --validate-only

# Évaluer DINOv3 + LoRA (génère eval_metrics.json, confusion_matrix.png, per_class_f1.png, embeddings_tsne.png)
uv run python -m experiments.evaluate --config experiments/configs/exp_003_lora_dinov3_base.yaml

# Reconstruire le tableau comparatif global
uv run python -m experiments.build_summary
```

> Voir [`experiments/README.md`](experiments/README.md) pour les commandes complètes de `exp_000` à `exp_003` et `few_shot.py`.

### Générer l'archive de rendu Moodle (≤ 1 Go)
```bash
# Simulation sans écriture disque (vérifie la liste des fichiers et la taille totale <= 1,0 Go)
uv run python scripts/package_submission.py --dry-run

# Création effective de l'archive ZIP (code + résultats + 1 copie propre de realwaste-main/)
uv run python scripts/package_submission.py --output submission_groupe8_soia.zip

# Archive légère sans le dataset (si dépôt séparé)
uv run python scripts/package_submission.py --no-include-dataset --output submission_groupe8_code.zip
```
