# Guide de Soutenance — ENSTA Bretagne SOIA (Groupe 8)

**Projet** : SmartSort AI — Classification de déchets par modèles de fondation (*DINOv3, DINOv2, CLIP & LoRA*) sur **RealWaste**  
**Binôme** : Colin Ghanem & Mohammad Swaydan (Groupe 8 — Sujet 5 : Modèles de fondation)  
**Format total** : **13–15 min** de présentation + **4 min** de démo live Streamlit + **5 min** de questions du jury (~22–24 min).

---

## 1. Trame chronométrée de la présentation (14 min cible)

Découpée exactement selon les **5 points de la grille d'évaluation ENSTA Bretagne SOIA**, avec répartition équilibrée entre **Colin** (~7 min) et **Mohammad** (~7 min).

| Temps | Point de la grille SOIA | Intervenant | Contenu clé à dire | Figures à insérer sur les slides |
| --- | --- | --- | --- | --- |
| **0:00 – 2:00** *(2 min)* | **1. Contexte & application** | **Colin** | • Enjeu industriel du tri automatisé (déchets froissés, souillés, flux hétérogènes).<br>• Limites des CNN supervisés classiques : coût d'annotation, coût de ré-entraînement, opacité des décisions.<br>• Objectif du projet : passer d'une baseline CNN 2023 (**89,19 %**, 21,8 M params) à des modèles de fondation frugaux, explicables et prêts pour le tri assisté (**96,43 %**, 0,82 M params). | Slide titre + schéma pipeline SmartSort AI (Image → Modèle de fondation → Bac de tri + Alerte incertitude + Explicabilité). |
| **2:00 – 5:00** *(3 min)* | **2. Principe des modèles de fondation** | **Mohammad** | • **DINOv2 / DINOv3 (Meta)** : apprentissage auto-supervisé par *self-distillation* (student/teacher sur 1,69 Md d'images pour DINOv3 LVD-1689M). Pourquoi les patches encodent la géométrie et la matière sans aucun label.<br>• **CLIP (OpenAI)** : apprentissage contrastif image-texte → classification *Zero-Shot* par prompts.<br>• **Stratégies d'adaptation** : *Frozen backbone + MLP* (528 K params, 0,61 %) vs **PEFT / LoRA** (`r=8` sur `q_proj`/`v_proj`, 823 K params, 0,95 %). | Schéma comparatif des 3 paradigmes (Zero-Shot CLIP / Frozen MLP / PEFT LoRA) + architecture tête `768 → 512 → 256 → 9`. |
| **5:00 – 7:30** *(2 min 30)* | **3. Données RealWaste & protocole sans fuite** | **Colin** | • Provenance terrain : *Whyte's Gully Waste Facility* (Wollongong, Australie), Single et al. (MDPI *Information*, 2023, DOI `10.3390/info14120633`, licence `CC BY-NC-SA 4.0`).<br>• Audit qualité : **4 752 images**, 9 classes, **524×524 px** JPEG RGB, **0 corrompue**, ratio déséquilibre **2,90×** (Plastic 921 vs Textile 318).<br>• **Rigueur anti-fuite** : split stratifié **80/10/10** (`seed=42` → 3 800 / 476 / 476) effectué **avant** toute augmentation ; validation et test 100 % réels et intacts. Différence entre équilibrage offline (`exp_000`/`exp_002`, 10 800 train) et augmentation *on-the-fly* (`exp_003`). | Graphique de distribution des 9 classes (issu de `main.ipynb` ou Onglet 4 Streamlit) + schéma du split anti-fuite 80/10/10. |
| **7:30 – 11:30** *(4 min)* | **4. Simulations, Benchmark & Analyse des erreurs** | **Mohammad** (Benchmark & Few-Shot)<br>puis **Colin** (Erreurs & Explicabilité) | • **Progression du benchmark (test n=476)** : CLIP Zero-Shot **68,07 %** → InceptionV3 MDPI 2023 **89,19 %** → DINOv2 Gelé **94,12 %** → DINOv3 Gelé **95,17 %** → **DINOv3 + LoRA 96,43 %** (Macro-F1 **96,36 %**, Top-2 **98,74 %**, **17 erreurs / 476**, 7,33 ms/img sur RTX 3070).<br>• **Courbe Few-Shot** : dès **25 %** des données (950 images), DINOv3 atteint **91,39 %** et bat le CNN 2023 entraîné sur 100 %.<br>• **Analyse des erreurs** : *Miscellaneous Trash* est la classe pivot (F1 passe de **86,79 %** gelé à **93,07 %** avec LoRA, +6,28 pts) ; *Glass* 98,82 % et *Paper* 99,01 % (100 % rappel). Confusions résiduelles explicables visuellement (Food Organics vs Vegetation, Plastic vs Misc Trash).<br>• **Espace latent 256-D** : clusters bien séparés sur t-SNE. | • `experiments/outputs/benchmark_comparison.png`<br>• `experiments/outputs/few_shot_curve.png`<br>• `experiments/outputs/exp_003_lora_dinov3_base/confusion_matrix.png`<br>• `experiments/outputs/exp_003_lora_dinov3_base/per_class_f1.png`<br>• `experiments/outputs/exp_003_lora_dinov3_base/embeddings_tsne.png`<br>• `experiments/outputs/exp_003_lora_dinov3_base/training_curves.png` |
| **11:30 – 14:00** *(2 min 30)* | **5. Conclusion, limites & retour d'expérience (12–16h)** | **Colin & Mohammad** | • **Synthèse** : +7,24 pts sur la littérature avec 26× moins de paramètres entraînables et 4× moins de données nécessaires.<br>• **Limites honnêtes** : fond unique (tapis/surface RealWaste → *domain shift* en usine réelle), 1 objet par image (vs scène multi-objets nécessitant SAM/détection), latence LoRA (7,33 ms vs 5,47 ms gelé) et dépendance GPU pour le temps réel.<br>• **Perspectives** : couplage **SAM** (segmentation multi-objets sur convoyeur) + DINOv3-LoRA, quantification INT8/ONNX pour déploiement edge (Jetson).<br>• **Retour d'expérience (12–16h)** : valeur de l'approche incrémentale (`uv`, tests unitaires, évaluation reproductible, audit d'une fuite potentielle évitée entre `main.ipynb` et `experiments/data.py`). | Slide récapitulatif « Bilan, Limites & Perspectives SAM + Edge » + transition directe vers la démo live. |

---

## 2. Scénario pas-à-pas de la démo Streamlit (4 minutes chrono)

**Préparation 2 minutes avant le passage** :
```bash
uv run streamlit run app/streamlit_app.py
```
Ouvrir l'onglet navigateur en plein écran (`http://localhost:8501`), vérifier dans la barre latérale que le badge **🟢 GPU CUDA actif (RTX 3070)** est affiché et que le modèle actif est **`DINOv3 + LoRA (96.43%)`**.

### ⏱️ 0:00 – 1:15 · Onglet 1 : `🔍 Tri en direct & Explicabilité` (Cas nominal + Explicabilité)
1. **Action** : Sélectionner une image claire du jeu de test (ex. *Glass* ou *Cardboard* ou *Metal*).
2. **Montrer au jury** :
   - Le **badge de bac de tri français** (couleur + consigne) et la latence temps réel (~7 ms GPU).
   - Le graphique Plotly des probabilités avec la ligne de seuil (`0,70`).
   - Les **3 panneaux visuels** côte à côte : *Image originale* | *Carte de saillance CLS-Patch* (`inferno`, le modèle regarde l'objet et ignore le fond) | *PCA RGB des patches* (segmentation émergente sans aucune annotation de masque !).
   - Les **3 voisins les plus proches (k-NN 256-D)** issus des 3 800 images d'entraînement, prouvant la cohérence géométrique de l'espace latent.

### ⏱️ 1:15 – 2:10 · Onglet 1 : Détection d'incertitude (Sécurité industrielle)
1. **Action** : Basculer sur un **échantillon difficile / mal classé** (*Hard / Misclassified* du jeu de test, ex. *Miscellaneous Trash* ou *Food Organics*) et monter légèrement le curseur **« Seuil de confiance (Tri manuel) »** dans la barre latérale (ex. de `0,70` à `0,85`).
2. **Montrer au jury** :
   - L'apparition immédiate de l'alerte rouge **« Tri manuel recommandé »** avec l'entropie de Shannon normalisée.
   - Expliquer : *« En centre de tri, on préfère router 3 % d'objets ambigus vers un opérateur humain plutôt que contaminer une balle de verre ou de plastique. »*

### ⏱️ 2:10 – 3:15 · Onglet 2 : `⚔️ Duel DINOv3 vs CLIP Zero-Shot` (Open-Vocabulary)
1. **Action** : Cliquer sur l'onglet 2 (qui réutilise automatiquement l'image active) et lancer le duel CLIP Zero-Shot.
2. **Montrer au jury** :
   - Le contraste chiffré entre **DINOv3+LoRA** (spécialisé sur RealWaste, 96,43 %) et **CLIP Zero-Shot** (0 image d'entraînement, 68,07 %, confusions fréquentes sur *Miscellaneous Trash* ou plastiques froissés).
   - **Bonus « effet waouh » (20 sec)** : passer en mode **prompts libres (open-vocabulary)** et taper 3 catégories jamais vues à l'entraînement (ex. `dirty plastic bottle, crumpled aluminum can, organic compost`) pour illustrer la complémentarité unique de CLIP.

### ⏱️ 3:15 – 4:00 · Onglet 3 : `📊 Benchmark & Analyse Académique` (Preuve chiffrée)
1. **Action** : Ouvrir l'onglet 3 et survoler rapidement :
   - Le tableau comparatif global (CLIP 68,07 % → InceptionV3 89,19 % → DINOv2 94,12 % → DINOv3 95,17 % → **DINOv3+LoRA 96,43 %**).
   - La **courbe Few-Shot** (point d'inflexion à 25 % = 91,39 % > CNN 2023).
   - L'**explorateur d'erreurs** (17 erreurs seulement sur 476 images pour LoRA).
3. **Phrase de clôture** : *« Tout le benchmark, les 10 tests unitaires et cette démo sont reproductibles en une commande `uv` et empaquetés sous la limite Moodle de 1 Go. Nous sommes prêts pour vos questions. »*

---

## 3. 10 Questions pièges / probables du jury (5 min Q&A)

1. **Pourquoi ne pas avoir fait de *fine-tuning* complet de DINOv3 (86 M paramètres) plutôt que LoRA ?**
   > Sur seulement 3 800 images d'entraînement, débloquer 86 M de paramètres expose au sur-apprentissage catastrophique (*catastrophic forgetting*) et coûte beaucoup plus en VRAM/temps. Avec LoRA (`r=8` sur `q_proj`/`v_proj`), on n'entraîne que **822 793 paramètres (0,95 %)**, on préserve la généralisation visuelle de DINOv3 et on gagne **+1,26 pt** sur le backbone gelé (**96,43 %**), avec un adaptateur de seulement quelques Mo.

2. **Comment avez-vous garanti l'absence de fuite de données (*data leakage*) avec l'augmentation ?**
   > Dans `experiments/data.py`, `stratified_split` (80/10/10, `seed=42`) est exécuté **strictement avant** toute augmentation. Les 476 images de validation et les 476 images de test sont 100 % originales et ne subissent jamais d'augmentation. (Nous avions d'ailleurs identifié et corrigé ce risque présent dans le prototype initial `main.ipynb`.)

3. **Pourquoi comparer `exp_000` (10 800 images équilibrées offline) et `exp_003` LoRA (3 800 images avec augmentation *on-the-fly*) ?**
   > Avec un backbone gelé, équilibrer à 1 200 images/classe surcompense le ratio 2,90× pour la tête MLP. Avec LoRA (où le backbone est traversé avec gradients), l'augmentation *on-the-fly* sur les 3 800 images réelles évite de mémoriser des copies fixes et divise par ~3 le temps par époque tout en atteignant une meilleure généralisation (**96,43 %** vs 95,17 %).

4. **Pourquoi CLIP Zero-Shot n'obtient-il que 68,07 % alors que c'est un modèle de fondation célèbre ?**
   > CLIP est aligné sur des légendes web globales (objets propres et sémantiquement typiques), alors que RealWaste contient des déchets réels froissés, souillés et une classe fourre-tout (*Miscellaneous Trash*) difficile à décrire par un prompt textuel. En revanche, CLIP reste précieux en *open-vocabulary* pour détecter des sous-catégories jamais annotées.

5. **Quelle est la différence technique entre DINOv2 et DINOv3 qui explique le gain (+1,05 pt) ?**
   > DINOv3 (`vitb16-pretrain-lvd1689m`) est pré-entraîné sur un corpus beaucoup plus vaste et diversifié (1,69 milliard d'images vs 142 M pour DINOv2) avec des améliorations de distillation (notamment *Gram anchoring* pour éviter la dégradation des features denses de patches) et des *register tokens* intégrés, ce qui améliore la discrimination fine des textures (plastique vs verre vs métal).

6. **Que montre exactement la PCA RGB des patches dans votre démo ? Est-ce une vraie segmentation supervisée ?**
   > Non, aucune supervision de segmentation n'a été utilisée ! On extrait les tokens spatiaux (14×14 = 196 patches pour DINOv3, après avoir retiré le token `[CLS]` et les *register tokens*) et on projette leurs vecteurs 768-D sur les 3 premières composantes principales (SVD) mappées sur R, G, B. Le fait que l'objet se détache nettement du fond démontre la qualité géométrique émergente des représentations DINOv3.

7. **Pourquoi `exp_000` atteint-il 100 % d'accuracy sur le train dès l'époque 8 ? N'est-ce pas du sur-apprentissage ?**
   > La tête MLP mémorise effectivement le train (loss proche du plancher théorique `0,4847` dû au `label_smoothing=0,10` sur 9 classes), mais la validation et le test continuent de bien généraliser (`96,22 %` val, `95,17 %` test) car le backbone 86 M est gelé et régularise fortement la représentation. L'*early stopping* arrête l'entraînement avant toute dégradation.

8. **Comment gérez-vous le déséquilibre des classes (ratio 2,90×) dans l'évaluation ?**
   > Nous ne rapportons pas uniquement l'accuracy globale : nous suivons le **Macro-F1** (poids égal pour chaque classe, même *Textile Trash* à 32 images test), le **Weighted-F1**, la matrice de confusion complète et le F1 par classe. Pour `exp_003` LoRA, le Macro-F1 (**96,36 %**) est quasiment identique à l'accuracy (**96,43 %**), prouvant l'absence de biais vers les classes majoritaires.

9. **Votre système fonctionnerait-il tel quel sur un vrai tapis roulant multi-objets ?**
   > Pas directement : RealWaste contient un objet centré par image sur un fond homogène. En production sur convoyeur, il faudrait ajouter un détecteur/segmenteur en amont (ex. **SAM 2** ou YOLO open-vocabulary) pour découper chaque objet, puis envoyer chaque crop à notre classifieur DINOv3-LoRA (~7,3 ms/objet, soit >130 objets/s sur GPU).

10. **Pourquoi avoir intégré un seuil de confiance et l'entropie de Shannon ?**
    > En tri industriel, une erreur coûte cher (déclassement d'un lot recyclé). En combinant la probabilité maximale (`max p`) et l'entropie normalisée $H(p)/\log(9)$, on identifie les cas ambigus (souvent *Miscellaneous Trash* ou objets composites) pour déclencher un **tri manuel assisté** — et avec une Top-2 Accuracy de **98,74 %**, la bonne classe est presque toujours dans les deux premières propositions.

---

## 4. Checklist de dépôt Moodle (24h post-soutenance, ≤ 1 Go)

- [ ] **Tests unitaires verts** : `uv run python -m unittest discover -s experiments/tests -v` (10/10 PASS).
- [ ] **Application Streamlit vérifiée** : `uv run streamlit run app/streamlit_app.py` (4 onglets fonctionnels, aucune erreur).
- [ ] **Simulation d'empaquetage** : `uv run python scripts/package_submission.py --dry-run` (vérifier `[OK] Fits safely within Moodle 1.0 GB limit`).
- [ ] **Génération de l'archive finale** : `uv run python scripts/package_submission.py --output submission_groupe8_soia.zip`.
- [ ] **Vérifications obligatoires avant upload Moodle** :
  - [ ] Taille du `.zip` strictement **≤ 1,0 Go** (~670–700 Mo avec 1 copie propre de `realwaste-main/`).
  - [ ] Absence garantie de `.venv/`, `.git/`, `realwaste.zip` (doublon), `__pycache__/`, `.pytest_cache/`.
  - [ ] Présence des fichiers clés : `README.md`, `pyproject.toml`, `uv.lock`, `main.ipynb`, `app/`, `experiments/` (dont `outputs/` avec tous les JSON, PNG et poids légers `best_head.pt` + `lora_adapter/`), `scripts/package_submission.py`, `docs/soutenance_guide.md`.
  - [ ] Slides de soutenance (PDF) déposés sur Moodle dans les 24h suivant la présentation.
