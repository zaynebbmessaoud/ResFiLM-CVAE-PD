# Générateur v3 : ResFiLM-CBVAE compact + perte calibrée

Module autonome `generator_v3/`. Il entraîne et audite le VAE sur les fenêtres de `preprocess_v3` et ne modifie ni
le code v2, ni `preprocess_v3`, ni la sélection, ni les règles figées. Écarts au cahier des charges :
`DEVIATIONS.md`, §8.

**État** : code (G0 à G6), tests et notebook Colab prêts. **Les entraînements de l'étape G7 n'ont pas encore été
exécutés** (pas de GPU en local) ; ils sont répartis sur 4 sessions Colab. Aucun résultat d'ablation n'est donc
donné ci-dessous : ils seront dans `generator_v3_out/ablation_report.md`, produit par le code.

## Commandes

```bash
python -m pytest -q generator_v3/tests                                   # 19 tests
python generator_v3/pipeline.py job --stage A --session 1 --n-sessions 4  # runs de l'étape attribués à la session
python generator_v3/pipeline.py decide --stage A                          # règle de décision (puis B, puis C)
python generator_v3/pipeline.py report                                    # ablation_report.md
python generator_v3/pipeline.py final --split-seed 0                      # splits 0 à 3 : NE PAS lancer sans accord
python tools/build_generator_v3_notebook.py                               # régénère Generator_v3_colab.ipynb
```

Sorties : `generator_v3_out/` (variable `GENERATOR_V3_OUT` ; sur Colab `Data_augmentation/generator_v3_out/`) :
`runs/<arch>_<loss>_s<seed>/` (`run_config.json`, `log.csv`, `best.pt`, `summary.json`, `audit_<run>.json`),
`decision_{A,B,C}.json`, `generator_v3_config.json` (gel), `ablation_report.md`.

Depuis Python : `load(ckpt)`, `encode(model, X, y)`, `decode(model, z, y)`, `generate(model, cls, N, mode, seed)`
(`generator_v3.api`).

## Exécution sur 4 sessions Colab

Un seul notebook, `Generator_v3_colab.ipynb` ; chaque compte change `SESSION` (1 à 4). Le dossier
`Data_augmentation/` est partagé (Éditeur) avec les 3 autres comptes, qui y ajoutent un raccourci dans « Mon
Drive ». Chaque session écrit seulement dans ses dossiers `runs/<run>/` ; la session 1 prend les décisions.

| Étape | Runs (session) | Décision |
|---|---|---|
| A | `legacy_legacy_s42` (1), `gap_legacy_s42` (2), `tpool_legacy_s42` (3) | `decide A` |
| B | `<tête>_l1_s42` (1), `<tête>_sigma_s42` (2), `<tête>_sigma_ms_s42` (3), `<tête>_sigma_ms_fb_s42` (4) | `decide B` |
| C | seed 42 (1, déjà fait), 43 (2), 44 (3) | `decide C` → gel |

Une session expirée reprend depuis `last.pt` (toutes les 5 époques) en relançant les mêmes cellules sur le même
compte. Le type de GPU est noté dans `summary.json`.

## Paramètres

| Élément | Valeur |
|---|---|
| Données | `build_windows(42, "train")`, sans `looped = 1` ; validation : 10 locuteurs (`GroupShuffleSplit`, `test_size` 0,125, graine 4242), 3 fenêtres régulières par enregistrement |
| Commun | `Embedding(2, 64)`, `FiLMResBlock`, `init_conv` 32, encodeur [64, 128, 256] → 256 × 16 × 16, dropout 0,10, latent 64, `BayesianLinear` |
| `legacy` | aplatissement 65 536 → Bayes 512 → Bayes 256 ; `fc_proj` 64 → 256·16·16 |
| `gap` | moyenne (H, W) → 256 → Bayes 256 ; décodeur compact 64 → 128·8·8, 4 blocs « up » 128→128→64→32→16, conv 16 → 1 |
| `tpool` | conv 1×1 256 → 64 + SiLU, moyenne et écart-type sur le temps → 2 048 → Bayes 256 ; décodeur compact |
| Optimisation | AdamW, lr 5e-4, weight decay 1e-4, clip 5, lot 32 ; arrêt précoce sur `val_nelbo` dès l'époque 30, patience 20, max 150 |
| β | cyclique, 4 cycles, rampe 0,9 ; β_max 5e-4 (`legacy`, `l1`), 1 (`sigma*`) |
| σ-VAE | σ_k analytique, σ_min 0,005 ; vues `pix` (1), `grad`, `pool2`, `pool4` (0,5) ; free bits λ = 0,1 nat |
| `val_nelbo` | σ_c = 0,05 pour toutes les configurations, reconstruction par μ, KL sans plancher ni KL_bayes |
| Audit | espace avg_pool2d(4), L2, même classe, 500 générés par classe et par mode, IC95 bootstrap B = 2000 |
| Éligibilité | AU ≥ 10 ; `near_copy_rate` ≤ 0,15 ; aucun NaN ; plancher σ_min ≤ 5 % des pas |

Nombre de paramètres (mesuré) :

| | total (avec ρ) | μ seul |
|---|---|---|
| v2 / `legacy` | 73 671 457 | 39 985 185 |
| `gap` | 2 550 769 | 2 484 977 |
| `tpool` | 3 484 721 | 2 960 177 |

Données du VAE, split 42 (mesuré) : 221 enregistrements, 80 locuteurs ; entraînement 970 fenêtres (70 locuteurs),
validation 81 fenêtres (10 locuteurs).

## v2 → v3

| Tag | v2 | v3 |
|---|---|---|
| [GEN-1] | tête de l'encodeur : 65 536 → Bayes 512 (67,11 M paramètres) | `tpool` (fréquence gardée, temps résumé) ou `gap` |
| [GEN-2] | `fc_proj` 64 → 65 536 (4,26 M) | 64 → 8 192 puis 4 blocs « up » |
| [GEN-3] | `smooth_l1` (½·MSE) + gradient L1 + β·KL, β_max 5e-4 (≈ 8,2 en échelle somme) | `l1` ou σ-VAE calibré (β_max 1), vues multi-échelles |
| [GEN-4] | — | free bits λ = 0,1 nat par dimension |
| [GEN-5] | 150 époques fixes, pas de validation | arrêt précoce sur `val_nelbo`, journal complet (KL, AU, σ_k, MSE, PSNR, SSIM) |
| [GEN-6] | interpolation de μ + seuillage des valeurs < 0,05 | `interp` sans seuillage, ou `prior` |
| [GEN-7] | aucun contrôle de copie | audit de quasi-copies et de diversité sur la validation |
| [GEN-8] | 240 recadrages + 4 copies SpecAugment, aucun locuteur de validation | fenêtres v3 sans `looped`, 10 locuteurs de validation |

## Résultats

Non exécutés pour l'instant. Après les étapes A, B, C : `generator_v3_out/ablation_report.md` (une ligne par run et
par mode) et `decision_{A,B,C}.json` (règle appliquée pas à pas).

## Limites connues

- `near_copy_rate` est mesuré dans un espace de pixels moyennés (32 × 32) : un générateur flou peut produire des
  échantillons proches de fenêtres d'entraînement sans en copier aucune. Le rapport `r` et la diversité aident à
  lire ce cas.
- La validation repose sur 10 locuteurs (81 fenêtres) : `val_nelbo` et `q5` sont bruités. Le choix de configuration
  s'appuie sur le split 42 seulement.
- Les vues `grad`, `pool2`, `pool4` de `sigma_ms` sont des régularisateurs : leur somme n'est pas une
  vraisemblance, et `KL_bayes` (moyenne par poids) n'est pas à l'échelle d'un ELBO bayésien complet.
- Sur GPU, deux exécutions avec la même graine peuvent différer légèrement selon le type de carte.

## Paragraphe « Générateur » pour l'article (à compléter après G7, avec les seuls chiffres mesurés)

Le générateur est un VAE conditionnel à blocs résiduels modulés par FiLM (latent de 64 dimensions). Il est entraîné
sur les fenêtres v3 des enregistrements non bouclés de l'entraînement : 970 fenêtres de 70 locuteurs, et 10 autres
locuteurs servent de validation. L'architecture et la perte ont été choisies d'après une règle fixée à l'avance,
appliquée sur cette seule validation, sans jamais consulter le test. La configuration retenue compte [N mesuré]
paramètres, contre 73,67 M (40,0 M sans les ρ) pour la version précédente. Elle est entraînée [perte retenue] avec
arrêt précoce, puis gelée pour les splits de confirmation. L'audit de mémorisation donne [near_copy_rate mesuré].

## Affirmations du papier à corriger

Ce que fait réellement le code v2, à confronter au texte du papier (le papier n'a pas été relu ici) :

- **Normalisation :** les dB sont rapportés au maximum de chaque fichier en v2, et à une plage fixe en v3 (voir `PREPROCESS_V3.md`).
- **Agrégation :** le v2 aplatit la carte 256 × 16 × 16 avant les couches bayésiennes, sans aucune mise en commun (pooling).
- **Étages :** l'encodeur a 3 blocs avec sous-échantillonnage après `init_conv`, et le décodeur 3 blocs « up » (v2).
- **Perte :** en v2, la perte est `smooth_l1` (soit ½·MSE sur [0, 1]) + gradient L1 + β·KL, avec β_max 5e-4 ; aucune vraisemblance calibrée.
- **Arrêt précoce :** il est absent du code v2 (150 époques fixes).
- **Génération :** en v2, les μ de deux fenêtres de la même classe sont interpolés, avec un bruit de 0,15, puis les valeurs inférieures à 0,05 sont mises à 0.
- **Nombre de paramètres :** 73,67 M au total, 40,0 M sans les ρ, dont 67,11 M dans la première couche bayésienne.
