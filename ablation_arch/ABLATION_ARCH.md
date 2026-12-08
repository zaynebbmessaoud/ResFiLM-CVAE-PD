# Ablation d'architecture du générateur (ResFiLM-CVAE) — cahier des charges

**Statut : exploratoire, déclarée avant exécution.** Ce protocole est fixé dans `ablation_arch/config.py`
(`ABL_PARAMS`) et gelé par `freeze_ABL.json` (phase A0) avant tout entraînement. Le modifier après avoir vu un
résultat est interdit ; un écart va dans `DEVIATIONS.md`, section « Ablation d'architecture ».

## 0. Règles permanentes

1. **Aucun locuteur de test n'est lu.** Les rôles viennent de `folds.json` de la CV (hash `81d8ba22…`, recalculé
   en A0 depuis le manifeste et comparé). Seuls les 70 locuteurs d'entraînement (entraînement du générateur) et les
   10 de validation (mesures) de chaque pli sont chargés, par `RealCVSource.vae_data()`, qui refuse tout locuteur
   de test.
2. **Aucune décision ne se prend sur un test.** Toutes les mesures sont faites sur la validation.
3. Les analyses A (v3) et B (CV) ne sont pas touchées : aucun fichier de `preprocess_v3/`, `generator_v3/`,
   `downstream_v3/`, `downstream_v3_cv/`, `cbvae_core.py`, `frozen_rules.json` n'est modifié (empreintes avant /
   après chaque phase). Les variantes sont construites par substitution de modules, sans réécrire le code gelé.
4. Aucun chiffre inventé ; un bras qui échoue (NaN, plancher, AU < 10, audit non apparié) est rapporté tel quel,
   sans nouvelle graine.
5. La couche bayésienne de la tête de l'encodeur n'est pas ablatée ici (elle n'est pas sur le chemin de
   génération en mode `prior` ; son étude relève d'un travail séparé). Elle est présente, inchangée, dans tous
   les bras.

## 1. Bras (un composant retiré du modèle complet à la fois)

| Bras | Modification | Critère principal | Sens prévu (Full − bras) |
|---|---|---|---|
| `full` | ResFiLM-CVAE gelé (tpool, l1), modules d'origine | référence | — |
| `nofilm` | blocs résiduels BN + SiLU **sans FiLM** ; conditionnement par concaténation : plan constant égal au label en 2e canal d'entrée de l'encodeur ; plongement de classe (64) concaténé à z avant `fc_proj` | `swap_r` : corrélation entre Δ_swap (même z décodé avec c = 1 et c = 0) et Δ_réel | > 0 |
| `nores` | raccourci de chaque bloc supprimé (FiLM conservé) | `val_nelbo` | < 0 |
| `nonn` | `ConvTranspose2d(k=4, s=2, p=1)` dans la branche principale et `ConvTranspose2d(k=2, s=2)` dans le raccourci, au lieu de `nearest` | `cb_ratio` (indice de damier généré / réel) | < 0 |
| `nograd` | `grad_weight = 0` (modèle identique à `full`) | `sharp_ratio` (netteté générée / réelle) | > 0 |
| `nofilm_nores` (option) | les deux retraits | descriptif (interaction), pas de décision | — |

## 2. Entraînement (égalité entre bras)

- 5 plis de la CV, 70 locuteurs d'entraînement par pli, mêmes fenêtres (graine 4244), mêmes exclusions des
  bouclés que X1 ; graine du modèle 42 ; AdamW 5e-4, wd 1e-4, clip 5, lot 32 ; perte l1 (+ gradient sauf
  `nograd`), β cyclique (4 cycles, 150 époques, β_max 5e-4).
- Protocole `cycle_end_v1` appliqué **à chaque bras, y compris `full`** : 150 époques, un candidat par fin de
  plateau, score = moyenne de `val_nelbo` sur le plateau (validation du pli), choix du score minimal.
- Contrôles durs enregistrés (pas d'arrêt) : aucun NaN, plancher ≤ 5 %, AU ≥ 10.
- Audit A1 inchangé (`null_audit_after_training`) sur la validation du pli, modes prior et interp.

## 3. Mesures (validation seulement, pool entier, jamais d'échantillons sélectionnés)

Génération `prior`, 1000 échantillons par classe, z communs à tous les bras (graine 7000 + 10·pli + classe).

| Mesure | Définition |
|---|---|
| `val_nelbo`, `val_mse`, `val_ssim`, `val_au` | reconstruction des fenêtres de validation par μ (point retenu) |
| `nc_star`, statut A1 | audit A1, mode prior |
| `sharp_ratio` | netteté moyenne (|différences premières|, deux axes) générée / réelle de validation |
| `cb_ratio` | part de l'énergie spectrale 2D (hors composante continue) aux lignes et colonnes de fréquence ±32/128 et 64/128 (fréquences de pas des suréchantillonnages), générée / réelle de validation |
| `contrast_r`, `contrast_rho` | Δ_syn (pool) contre Δ_réel (fenêtres d'entraînement du pli) : corrélation et rapport de normes des profils de bandes moyennés dans le temps |
| `swap_r`, `swap_rho` | même z (1000) décodé avec c = 1 et c = 0 : Δ_swap moyen contre Δ_réel |
| `tstr_auc` | régression logistique (L2, C = 1, standardisation) sur moyenne et écart-type par bande (256 variables), entraînée sur les 2000 échantillons, AUC au niveau du locuteur sur les fenêtres de validation |
| `lpips_cross` | LPIPS moyen d'un sous-ensemble (200 par classe) aux fenêtres de validation de la classe |
| `params` | nombre de paramètres (total, μ seul) |

## 4. Statistiques et règle de décision (fixées avant exécution)

- Différence appariée Full − bras dans chaque pli, moyennée sur les 5 plis.
- IC95 : bootstrap percentile (B = 2000, graine 4245) ; à chaque tirage, dans chaque pli, rééchantillonnage des
  locuteurs de validation (cluster) et des échantillons générés (indices communs aux bras, puisque les z sont
  communs), puis moyenne sur les plis. Δ_réel (entraînement) n'est pas rééchantillonné.
- **Composant soutenu** si (i) l'IC95 de la différence sur son critère principal est entièrement du côté prévu
  et (ii) la différence ponctuelle est du côté prévu dans au moins 4 plis sur 5. Sinon **non soutenu**. Si le
  bras n'a pas pu être entraîné ou mesuré dans au moins 4 plis : **non évaluable** (échec rapporté).
- Toutes les autres mesures sont descriptives (IC95, sans décision), sans correction de multiplicité.

## 5. Phases

| Phase | Contenu | Durée (T4) |
|---|---|---|
| A0 | porte de hachage, `folds.json` recalculé et comparé, `freeze_ABL.json` | < 1 min |
| A1 | entraînement + audit A1 : 5 bras × 5 plis (+ option) | ≈ 13 min par run, ≈ 5,5 h |
| A2 | mesures par run | ≈ 3 min par run, ≈ 1,3 h |
| A3 | statistiques, décisions, figures, rapport `report_ablation_arch.md` | < 5 min |
