# Prétraitement v3 : WAV → spectrogrammes mel (voyelle /a/, PC-GITA)

Module autonome `preprocess_v3/`. Il ne modifie ni le VAE, ni la sélection, ni les notebooks. Sorties dans
`spectrogram_v3/`. Tous les nombres de ce document viennent des exécutions (`manifest_v3.csv`,
`preprocess_v3_config.json`, `audit_report_v3.md`).

## Commandes

Depuis la racine du dépôt, avec l'environnement conda `cbvae` :

```bash
python preprocess_v3/preprocess_v3.py init-config          # une seule fois (déjà fait, fichier versionné)
python preprocess_v3/preprocess_v3.py extract              # WAV -> spectrogram_v3/mel_db/ + manifest_v3.csv
python preprocess_v3/preprocess_v3.py calibrate-range      # DB_MIN / DB_MAX sur le train du split 42, puis gel
python preprocess_v3/preprocess_v3.py splits               # splits_v3.json (42, 0, 1, 2, 3)
python preprocess_v3/preprocess_v3.py build-windows --split-seed 42 --role train
python preprocess_v3/preprocess_v3.py build-windows --split-seed 42 --role test
python preprocess_v3/preprocess_v3.py audit                # audit_report_v3.md / .json
python -m pytest -q preprocess_v3/tests
```

Sur une autre machine (Colab), la config versionnée est déjà gelée : `calibrate-range` recalcule alors la plage
pour **contrôle** seulement (mêmes 240 enregistrements, écart ≤ 0,05 dB), garde la plage gelée et valide le
manifeste ; sinon il s'arrête. `--force` recalibre (à ne pas faire pour les splits de confirmation).

**Colab** : [Preprocess_v3_colab.ipynb](../Preprocess_v3_colab.ipynb), généré par
`python tools/build_preprocess_v3_notebook.py` (à relancer après toute modification du module). Les WAV sont lus
dans `MyDrive/Data_augmentation/audio_wav/A_control/` et `.../A_path/` (ou décompressés depuis `A_control.zip` et
`A_path.zip` placés dans `audio_wav/`) ; les sorties vont dans `MyDrive/Data_augmentation/spectrogram_v3/`.

Options communes : `--wav-dir` (défaut `audio_wav/`), `--out` (défaut `spectrogram_v3/`), `--config`.
Depuis Python : `build_windows(split_seed, role, K, window_seed)` et `make_train_test_tensors(split_seed)`.

## Paramètres (figés dans `preprocess_v3_config.json`)

| Étape | Valeur |
|---|---|
| Lecture | `soundfile`, flottant 64 bits, mono (moyenne des canaux), fréquence native (44,1 kHz pour les 300 fichiers) |
| Signal | moyenne soustraite → `resample_poly` 160/441 → 16 kHz → Butterworth passe-haut ordre 4, 50 Hz, `sosfiltfilt` → gain unique pour un RMS de −26 dBFS (sans écrêtage) |
| Enregistrement court (`n_frames` < 128) | signal prolongé par lui-même, fondu enchaîné à puissance égale de 40 ms, jusqu'à 16 256 échantillons (128 trames) ; `looped = 1` |
| Mel | `n_fft` 1024, saut 128 (8 ms), Hann, `center=True`, `pad_mode='constant'`, 128 bandes, 0 à 8 000 Hz, puissance 2, `norm='slaney'`, `htk=False` ; 0 filtre vide sur 128 |
| dB | `10·log10(max(S, 1e-10))`, référence fixe 1, pas de `top_db` |
| Plage dB | `DB_MIN` = −72,1301 dB (p0,1), `DB_MAX` = 10,5020 dB (p99,9), sur les 240 enregistrements d'entraînement du split 42 (11 686 528 valeurs) ; `(dB − DB_MIN)/(DB_MAX − DB_MIN)` écrêté à [0, 1] |
| Fenêtres | W = 128 trames (1,024 s) ; marge `m = min(12, (n_frames − 128)//2)` ; entraînement K = 5 départs aléatoires, test K = 3 départs régulièrement espacés |
| Graines | `default_rng([seed, crc32(recording_id)])` |

Percentiles de calibration (dB) : p0,1 = −72,130 ; p1 = −64,361 ; p50 = −31,012 ; p99 = 5,291 ; p99,9 = 10,502.

Hachages : `spec_hash` = `0a028a3333c37f9bbf54faff961b13e233079a7d6ef46ba64f54a37cf3032657` (paramètres) ;
`full_hash` = `f79b486278f9f0e3c3085bf9677c26adf062f2fb675e453a66ace3b8b1dc8cf7` (paramètres + plage dB, gelé).
`build-windows`, `splits` et `audit` refusent de s'exécuter si la config a été modifiée sans recalcul du hash ou
si son hash complet diffère de celui du manifeste.

## v2 → v3

| Tag | v2 | v3 |
|---|---|---|
| [V3-1] | `crop_or_pad_time` : recadrage ou **remplissage par zéros** à 128 trames | fenêtres réelles de 128 trames, sans zéros ni redimensionnement temporel |
| [V3-2] | saut 256 (128 trames ≈ 2,05 s) | saut 128 (128 trames = 1,024 s) |
| [V3-3] | `power_to_db(ref=np.max)`, `top_db` 80, puis `(dB + 80)/80` | niveau par RMS du fichier, dB à référence fixe, plage gelée sur le split 42 |
| [V3-4] | `librosa.load(sr=16000)` implicite | lecture native, continue, `resample_poly`, passe-haut 50 Hz |
| [V3-5] | 1 recadrage + 4 copies SpecAugment (entraînement) | K = 5 fenêtres réelles (entraînement), K = 3 (test), sans SpecAugment |
| [V3-6] | spectrogramme complété par des zéros | signal bouclé avec fondu enchaîné |
| [V3-7] | recadrage jusqu'aux bords | marge de 12 trames (≈ 0,1 s) au début et à la fin |
| [V3-8] | paramètres librosa implicites | tous explicites |

## Valeurs calculées (300 enregistrements, 100 locuteurs, 3 par locuteur, aucun commun aux deux classes)

| | HC | PD |
|---|---|---|
| Durée médiane (min / max) | 1,798 s (0,678 / 20,222) | 2,686 s (0,489 / 17,910) |
| Complétés par des zéros en v2 | 84 / 150 | 49 / 150 |
| Courts en v3, donc bouclés | 14 / 150 | 10 / 150 |
| ≥ 2 fenêtres disjointes | 62 | 93 |
| Un seul départ admissible (K fenêtres identiques) | 25 | 13 |

20 locuteurs ont au moins un enregistrement court, aucun n'en a 3. Split 42 : entraînement 240 (126 HC / 114 PD,
1 200 fenêtres), test 60 (24 HC / 36 PD, 20 locuteurs, 180 fenêtres). Aucune colonne entièrement nulle dans ces
fenêtres.

AUC par locuteur (PD > HC), IC95 bootstrap sur les locuteurs (B = 2000) :

| Variable | AUC | IC95 |
|---|---|---|
| largeur voisée v2 | 0,643 | [0,537 ; 0,745] |
| durée moyenne | 0,615 | [0,502 ; 0,728] |
| crête brute | 0,626 | [0,517 ; 0,742] |
| RMS brut | 0,616 | [0,502 ; 0,731] |
| drapeau `looped` | 0,462 | [0,384 ; 0,538] |
| niveau moyen des fenêtres v3 (dB, moyenne des 3) | 0,603 | [0,494 ; 0,714] |
| niveau moyen de la 1re fenêtre v3 (dB) | 0,652 | [0,543 ; 0,758] |

## Limites connues

- Une fenêtre de 1,024 s couvre 4 à 6 cycles d'un tremblement de 4 à 6 Hz et ne représente pas les modulations
  plus lentes qu'environ 2 Hz.
- La largeur du bloc voisé n'est plus visible, mais le **niveau** des fenêtres reste lié à la classe (AUC 0,603 à
  0,652 selon la fenêtre) : la normalisation porte sur le RMS de tout le signal, pas de chaque fenêtre.
- 38 enregistrements n'offrent qu'un départ : leurs K fenêtres sont identiques (65 enregistrements d'entraînement
  du split 42 sur 240 ont moins de 5 fenêtres distinctes). Les métadonnées `n_distinct` permettent de les repérer.
- Les 24 enregistrements bouclés contiennent une répétition du même signal (fondu de 40 ms) : `looped` est fourni
  dans les métadonnées. Son AUC par locuteur est de 0,462.
- La plage dB est apprise sur le split 42 et appliquée telle quelle aux splits 0 à 3.

## Paragraphe « Prétraitement » pour l'article

Les 300 enregistrements de la voyelle /a/ (100 locuteurs, 3 enregistrements chacun, 44,1 kHz) ont été centrés,
rééchantillonnés à 16 kHz, filtrés par un passe-haut de Butterworth d'ordre 4 à 50 Hz (phase nulle) et normalisés
à un RMS de −26 dBFS. Les spectrogrammes mel (128 bandes de 0 à 8 kHz, FFT de 1 024 points, saut de 8 ms) ont été
convertis en dB avec une référence fixe, puis ramenés à [0, 1] avec une plage unique (−72,13 à 10,50 dB, percentiles
0,1 et 99,9) calculée sur les seuls enregistrements d'entraînement du split de calibration. Chaque enregistrement
fournit le même nombre de fenêtres de 1,024 s (5 en entraînement, 3 en test), tirées à au moins 12 trames des bords ;
les 24 enregistrements plus courts qu'une fenêtre (14 contrôles, 10 patients) ont été prolongés par répétition du
signal avec un fondu enchaîné de 40 ms au lieu d'un remplissage par des zéros, qui concernait 133 enregistrements
sur 300 dans la version précédente. Aucune augmentation n'est appliquée aux spectrogrammes réels.
