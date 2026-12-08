"""
Copie LITTÉRALE du prétraitement v2 (notebook `baseline/Baseline_cbvae.ipynb`) :
  - cellule « SCRIPT A » : constantes et `convert_wavs_to_mels` ;
  - cellule « data_pipeline.py » : `load_single_mel_npy` et `crop_or_pad_time`.
Ne sert qu'aux comparaisons (audit P7, tests sur données réelles). Ne pas modifier.
Seules différences : `WAV_DIR` / `NPY_DIR` sont des variables du module que l'appelant
remplace (les chemins Colab d'origine sont conservés comme valeurs par défaut), et
l'en-tête du bloc `if __name__ == "__main__"` est retiré.
"""

# ---------------------------------------------------------------------------
# Cellule « SCRIPT A » (copie littérale)
# ---------------------------------------------------------------------------
import os
import librosa
import numpy as np
from pathlib import Path
from typing import Optional

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION DU TRAITEMENT AUDIO
# ══════════════════════════════════════════════════════════════════════════════
WAV_DIR = "/content/drive/MyDrive/Data_augmentation/audio_wav"       # ⚠️ Dossier contenant tes audios originaux
NPY_DIR = "/content/drive/MyDrive/Data_augmentation/spectrogram_npy" # ⚠️ Dossier de destination des matrices

CLASSES = ["A_control", "A_path"]
SR = 16000          # Fréquence d'échantillonnage (16 kHz est standard pour la voix)
N_MELS = 128        # Nombre de bandes de fréquences (Correspond à IMG_H du VAE)
N_FFT = 1024        # Taille de la fenêtre d'analyse FFT
HOP_LENGTH = 256    # Décalage temporel entre chaque fenêtre

def convert_wavs_to_mels():
    os.makedirs(NPY_DIR, exist_ok=True)

    total_files = 0
    for cls in CLASSES:
        in_folder = os.path.join(WAV_DIR, cls)
        out_folder = os.path.join(NPY_DIR, cls)
        os.makedirs(out_folder, exist_ok=True)

        if not os.path.exists(in_folder):
            print(f"[ERREUR] Dossier source introuvable : {in_folder}")
            continue

        print(f"\n[EXTRACTION] Traitement de la classe : {cls}...")
        files = [f for f in os.listdir(in_folder) if f.lower().endswith(".wav")]

        for fname in files:
            wav_path = os.path.join(in_folder, fname)
            npy_path = os.path.join(out_folder, Path(fname).stem + ".npy")

            # 1. Charger l'audio
            y, sr = librosa.load(wav_path, sr=SR)

            # 2. Calculer le Mel Spectrogramme
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
            )

            # 3. Convertir l'énergie en Décibels
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)

            # 4. Sauvegarder la matrice brute (float32)
            np.save(npy_path, mel_db.astype(np.float32))
            total_files += 1

    print(f"\n[SUCCÈS] {total_files} fichiers convertis avec succès !")
    print(f"[SAUVEGARDE] Les fichiers .npy sont disponibles dans : {NPY_DIR}")


# ---------------------------------------------------------------------------
# Cellule « data_pipeline.py » (copie littérale des deux fonctions)
# ---------------------------------------------------------------------------
def load_single_mel_npy(npy_path: str, top_db: float = 80.0) -> np.ndarray:
    mel = np.load(npy_path)
    if mel.ndim != 2: raise ValueError(f"{npy_path} must be a 2D array.")
    mel = np.asarray(mel, dtype=np.float32)
    mel = np.nan_to_num(mel, nan=-top_db, neginf=-top_db, posinf=0.0)

    if mel.min() >= 0.0 and mel.max() <= 1.0:
        return mel.astype(np.float32)

    mel = np.clip(mel, -top_db, 0.0)
    mel = (mel + top_db) / top_db # Native [0, 1] normalization
    return mel.astype(np.float32)

def crop_or_pad_time(mel: np.ndarray, target_w: int, rng: Optional[np.random.Generator], train: bool) -> np.ndarray:
    width = mel.shape[1]
    if width > target_w:
        if train and rng is not None: left = int(rng.integers(0, width - target_w + 1))
        else: left = (width - target_w) // 2
        mel = mel[:, left:left + target_w]
    elif width < target_w:
        pad_total = target_w - width
        pad_left = pad_total // 2
        mel = np.pad(mel, pad_width=((0, 0), (pad_left, pad_total - pad_left)), mode="constant", constant_values=0.0)
    return mel.astype(np.float32)
