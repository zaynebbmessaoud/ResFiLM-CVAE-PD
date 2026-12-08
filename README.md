# ResFiLM-CVAE: shortcut-controlled evaluation of VAE augmentation for Parkinson's disease speech

Code for the article *Does VAE Augmentation Improve Speech-Based Parkinson's Disease Detection? A
Shortcut-Controlled Evaluation*. Code comments and the protocol notes (`*.md` in the packages) are in French.

## Contents

| Path | Role in the article |
|---|---|
| `preprocess_v3/` | Fixed-window Mel-spectrograms and cue audit (RQ1) |
| `generator_v3/` | ResFiLM-CVAE, training, blur-matched near-copy audit, amendments A1-A3 (RQ2, RQ3) |
| `cbvae_core.py`, `frozen_rules.json` | Sample selection (RQ4) |
| `downstream_v3/` | Gates, scenarios S0-S6b, classifiers, floors, freeze, speaker bootstrap (RQ5) |
| `ablation_arch/` | Component ablation (RQ2) |
| `downstream_v3_cv/` | Five-fold speaker partition used by the ablation |
| `posthoc/` | Post hoc contrasts of the logistic regression |
| `frozen/` | Frozen configurations, amendments, and freeze files |
| `results/` | Aggregate results reported in the article |

The unaudited comparison (Protocol N) is not included.

## Data

PC-GITA is not distributed here and must be requested from its authors. No recording, spectrogram, synthetic sample,
trained model, or speaker-level score is included. Place the sustained /a/ recordings in:

```
audio_wav/A_control/*.wav   (150 recordings, 50 controls)
audio_wav/A_path/*.wav      (150 recordings, 50 patients)
```

## Installation and checks (no data needed)

Tested with Python 3.12, PyTorch 2.11, and scikit-learn 1.8; generators were trained on NVIDIA T4 GPUs.

```
pip install -r requirements.txt
python verify_hashes.py
python -m pytest -q
```

Tests that need the corpus are skipped when it is absent.

## Running the pipeline

```
# 1. Preprocessing and cue audit (calibrate-range only checks the frozen dB range)
python -m preprocess_v3.preprocess_v3 extract
python -m preprocess_v3.preprocess_v3 calibrate-range
python -m preprocess_v3.preprocess_v3 splits
python -m preprocess_v3.preprocess_v3 audit

# 2. Downstream evaluation: generators and gate G0, gate G1, pools, classifiers, freeze and test, analysis
python -m downstream_v3.pipeline gate
python -m downstream_v3.pipeline d0
python -m downstream_v3.pipeline d1
python -m downstream_v3.pipeline d2
python -m downstream_v3.pipeline d4
python -m downstream_v3.pipeline d8
python -m downstream_v3.pipeline analyze

# 3. Component ablation
python -m ablation_arch.pipeline a0
python -m ablation_arch.pipeline a1
python -m ablation_arch.pipeline a2
python -m ablation_arch.pipeline a3
```

The development stages of the generator are described in `generator_v3/GEN_V3.md`. Every phase checks the hashes of
its inputs and stops on a mismatch. Paths can be set with `PREPROCESS_V3_WAV_DIR`, `PREPROCESS_V3_OUT_DIR`,
`GENERATOR_V3_OUT`, `DOWNSTREAM_V3_OUT`, and `ABL_ARCH_OUT`.

## License

MIT (code only). PC-GITA is subject to the terms of its authors.
