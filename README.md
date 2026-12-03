# Conditional Generation of Mel Spectrograms for Instrument Notes

**VAE vs. Flow Matching, evaluated with an independent AST judge**  
Final project for **Artificial Intelligence II** · Computer Science · Universidad Nacional de Cuyo

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NSynth%20%C2%B7%20CC%20BY%204.0-FF6F00)
![Status](https://img.shields.io/badge/Status-final%20report-brightgreen)

An end-to-end pipeline that generates 128×128 mel spectrograms of instrument notes conditioned on instrument family and MIDI pitch, reconstructs audio with Griffin-Lim, and evaluates the samples with an independent Audio Spectrogram Transformer (AST).

The contribution is not a new architecture but a **reproducible comparison protocol**: the same data subset, representation, vocoder, and judge for every model, plus controls that audit what the classifier is actually measuring.

![Project pipeline: from NSynth to the tournament](docs/assets/img/06_diagrama_bloques.png)

## Contents

- [What it does](#what-it-does)
- [Key results](#key-results)
- [Dataset: NSynth](#dataset-nsynth)
- [Repository structure](#repository-structure)
- [Requirements and installation](#requirements-and-installation)
- [Reproducing the results](#reproducing-the-results)
- [Audio examples](#audio-examples)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [References](#references)
- [Citation](#citation)
- [License](#license)

## What it does

1. **Filters NSynth** to an acoustic subset with four families (`brass`, `guitar`, `keyboard`, `string`) and MIDI pitches 36–84.
2. **Converts each note to a 128×128 mel spectrogram** (4 s, 16 kHz, `n_fft=1024`, `hop=500`, 128 bands, 80 dB dynamic range).
3. **Trains two conditional generators**:
   - a conditional convolutional variational autoencoder (**C-VAE**, 14.25M parameters), with a global latent `z₁` and a spatial latent `z₂`;
   - a **conditional flow matching** model (**CFM**, 7.20M parameters), with a U-Net and a straight path between noise and mel.
4. **Trains an independent judge**: an AST pretrained on AudioSet and fine-tuned only on real notes, which classifies the instrument family of a mel spectrogram.
5. **Compares the models in a tournament** of 20 conditions × 4 seeds (80 samples per model) against a mean-spectrogram baseline.
6. **Audits the result** with calibration and duration controls, and with judge-free metrics: FID-lite, diversity, pitch error, and duration.

## Key results

### AST judge

| Candidate | Accuracy | Macro F1 |
|---|---:|---:|
| CNN from scratch (4,932 parameters) | 0.5901 | 0.5652 |
| AST-HeadOnly (frozen backbone) | 0.9261 | 0.8998 |
| **AST-FullFT** (last 4 layers + head) | **0.9481** | **0.9316** |

The selected judge was `AST-FullFT` with `max_length=256`. Most of the signal comes from the pretrained embeddings: fine-tuning the last four layers adds only 2.2 accuracy points.

### Tournament (80 samples per model)

| Set | n | Accuracy | Macro F1 | Mean confidence |
|---|---:|---:|---:|---:|
| **Flow Matching** | 80 | **1.0000** | **1.0000** | 0.921 |
| Mean-spectrogram baseline | 80 | 0.6500 | 0.5707 | 0.896 |
| C-VAE | 80 | 0.6375 | 0.5848 | 0.893 |

The CFM classifies all 80 samples correctly; the baseline and the C-VAE are essentially tied. Errors concentrate on `string` and `keyboard`: the baseline gets 0/20 `string` samples right, and the C-VAE only 3/20.

### Judge-free metrics

| Metric | Baseline | C-VAE | CFM | Real reference |
|---|---:|---:|---:|---:|
| FID-lite ↓ | 0.28 | **0.1231** | 0.2095 | — |
| L1 diversity ↑ | 0 | 0.2250 | 0.2569 | 0.242 |
| Pitch MAE ↓ | — | **0.7212 st** | 1.0575 st | — |
| Within ±1 st ↑ | — | **96.25%** | **96.25%** | — |

> **The 100% does not mean “best model”.** The CFM is more recognizable as a prototype of its family, but the C-VAE is closer to the real distribution (lower FID-lite) and has a lower pitch error. The judge measures **conditional prototypicality**, not perceptual realism. That tension between accuracy and fidelity is the central finding of the work.

The controls rule out the most obvious explanations for the 100%: aligning global mean and standard deviation costs the CFM a single sample (0.9875), and selecting the sample with the closest duration reduces the median duration error 6.5× without changing accuracy.

## Dataset: NSynth

[NSynth](https://magenta.withgoogle.com/datasets/nsynth) is a dataset of individual instrument notes released by Google Magenta (Engel et al., 2017). It contains **305,979 notes from 1,006 instruments**, each four seconds long, mono, at 16 kHz, with annotations for MIDI pitch, velocity, family, source, and instrument ID. The official train, valid, and test splits are separated **by instrument**, which makes the dataset suitable for measuring generalization rather than memorization.

The dataset is distributed under the **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** license. The full reference is listed in [References](#references).

### Subset used

| Split | brass | guitar | keyboard | string | Total |
|---|---:|---:|---:|---:|---:|
| Valid | 704 | 827 | 170 | 596 | 2,297 |
| Test | 201 | 271 | 75 | 224 | 771 |
| Filtered train | 11,870 | 8,082 | 4,889 | 16,140 | 40,981 |
| Balanced train | 4,500 | 4,500 | 4,500 | 4,500 | 18,000 |

The final subset contains **21,068 notes**: 18,000 balanced training notes, 2,297 validation notes, and 771 test notes. No synthetic notes were generated and no samples were duplicated. Balancing was applied only to the training split, with a fixed seed of 42; validation and test were left untouched.

## Repository structure

```text
instrument-notes-generative/
├── code/
│   ├── 01_analisis_exploratorio_y_preprocesamiento.ipynb
│   ├── 02-entrenamiento-juez-evaluador-pretrained-ipynb.ipynb
│   ├── 03-generador-cvae-ipynb.ipynb
│   ├── 04-generador-flow-matching-ipynb.ipynb
│   └── 05-torneo-final-juez-ast-ipynb.ipynb
├── docs/
│   ├── INFORME_IA2_Palau.pdf          # final report
│   ├── ANTEPROYECTO_IA2_Palau.pdf     # approved project proposal
│   ├── muestra_reunion.md             # progress-meeting notes
│   └── assets/
│       ├── audio/                     # real vs. generated examples (WAV)
│       └── img/                       # report figures
├── requirements.txt
└── README.md
```

## Requirements and installation

- Python 3.10–3.13
- PyTorch 2.4+ with CUDA (tested on Kaggle with a Tesla T4 GPU and CUDA 12.x)
- Audio, metrics, and notebook dependencies listed in `requirements.txt`

```bash
git clone https://github.com/EnzoJP/instrument-notes-generative.git
cd instrument-notes-generative
pip install -r requirements.txt
```

`torch` and `torchaudio` are released in pairs; install the same version of both. For example:

```bash
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## Reproducing the results

The notebooks are designed to run on **Kaggle** or **Colab** with a GPU, and they also detect local paths. The order is sequential: each stage consumes artifacts from the previous one.

| Notebook | Input | Main output |
|---|---|---|
| `01_analisis_exploratorio_y_preprocesamiento.ipynb` | NSynth WAV files | `nsynth_processed_{train,valid,test}.npz` |
| `02-entrenamiento-juez-evaluador-pretrained-ipynb.ipynb` | `.npz` files + pretrained AST | `juez_AST-FullFT_best.pt`, `juez_AST-HeadOnly_best.pt` |
| `03-generador-cvae-ipynb.ipynb` | train/valid `.npz` files | `vae_best.pt`, `muestras_generadas.npz` |
| `04-generador-flow-matching-ipynb.ipynb` | train/valid `.npz` files | `cfm_best.pt`, `muestras_cfm.npz` |
| `05-torneo-final-juez-ast-ipynb.ipynb` | judge + both `.npz` files + test | tournament, controls, and figures in `torneo_output_AST-FullFT/` |

### 1. Data

NB01 downloads the Kaggle mirror [`accelotron/nsynth-wav`](https://www.kaggle.com/datasets/accelotron/nsynth-wav) with `kagglehub` and expects the `nsynth-train`, `nsynth-valid`, and `nsynth-test` folders. To use the official Magenta release, adapt `KAGGLE_DATASET` or place those folders in the data path.

### 2. Judge

NB02 starts from [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) and trains three candidates: a CNN from scratch, AST-HeadOnly, and AST-FullFT. The judge checkpoint is approximately **334 MB**.

### 3. Generators

NB03 trains the C-VAE and generates 80 samples (4 families × 5 pitches × 4 seeds). NB04 trains the CFM under the same protocol and saves `muestras_cfm.npz`. Both notebooks compute judge-free metrics and Griffin-Lim listening examples.

### 4. Tournament and controls

NB05 loads the selected judge and the samples from both generators, adds the mean-spectrogram baseline and the real test reference, and computes accuracy, F1, confusion matrices, calibration, and the duration control.

> **Checkpoints and large artifacts:** these are not versioned in Git because of their size. They can be regenerated with the notebooks or attached as a Kaggle input (`Add Input → Your work`). NB05 expects the judge checkpoint, `muestras_generadas.npz`, `muestras_cfm.npz`, and the processed `.npz` files (at least the test split).

## Audio examples

Each row compares the real note with the versions generated by the CFM, the C-VAE, and the baseline, all reconstructed with the same Griffin-Lim vocoder.

| Family | Real | Flow Matching | C-VAE | Baseline |
|---|---|---|---|---|
| brass (MIDI 60) | [real](docs/assets/audio/05_brass_p60_real.wav) | [CFM](docs/assets/audio/05_brass_p60_cfm.wav) | [VAE](docs/assets/audio/05_brass_p60_vae.wav) | [baseline](docs/assets/audio/05_brass_p60_baseline.wav) |
| guitar (MIDI 60) | [real](docs/assets/audio/05_guitar_p60_real.wav) | [CFM](docs/assets/audio/05_guitar_p60_cfm.wav) | [VAE](docs/assets/audio/05_guitar_p60_vae.wav) | [baseline](docs/assets/audio/05_guitar_p60_baseline.wav) |
| keyboard (MIDI 48) | [real](docs/assets/audio/05_keyboard_p48_real.wav) | [CFM](docs/assets/audio/05_keyboard_p48_cfm.wav) | [VAE](docs/assets/audio/05_keyboard_p48_vae.wav) | [baseline](docs/assets/audio/05_keyboard_p48_baseline.wav) |
| string (MIDI 36) | [real](docs/assets/audio/05_string_p36_real.wav) | [CFM](docs/assets/audio/05_string_p36_cfm.wav) | [VAE](docs/assets/audio/05_string_p36_vae.wav) | [baseline](docs/assets/audio/05_string_p36_baseline.wav) |

The original / Griffin-Lim-reconstructed mel pairs are also available in [`docs/assets/audio/`](docs/assets/audio/).

## Documentation

- [Final report (PDF)](docs/INFORME_IA2_Palau.pdf) — full document: motivation, background, methodology, results, discussion, ethics, and conclusions.
- [Project proposal (PDF)](docs/ANTEPROYECTO_IA2_Palau.pdf) — proposal approved by the course instructors.
- [Progress-meeting notes](docs/muestra_reunion.md) — project summary and preliminary results.
- [Report figures](docs/assets/img/) — data, judge, generator, and tournament plots.

## Limitations

- **Judge selection:** the judge was selected by comparing candidates on test and then the same test split was used as the tournament reference. The correct procedure would be to select the judge on validation only.
- **Perceptual evaluation:** there is no formal human listening test; listening was informal, and Griffin-Lim introduces phase artifacts.
- **Statistical power:** 80 samples per model are enough to see the direction of the result, but some per-condition cells contain very few real samples (`keyboard` has 6 in total).
- **Coverage:** the subset is acoustic, with four families and pitches 36–84; electronic and synthetic sources are excluded.
- **Unconditioned duration:** the models freely decide how long to sustain a note, which produces large audible differences (for example, generated `guitar` lasts 1.06 s versus 2.44 s for the real note).
- **Single run per model:** variance across training runs was not estimated.

## References

- Jesse Engel, Cinjon Resnick, Adam Roberts, Sander Dieleman, Douglas Eck, Karen Simonyan, and Mohammad Norouzi. “Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders.” 2017. arXiv:1704.01279. https://arxiv.org/abs/1704.01279
- Gong, Y., Chung, Y.-A., & Glass, J. (2021). *AST: Audio Spectrogram Transformer*. arXiv. https://arxiv.org/abs/2104.01778
- Google Magenta. *NSynth: Neural Audio Synthesis* [Data set]. https://magenta.withgoogle.com/datasets/nsynth (CC BY 4.0)



## License

The **NSynth** dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). That license applies to the dataset, not to the code in this repository. The code and models are shared for academic purposes; no specific code license is declared.


