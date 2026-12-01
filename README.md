# 🔬 Denoising cryo-ET views with deep learning

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20Intel%20XPU-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-draft-orange)

Deep Learning report for the **PRDL** (Predictive and Descriptive Learning) and **MLLB** (Machine Learning Lab) courses.

Cryo-electron tomography (cryo-ET) reconstructs 3D volumes of cells at near-molecular resolution, but the low electron dose makes
every tomogram **extremely noisy**. This project studies how small deep learning models, trainable on a laptop, can remove that
noise working on the **2D views** (slices) of simulated tomograms for which the noise-free ground truth is available.

Because a tomogram is a **stack of views along *z***, the same problem lets us compare, under identical conditions:
dense networks, CNNs, LSTMs, GRUs, attention, self-attention, Transformers, and self-supervised learning.

---

## ✨ Key findings

| | PSNR on test (dB) |
|---|---|
| Noisy view | 13.75 |
| Best classical filter (Gaussian / Perona-Malik) | 15.31 |
| Dense network (MLP) | 15.11 |
| U-Net (1 view) | 15.79 |
| LSTM / GRU / attention / Transformer (7 views) | 16.33 – 16.38 |
| **U-Net 2.5D (5 views as channels)** | **16.49** 🏆 |

- 🧠 **A CNN beats classical filters**, but modestly: one view simply does not contain much information (SNR ≈ −13 dB).
- 🧱 **Convolutions matter:** the dense network is worse than a Gaussian filter, with 3.4× more parameters than the U-Net.
- 📚 **Context along *z* is the main lever** (≈ +0.7 dB), whatever the architecture.
- 🤷 **The sequence mechanism barely matters:** LSTM, GRU, attention and Transformer lie within 0.06 dB.
- 👀 **Attention prefers the farthest views**, and the exploratory analysis explains why: the noise of adjacent views is correlated
  (0.56), but independent from distance 2 on.
- 🧩 **Self-supervised CPC** (no labels, no ground truth) predicts upcoming views 128× better than chance.

<p align="center">
  <img src="salidas_03/pesos_todos.png" width="85%" alt="Mean attention weight per view"><br>
  <em>Mean attention weight given to each neighbouring view: the U shape.</em>
</p>

---

## 🗂️ Repository structure

```
├── create_views.py                  # tomograms (.mrc) → one .tif per view
├── preparar_datos.py                # checks, split by tomogram, normalisation
├── 00_eda.ipynb                     # exploratory data analysis
├── 01_cnn_denoising.ipynb           # classical filters, dense, U-Net + ablations
├── 02_rnn_z.ipynb                   # sequence model without recurrence, BiLSTM, BiGRU
├── 03_atencion_transformer.ipynb    # GRU + attention, self-attention, Transformer
├── 04_cpc_autosupervisado.ipynb     # self-supervised pre-training (CPC)
├── 07_analisis_resultados.ipynb     # error analysis of the trained models (no retraining)
├── ejecutar_todo.py                 # runs the notebooks one after another, unattended
├── resultados_denoising.csv         # common results table of all models
├── requirements.txt
├── figuras_eda/  salidas_0*/        # figures and training curves
└── data/                            # not in the repo (several GB)
```

Notebooks 05 (transfer learning / zero-shot with annotations) and 06 (autoregressive generator) are planned for the final version.

---

## 🚀 Getting started

### 1. Environment

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data

Download from the [CryoET Data Portal](https://cryoetdataportal.czscience.com) the simulated samples
`sample_1, 10, 100, 101, 102, 103`: for each one, the noisy reconstruction and the noise-free one
("WBP Raw IMOD (clean)"). Save them as:

```
data/tomogramas/sample_1.mrc
data/tomogramas/sample_1_GT.mrc
...
```

### 3. Prepare the data

```bash
python create_views.py       # → data/vistas/
python preparar_datos.py     # → data/procesado/, data/splits.json, control figures
```

### 4. Run the experiments

Open the notebooks in order (`00` → `04`, then `07`), or let them run on their own:

```bash
python ejecutar_todo.py      # executed notebooks → ejecutados/, log → ejecutar_todo.log
```

Every experiment writes its row to `resultados_denoising.csv`; experiments that are already done are skipped, so an interrupted
run can simply be relaunched.

---

## 🧪 Methodology in a nutshell

- **Split by tomogram** (4 train / 1 validation / 1 test): adjacent views are almost identical, so splitting by views would leak information.
- **Every hyperparameter is chosen on validation**, including those of the classical filters; the test tomogram is used once.
- **Controlled ablations:** each experiment changes a single element with respect to a base model.
- **Metrics:** PSNR, SSIM and correlation with the ground truth, after a common linear fit.

---

## 💻 Hardware notes

Everything runs on a laptop without a dedicated GPU.
- Convolutional models were trained on the **Intel integrated GPU** (PyTorch XPU build), about 4× faster than the CPU.
- ⚠️ The XPU build **cannot train LSTM layers** (`oneDNN LSTM on XPU only supports inference mode`), so recurrent models were trained on the CPU.
- The full overnight run of notebooks 02–04 took about 4 hours on the CPU.

---

## 📄 Reports & AI use

The PRDL and MLLB reports (LaTeX/PDF) describe the theory, methodology, tools and results in detail.

The workflow was designed by me, building on previous work with these tomograms for my Master's thesis. An AI assistant (Claude)
was used for programming and writing support; how it was used, and the errors detected in its suggestions (*AI Error Bounty*),
are documented in Appendix A of both reports.

---

<p align="center">Made with ☕, 🧊 and a lot of noisy tomograms · Paula Martín Fernández · ETSIT-UPM</p>