# CV2 Final Project — Pix2Pix on Cityscapes (Label Map → RGB)

**Authors:** Santiago Delgado Ferreiro and David Carballo Rodriguez  
**Course:** Computer Vision II (Master in Artificial Intelligence)

## 1) Project Overview

This repository contains the final submission for a **paired image-to-image translation** project using **Pix2Pix**, where the task is to generate realistic RGB urban scenes from semantic label maps, using the assigned Cityscapes subset.

Two configurations are implemented and compared:

- **Baseline Pix2Pix**
  - U-Net generator
  - PatchGAN discriminator
  - BCE adversarial loss + `L1` reconstruction term (λ=100)

- **Improved model**
  - U-Net with residual bottleneck blocks
  - **LSGAN** adversarial objective
  - Paired data augmentation (horizontal flip + resize/crop)

Evaluation metrics:
- **MAE** (lower is better)
- **PSNR** (higher is better)
- **SSIM** (higher is better)

---

## 2) Submission Structure

```text
.
├── README.md
├── RESULTS.md
├── project.pdf
├── CV2_FINAL_1.pdf
├── requirements.txt
├── train.py
├── demo.py
├── notebook_GANs.ipynb
├── src/
│   └── pix2pix_project/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── infer.py
│       ├── metrics.py
│       ├── models.py
│       ├── train.py
│       └── utils.py
├── runs/
│   ├── baseline/
│   │   ├── config.json
│   │   ├── history.json
│   │   └── summary.json
│   └── improved/
│       ├── config.json
│       ├── history.json
│       ├── summary.json
│       └── infer.pt
├── outputs/
│   ├── image_001_baseline.png
│   ├── image_001_improved.png
│   ├── image_001_pred.png
│   └── label_only_image_001.png
└── figures/
    └── qualitative_comparison.png
```

> Note: the full dataset is not included in this final package to keep the submission clean and lightweight.

---

## 3) Installation

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

---

## 4) Inference Demo (quick grading path)

### 4.1 Inference from a paired dataset sample
```bash
python demo.py --checkpoint runs/improved/infer.pt --input cityscapes/image_001.jpg --output outputs/image_001_pred.png --input-kind paired
```

### 4.2 Inference from a standalone label map
```bash
python demo.py --checkpoint runs/improved/infer.pt --input outputs/label_only_image_001.png --output outputs/sample_pred.png --input-kind label
```

---

## 5) Training

### Baseline
```bash
python train.py --preset baseline --data-dir cityscapes --output-dir runs/baseline
```

### Improved
```bash
python train.py --preset improved --data-dir cityscapes --output-dir runs/improved
```

### Fast smoke test
```bash
python train.py --preset baseline --data-dir cityscapes --epochs 1 --max-train-batches 2 --max-eval-batches 1 --output-dir runs/smoke_baseline
```

---

## 6) Main Test Results

### Baseline
- MAE: **0.2006**
- PSNR: **17.0483**
- SSIM: **0.6023**

### Improved
- MAE: **0.1982**
- PSNR: **17.0078**
- SSIM: **0.6100**

### Quantitative conclusion
- Better **MAE**
- Better **SSIM**
- Comparable **PSNR**

More details in:
- `RESULTS.md`
- `runs/baseline/summary.json`
- `runs/improved/summary.json`

---

## 7) Academic Report

The written report included in this submission is:
- `project.pdf`
- `CV2_FINAL_1.pdf`

It covers:
- problem statement
- technical approach and architecture
- proposed improvements
- experimental setup
- quantitative and qualitative results
- limitations and conclusions

---

## 8) Reproducibility Notes

To reproduce the full pipeline:
1. Install dependencies (`requirements.txt`)
2. Place the dataset in the expected directory (`cityscapes/`)
3. Run baseline/improved training commands
4. Check metrics in `summary.json` and visual outputs in `outputs/` and `figures/`
