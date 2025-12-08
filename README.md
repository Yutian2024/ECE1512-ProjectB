# ECE1512 Project B - MIL Study
This repository contains the implementation and experiments for ECE1512 Project B, completed by
Yutian Mei (yt.mei@mail.utoronto.ca) and Jiachen Rao (jc.rao@mail.utoronto.ca).
We build and evaluate Multiple Instance Learning (MIL) models on three whole-slide image (WSI) datasets: CAMELYON16, CAMELYON17, and BRACS.

## What’s Included
* Pre-extracted features (https://drive.google.com/drive/folders/1adV3mjdYKLoA2BHhJSHUx9RiCkcR6wIN?usp=drive_link)
  Download the files from Google Drive and place them under the Feature directory (see the layout below).

* Training & evaluation script (main.py)
  Includes the ABMIL baseline, a Multi-Head Gated Attention variant, and an Entmax-based sparse attention model.
  Focal loss is provided as an additional option.

* Config-first workflow
  A small YAML config captures dataset paths and dataloader hyperparameters.

## Data Layout
After downloading, organize the feature files like this:

```Feature/
├─ BRACSFeature/
│  └─ patch_feats_pretrain_medical_ssl.h5
├─ camelyon16Feature/
│  └─ patch_feats_pretrain_medical_ssl.h5
└─ camelyon17Feature/
   └─ patch_feats_pretrain_medical_ssl.h5
```

## Installation

```python -m venv .venv
source .venv/bin/activate 
pip install -r requirements.txt
```

## Usage
Quick start

```bash run.sh```

## Acknowledgment

This project uses and adapts components inspired by the ACMIL repository: ACMIL https://github.com/dazhangyu123/ACMIL

Please credit the original authors if you reuse substantial portions of their code.
