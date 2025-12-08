# ECE1512 Project B - MIL Study
This repository contains the implementation and experiments from Yutian Mei(yt.mei@mail.utoronto.ca) and Jiachen Rao(jc.rao@mail.utoronto.ca) for ECE1512 Project B. We build and evaluate a Multiple Instance Learning (MIL) model on three whole-slide image (WSI) datasets: CAMELYON16, CAMELYON17, and BRACS.

## What’s Included
* Pre-extracted features (https://drive.google.com/drive/folders/1adV3mjdYKLoA2BHhJSHUx9RiCkcR6wIN?usp=drive_link)
  Download the files from Google Drive and place them under the Feature directory (see the layout below).

* Training & evaluation script (main.py)
  An ABMIL baseline with extended Multi-Head Gated Attention model and Sparse Attention (Entmax) model.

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

This starter and parts of the training loop are based on and inspired by: ACMIL https://github.com/dazhangyu123/ACMIL

Please credit the original authors if you reuse substantial portions of their code or ideas.
