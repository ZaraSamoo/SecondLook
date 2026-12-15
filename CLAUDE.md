# SecondLook — AI341 DNN semester project (GIKI, Fall 2026)

## What this project is
A small multimodal model (Track C) that checks AI-written photo descriptions for false
claims, sentence by sentence, for blind and low-vision users. It flags the suspicious word
and answers "read aloud", "warn" or "not sure".

- Course: AI341 Deep Neural Networks, Dr. Ali Imran Sandhu
- Team: Khadija, Rida, Zara (roles: Data lead, Model lead, Evaluation lead)
- Due: Friday 18 December 2026 (per the brief). Model frozen: Saturday 12 December, 11 pm.

## Data
- Train/val/in-distribution test: FOIL-COCO, official Oct 2018 release (foilunitn.github.io).
  Use 10,000 train images, 1,500 val, 2,000 test. Split BY IMAGE.
- Shifted test: M-HalDetect validation split (Hugging Face: MM-Hallu/mhal-detect). Run ONCE after freeze.
  Label mapping is written and tested on its train split only.
- Image features: frozen EfficientNet-B0 (and MobileNetV3-Large), 7x7 grid, saved once as float16.

## Models
T0/T1 text only, I0 photo only, B0 RNN, B1 LSTM, B2 BiLSTM (joined features),
S1 BiLSTM + cross-attention, S3 TinyBERT (huawei-noah/TinyBERT_General_4L_312D) + cross-attention.
Loss = sentence BCE + 0.5 * word BCE. Seeds 13, 42, 2026. Budget <= 25M params, <= 100 ms/sample.

## Ablations (3 seeds, one factor at a time)
A1 fusion (B2 vs S1), A2 text encoder (S1 vs S3), A3 loss (plain/weighted/focal),
A4 augmentation (none / noise / noise + modality dropout).
Efficiency: INT8 dynamic quantization, smaller image encoder (MobileNetV3).

## File formats (do not change without telling the team)
- data/splits/{train,val,test}.csv: image_id, caption, label, wrong_word, wrong_index
- features/{encoder}/{split}.npy + index CSV: float16, N x 49 x channels
- runs/{run_id}/: config.yaml, checkpoint, log, preds_{split}.csv (id, label, p_false, word_scores, wrong_index)
- results/runs.csv: one row per run

## Rules
- Never train or tune on the shifted test (M-HalDetect). Report it once.
- Every run: fixed seed, saved config, row in results/runs.csv.
- Must fit on free Colab/Kaggle GPUs.
- Course rule: AI coding assistants may be used for BOILERPLATE ONLY, with disclosure.
  The team must write and be able to explain the models and experiments in the viva.
  Help with scaffolding, debugging, plotting and explanations; do not write the core model
  or experiment logic for us unless asked, and remind us to note AI use in the disclosure.
