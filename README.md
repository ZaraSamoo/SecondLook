# SecondLook

AI341 Deep Neural Networks semester project (GIKI, Fall 2026), Track C.

SecondLook checks AI-written photo descriptions for false claims, one sentence at a time,
for blind and low-vision users. For each sentence it marks the suspicious word and answers
**read aloud**, **warn** or **not sure**.

Team: Khadija (data lead), Rida (model lead), Zara (evaluation lead).

Model freeze: **Saturday 12 December 2026, 11 pm**. Due: **Sunday 13 December 2026, night**.

## Final model (frozen)

- Run: `S1_noisedrop_eff_seed2026`, S1 (BiLSTM + cross-attention) with noise + modality dropout, seed 2026,
  EfficientNet-B0 features. Config: `configs/runs/S1_noisedrop_eff_seed2026.yaml`.
- Checkpoint: team Google Drive, folder `SecondLook_runs_rida/FINAL` (not in git; ask Rida for access).
- Results: `results/runs_rida.csv` (one row per run) and `results/figures/`.

## Repository layout

```
configs/        run configs (YAML), one per run; see configs/example.yaml
data/splits/    train.csv, val.csv, test.csv (committed); raw data stays local
features/       frozen image features, features/{encoder}/{split}.npy + index CSV (not committed)
runs/{run_id}/  config.yaml, checkpoint (not committed), log, preds_{split}.csv
results/        runs.csv (one row per run) and figures/
src/            data.py, models.py, train.py, evaluate.py, final_test.py
notebooks/      Colab / Kaggle notebooks
```

File formats are listed in `CLAUDE.md`. Tell the team before changing any of them.

## How to run

1. Install the dependencies (free Colab or Kaggle GPU):

   ```bash
   pip install -r requirements.txt
   ```

2. Download FOIL-COCO (official October 2018 release, foilunitn.github.io) and the COCO
   images into `data/`. Build the image-level splits (10,000 train, 1,500 val, 2,000 test
   images) into `data/splits/`.

3. Extract the frozen image features once (EfficientNet-B0, and MobileNetV3-Large for the
   efficiency study) into `features/{encoder}/{split}.npy`.

4. Copy `configs/example.yaml`, set `run_id`, `model.name` and `seed`, then train:

   ```bash
   python -m src.train --config configs/my_run.yaml
   ```

5. Evaluate on validation (and on the in-distribution test at the end). This writes
   `runs/{run_id}/preds_{split}.csv` and adds a row to `results/runs.csv`:

   ```bash
   python -m src.evaluate --run runs/my_run --split val
   ```

6. After the model freeze only, run the shifted test on M-HalDetect **once**:

   ```bash
   python -m src.final_test --runs runs/my_run
   ```

## Rules

- Never train or tune on the shifted test (M-HalDetect).
- Every run: fixed seed (13, 42, 2026), saved config, one row in `results/runs.csv`.
- Budget: at most 25M parameters and 100 ms per sample.

## AI-use disclosure

AI coding assistants may be used for boilerplate only, with disclosure (course rule).

- Repository skeleton (folders, `requirements.txt`, `.gitignore`, this README,
  `configs/example.yaml`, and the function signatures and docstrings in `src/`) was
  generated with Claude Code. No model, training or evaluation logic was generated.
- Claude Code also reviewed the team's code and results (15 December 2026) and made these boilerplate changes:
  rebuilt the 14 missing run configs in `configs/runs/` from their run ids (marked as rebuilt in each file),
  fixed the heat-map overlay in `src/explain.py` so it is drawn on the 224x224 centre crop the model saw,
  and added the final-model section of this README.
- Claude Code wrote `tools/efficiency.py` (latency timing, size, INT8 dynamic quantization call, trade-off plots).
  The team ran it and must be able to explain every number it produces.
- Claude Code wrote `tools/stress_test.py` (typo, truncation and photo perturbations, metrics, plot).
- Claude Code wrote `tools/failure_cases.py` (fixed rules that pick one failure case per root cause, figures).
  Its cause/fix texts are suggestions; the team checks each case against its photo and rewrites them.
- Claude Code wrote `src/infer.py` and `tools/export_demo_assets.py` (demo inference: sentence splitting,
  preprocessing copied from the data pipeline, thresholds from `results/FINAL_MODEL.json`).
- Claude Code wrote the dashboard `app/app.py` and drafted `app/MODEL_CARD.md` from the team's results
  (the team reviews and owns the model card).
- Claude Code restyled the dashboard (team colour palette, clickable sentences and words, interactive
  charts) and made `src/infer.py` return attention for every word.
- Claude Code wrote `app/extras.py` (dashboard tabs Tour, Your turn, Live, Lab) and
  `tools/export_demo_data.py` (copies saved predictions and 10 validation photos for those tabs).
- Claude Code wrote `app/charts.py` (animated charts, calibration cards, failure cards and the styled model card).
