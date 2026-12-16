# SecondLook

AI341 Deep Neural Networks semester project (GIKI, Fall 2026), Track C.

SecondLook checks AI-written photo descriptions for false claims, one sentence at a time,
for blind and low-vision users. For each sentence it marks the suspicious word and answers
**read aloud**, **warn** or **not sure**.

Team: Khadija (data lead), Rida (model lead), Zara (evaluation lead).

Model freeze: **Saturday 12 December 2026, 11 pm**. Due: **Wednesday 16 December 2026, night**.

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
results/        runs.csv (one row per run), headline numbers, analyses, figures/
src/            data.py, models.py, train.py, evaluate.py, infer.py, explain.py, final_test.py
tools/          efficiency, stress tests, failure cases, analyses, demo exports
app/            the dashboard (app.py, charts.py, extras.py), model card, demo assets
tests/          quick checks: python -m pytest tests -q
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

   Without a GPU or features, recompute the headline numbers from the saved predictions
   (gives back `results/test_numbers.csv`):

   ```bash
   python -m src.evaluate --preds results/demo_preds_test.csv --calibrated
   ```

6. Analyses on the saved predictions (risk-coverage, which planted words get caught) and the
   two-wrong-words check (needs `app/assets/checkpoint.pt`):

   ```bash
   python tools/analysis.py
   python tools/multi_error_test.py
   ```


### M-HalDetect External Evaluation

The frozen SecondLook model was additionally evaluated on M-HalDetect without further training or fine-tuning.

- Sentences evaluated: 12,191
- Macro F1: 0.513
- Recall on false captions: 15.7%
- Not-sure rate: 8.7%
- Object-word error recall: 21.3%
- Other error recall: 6.1%

The results show limited generalization to this external evaluation dataset, particularly in detecting false captions. This highlights the need for human verification and further evaluation.

Full results: `results/mhal_test.csv`.


## Dashboard

Runs on a laptop CPU (Python 3.10 to 3.12):

```bash
pip install -r requirements.txt
python app/app.py
```

Then open the printed address (http://127.0.0.1:7860). The first start downloads the
EfficientNet-B0 weights from PyTorch (about 20 MB). Quick checks: `python -m pytest tests -q`.

## Rules

- Never train or tune on the shifted test (M-HalDetect).
- Every run: fixed seed (13, 42, 2026), saved config, one row in `results/runs.csv`.
- Budget: at most 25M parameters and 100 ms per sample.

## AI-use disclosure

AI coding assistants may be used for boilerplate only, with disclosure (course rule).

- Repository skeleton (folders, `requirements.txt`, `.gitignore`, this README,
  `configs/example.yaml`, and the function signatures and docstrings in `src/`) was
  generated with Claude Code. No model or training logic was generated.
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
- At the team's request (15 December 2026), Claude Code wrote the evaluation code in `src/evaluate.py`
  (metrics with the same definitions as `tools/stress_test.py`; it reproduces `results/test_numbers.csv`),
  marked `src/final_test.py` as optional and not run, and wrote `tools/analysis.py` (risk-coverage curve,
  planted-word analysis), `tools/multi_error_test.py` (two wrong words, hand-written sentences on 5
  validation photos), the tests in `tests/`, and the Coverage and Words dashboard tabs. The team ran
  them, checked the outputs and must be able to explain every number they produce.
