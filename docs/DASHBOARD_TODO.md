# Dashboard: what is still empty, and how to fill it

Four places in the dashboard say "not exported yet" or "not run yet". Two jobs fill them.

| Tab | What it says now | Filled by |
|---|---|---|
| Your turn | Game photos not exported yet | Job 1 |
| Live | Predictions not exported yet | Job 1 |
| Lab | Predictions not exported yet | Job 1 |
| Results › M-HalDetect | Hidden until results exist | Job 2 (optional) |

Everything else (Tour, Check, Results, Model card) already works.

---

## Job 1: export predictions and game photos (about 10 minutes) — DONE by Rida, 16 Dec

Who: anyone with Drive shortcuts to **SecondLook** (Khadija's data) and **SecondLook_runs_rida** (Rida's runs).
Rida is the easiest choice, because the predictions are in her runs folder.

Nothing is trained or tuned. The script copies the frozen model's saved predictions
(`runs/S1_noisedrop_eff_seed2026/preds_val.csv` and `preds_test.csv`) and 10 **validation** photos (no test photos).

1. Open Colab, mount Drive, and make sure both shortcuts are in **My Drive**:
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   ```
2. Get the latest code:
   ```python
   !git clone -q https://github.com/ZaraSamoo/SecondLook /content/SecondLook 2>/dev/null; cd /content/SecondLook && git fetch -q origin && git reset -q --hard origin/main
   ```
3. Run the export:
   ```python
   !cd /content/SecondLook && python tools/export_demo_data.py --runs /content/drive/MyDrive/SecondLook_runs_rida --data /content/drive/MyDrive/SecondLook
   ```
   It should print three lines: `results/demo_preds_val.csv: ... rows`, `results/demo_preds_test.csv: ... rows`, and `app/game: 10 photos`.
   If it says `val.csv not found`, copy the split CSVs into the repo first, as for the failure-case step:
   `!cp /content/drive/MyDrive/SecondLook/data/splits/*.csv /content/SecondLook/data/splits/`, then run step 3 again.
4. Zip and download the new files:
   ```python
   !cd /content/SecondLook && zip -qr /content/demo_data.zip results/demo_preds_val.csv results/demo_preds_test.csv app/game
   from google.colab import files; files.download('/content/demo_data.zip')
   ```
5. On your PC, unzip into the repo folder so the files land in `results/` and `app/game/`.
   In GitHub Desktop: commit ("Add demo predictions and game photos"), then **Push origin**.
6. Everyone pulls (GitHub Desktop: **Fetch origin**, then **Pull origin**) and restarts the dashboard: `python app/app.py`.

Check: Your turn shows a real photo, Live runs when you press ▶, and the Lab sliders move the bars.

---

## Job 2 (optional, last): M-HalDetect, the second shifted test

Only do this if there is time after everything else. The dashboard does not need it; it shows the table automatically
once the file exists.

Rules (from the brief and CLAUDE.md):
- A **teammate** writes this (Khadija, Rida or Zara), not an outsider.
- Write and test the label mapping on the M-HalDetect **train** split only.
- Run the frozen final model on the **validation** split **once**. No retraining, no threshold changes.
- Report the scores as they are, even if they are low, and explain them in the report
  (M-HalDetect has many errors that are not object words, which our model never learned).

Steps:
1. Load `MM-Hallu/mhal-detect` from Hugging Face in Colab.
2. Write the label mapping (sentence false / true, and the wrong object word where there is one) on the **train** split.
3. Run the final model (`src/infer.py`, class `SecondLook`, assets in `app/assets/`) once on the **validation** split.
4. Save the scores as `results/mhal_test.csv`, for example with columns
   `subset, n_sentences, macro_f1, recall_on_false, not_sure_rate` and one row for all sentences,
   one for object errors only and one for other errors.
5. Commit and push it. A Results › M-HalDetect tab then appears by itself (it is hidden until this file exists).
6. Note in the README AI-use section what was written with AI help, if any.
