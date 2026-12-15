# Tonight's plan: finish SecondLook

Focus: a complete, working implementation that meets the instructor's requirements,
plus a dashboard deployed on a free platform. The report comes last.
The final model is frozen: no retraining of it. One step at a time; tick each box when it's done.

## Status against CLAUDE.md

Done: data (FOIL-COCO, 10k / 1.5k / 2k images, split by image), frozen features
(EfficientNet-B0, MobileNetV3-Large), models T0, I0, B0, B1, B2, S1, ablations A1, A3, A4 and
the MobileNetV3 backbone (3 seeds), calibration with read aloud / warn / not sure.

Missing: T1 and S3 (TinyBERT) with ablation A2, INT8 quantization and latency,
M-HalDetect shifted test, working `src/evaluate.py` and `src/final_test.py`, demo and dashboard.

## Steps

- [ ] **1. Requirements.** Get the instructor's assignment brief and check the repo against it.
      Decided: TinyBERT (S3, T1, A2) is BUILT tonight. M-HalDetect is CUT; the official FOIL test file
      is our shifted test.
- [ ] **2. Evaluation in the repo.** Move the test code from Rida's notebook into `src/evaluate.py`
      (calibration, thresholds, test metrics), so `python -m src.evaluate` works.
- [ ] **3. Efficiency (Rida).** INT8 dynamic quantization, latency per sample (must be at most 100 ms),
      trade-off plot. Results go in `results/`.
- [ ] **4. TinyBERT S3 and T1, ablation A2.** 3 seeds each. Team writes the model (course rule).
- [x] **5. M-HalDetect: cut.** One sentence in the report: planned, dropped for time; the FOIL test file
      (distance 0.443) is the shifted test instead.
- [ ] **6. Inference code.** One function: photo + description -> per sentence: read aloud / warn / not sure,
      flagged word, heat map. Uses the frozen checkpoint, EfficientNet-B0 features, temperature, thresholds.
- [ ] **7. Dashboard (Gradio).** Tab 1: live demo. Tab 2: results (ablations, test shift, calibration,
      shortcut checks, efficiency). Tab 3: model card and limitations.
- [ ] **8. Deploy on Hugging Face Spaces (free).** Needs: a Hugging Face account, the checkpoint from Drive,
      `data/splits/train.csv` for the vocabulary.
- [ ] **9. Heat maps.** Re-make `results/figures/attn_*` and `sal_*` with the fixed `src/explain.py` (Colab, 10 min).
- [ ] **10. Repo tidy.** README (how to run, link to the dashboard), AI-use disclosure, dates in CLAUDE.md.
- [ ] **11. Report.** Write it, then check that every point below is stated.

## Must be stated in the report

- Test macro F1 0.586 against val 0.873, because of the shift (distance 0.443 against 0.084). We did not tune on test.
- S1 does not beat B2 on val (0.863 ± 0.012 against 0.867 ± 0.003), and B2 is better on test (0.632 against 0.590).
- Noise alone scored highest (0.873). We chose noise + modality dropout (0.869) for robustness to a missing photo.
- Seed 2026 is the best of three seeds. Also report the 3-seed mean ± std.
- T0, I0, B0 and B1 used one seed only.
- On test the photo adds little: text-only T0 gets 0.577 and the final model 0.586.
- Calibration: temperature 3.58 fitted on val. Test ECE is 0.25 after scaling, and recall on false captions is 0.385.
- "Not sure" thresholds fitted on val do not transfer under shift.
- The "weighted" loss puts `pos_weight` on the word loss only.
- M-HalDetect was cut: one sentence saying why.
- AI-use disclosure.
