# Tonight's plan: finish SecondLook

Rule for tonight: the model is frozen and nothing gets retrained. Only do what is on this list, one step at a time.
Tick a box when the step is done.

## Cut (say so in one sentence each in the report)

- **M-HalDetect.** It was never started. Our shifted test is the official FOIL test file (distance 0.443).
- **TinyBERT (S3, T1) and ablation A2.** No time to run it.
- **Extra in-distribution test set.** Validation is our in-distribution held-out set.

## Steps

- [ ] **1. Team message (5 min).** Send the cuts above, the final numbers, and who writes which section.
- [ ] **2. Overleaf (20 min).** Set up the IEEE template with every section heading, then share it with the team.
- [ ] **3. Results tables (20 min).** Turn `results/ablation_table.csv`, `results/test_numbers.csv` and
      `results/shortcut_checks.csv` into LaTeX tables and paste them into Overleaf.
- [ ] **4. Efficiency (Rida).** INT8 quantization, latency per sample, and the trade-off plot.
      Results go in `results/`.
- [ ] **5. Demo and model card (Rida).** The model card says that "not sure" thresholds fitted on validation
      do not transfer under shift.
- [ ] **6. Write the sections (everyone).**
      - Khadija: data, leakage, word-prior shortcut. Say that test comes from the official FOIL test file, distance 0.443.
      - Zara: requirements and stakeholders, limitations.
      - Rida: models, ablations, calibration, efficiency.
- [ ] **7. Heat maps (10 min, Colab).** Re-make `results/figures/attn_*` and `sal_*` with the fixed `src/explain.py`.
- [ ] **8. Honesty check of the report (15 min).** Make sure every point below is stated.
- [ ] **9. Repo tidy (10 min).** README up to date, AI-use disclosure, dates in CLAUDE.md.
- [ ] **10. Compile the PDF, read it once, submit.**

## Must be stated in the report (step 8)

- Test macro F1 0.586 against val 0.873, because of the shift (distance 0.443 against 0.084). We did not tune on test.
- S1 does not beat B2 on val (0.863 ± 0.012 against 0.867 ± 0.003), and B2 is better on test (0.632 against 0.590).
- Noise alone scored highest (0.873). We chose noise + modality dropout (0.869) for robustness to a missing photo.
- Seed 2026 is the best of three seeds. Also report the 3-seed mean ± std.
- T0, I0, B0 and B1 used one seed only.
- On test the photo adds little: text-only T0 gets 0.577 and the final model 0.586.
- Calibration: temperature 3.58 fitted on val. Test ECE is 0.25 after scaling, and recall on false captions is 0.385.
- The "weighted" loss puts `pos_weight` on the word loss only.
- AI-use disclosure.

## Only if time is left

- Upload `data/splits/*.csv` and run the `<unk>` check (are planted test words unseen in train?).
- Upload Khadija's `scripts/` and `team_export/reports/` to GitHub.
