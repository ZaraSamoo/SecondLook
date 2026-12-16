# Plan: finish SecondLook

Source of truth: the instructor's brief (AI341 DNN Project F26). **Deadline: 16 December 2026.**
The final model (S1 + noise + modality dropout, seed 2026) is frozen. One step at a time; tick each box when done.

## Brief requirements and where we stand

| Brief requirement | Status |
|---|---|
| Ph2: baseline, results on in-distribution AND shifted test | ⚠️ shifted = official FOIL test ✅; in-distribution = val only (also used for model selection) |
| Ph2: loss, augmentation, regularization justified | ✅ plain / weighted / focal, noise, modality dropout, dropout |
| Ph2: ≥ 4 single-factor ablations, mean ± std over ≥ 3 seeds | ✅ fusion, loss, augmentation, backbone (TinyBERT A2 would be a 5th, optional) |
| Ph3: ≥ 2 efficiency strategies | ✅ smaller backbone, INT8 dynamic quantization |
| Ph3: accuracy/recall vs size or time plot, dominated designs | ✅ `results/figures/pareto_*.png`, `results/efficiency.csv` |
| Ph4: stress tests incl. missing/mismatched modality, OOD | ✅ `results/stress_tests.csv`: typos, truncation, blank / swapped / covered photo, shifted test |
| Ph4: reliability diagram, ECE, "not sure" rejection | ✅ |
| Ph4: attention maps / saliency, shortcut check | ✅ (heat maps to re-make with fixed crop) |
| Ph4: ≥ 5 failure cases with causes and fixes | ✅ 6 cases in `results/failure_cases.csv` + `figures/failure_*.png` (team writes causes in own words) |
| Ph5: demo: input -> prediction, confidence, rejection/advice | ✅ dashboard `app/app.py` (deployment ❌) |
| Ph5: model card (use, data, metrics, limitations, ethics) | ⚠️ draft in `app/MODEL_CARD.md`, team reviews |
| Rules: cite pretrained models and licences | ❌ (README + report) |
| Rules: fixed seeds, saved configs, requirements file | ✅ |
| Report: IEEE, max 12 pages, requirements ranked by stakeholders | ❌ (last) |

Targets from the brief (report every one, explain each miss with data):
recall on false captions ≥ 90% (val 0.901 ✅, test 0.385 ❌) · shifted macro F1 ≥ 75% (0.586 ❌) ·
≤ 25M params (5.6M ✅) · ≤ 100 ms / sample (48 ms on 1 CPU thread ✅) · ECE ≤ 0.10 (val 0.020 ✅, test 0.250 ❌).

## Steps (in order of marks at stake)

- [x] **1. Efficiency.** INT8 dynamic quantization of the final model, latency per sample (CPU) for
      every model, accuracy-vs-latency / size plot with dominated designs marked. Results in `results/`.
- [x] **2. Stress tests.** Final model on test and val with typos, truncated captions. One table.
- [x] **3. Five failure cases.** (Team still rewrites each cause/fix in its own words for the report.) Pick 5+ wrong test predictions, show caption, photo, flagged word,
      heat map; write the cause and a fix for each.
- [x] **4. Inference code.** (`src/infer.py`, assets in `app/assets/`) Photo + description -> per sentence: read aloud / warn / not sure,
      confidence, flagged word, heat map.
- [x] **5. Dashboard (Gradio).** `python app/app.py`. Tab 1 live demo, Tab 2 results, Tab 3 model card.
- [ ] **6. Deploy on Hugging Face Spaces (free).** Needs a Hugging Face account, the checkpoint from Drive,
      `data/splits/train.csv` (vocabulary).
- [ ] **7. Heat maps.** Re-make `results/figures/attn_*`, `sal_*` with the fixed `src/explain.py`.
- [ ] **8. Model card + licences.** Draft in `app/MODEL_CARD.md` (team reviews and owns it); licences still go in the README. In the dashboard and the report appendix.
- [ ] **9. Optional, if time:** clean in-distribution test (2,000 unused images from the FOIL train file);
      TinyBERT S3/T1 (ablation A2).
- [ ] **9b. M-HalDetect (optional, last, a teammate).** Frozen model, label mapping on its train split, run once on
      validation via `src/infer.py`, split results by object vs other errors, save `results/mhal_test.csv`
      (the dashboard shows it automatically). Cite Gunjal et al., AAAI 2024; no licence listed.
- [ ] **10. Repo tidy.** Fill or remove the empty `src/evaluate.py` and `src/final_test.py`; README (how to run, dashboard link, licences), AI-use disclosure, dates in CLAUDE.md.
- [ ] **11. Report.** IEEE, max 12 pages: requirements spec with >= 3 stakeholders and ranked targets,
      model card appendix, contribution statement; then check every point below.
- [ ] **12. Viva prep.** Every member can explain every part, including the scripts Claude Code wrote.

M-HalDetect: cut. The official FOIL test file is the shifted test.

## Must be stated in the report

- Test macro F1 0.586 against val 0.873, because of the shift (distance 0.443 against 0.084). We did not tune on test.
- In-distribution numbers come from val, which also chose the epoch and the final model (say so).
- S1 does not beat B2 on val (0.863 ± 0.012 against 0.867 ± 0.003), and B2 is better on test (0.632 against 0.590).
- Noise alone scored highest (0.873). We chose noise + modality dropout (0.869) for robustness to a missing photo:
  with a blank photo, noise-only falls to 0.364 F1 but noise + dropout keeps 0.736 (`results/shortcut_checks.csv`, seed 13).
- Seed 2026 is the best of three seeds. Also report the 3-seed mean ± std.
- T0, I0, B0 and B1 used one seed only.
- On test the photo adds little: text-only T0 gets 0.577 and the final model 0.586.
- Calibration: temperature 3.58 fitted on val. Test ECE is 0.25 after scaling, and recall on false captions is 0.385.
- "Not sure" thresholds fitted on val do not transfer under shift.
- The "weighted" loss puts `pos_weight` on the word loss only.
- M-HalDetect was cut: one sentence saying why.
- Latency 48 ms per sample end to end (1 CPU thread); the frozen EfficientNet-B0 is 45 ms of it, our model about 3.5 ms.
- INT8 dynamic quantization: size 6.28 -> 4.12 MB, F1 and ECE unchanged (val 0.873 -> 0.872), but our model is slower
  (3.5 -> 5.4 ms) because quantize/dequantize overhead outweighs the saving on such a small model.
- MobileNetV3-Large halves latency (26 ms) for -1.9 F1 points: the real speed lever is the photo encoder.
- Dominated on latency: I0, T0 (by S1_mnv3), B1, S1 plain (by B2 / final), INT8 (by FP32 final). Gaps between
  B2, final and INT8 are within seed noise (std 0.003).
- Stress tests (final model, `results/stress_tests.csv`):
  - Typos that spare the planted word change nothing (val 0.873 -> 0.883 at 30%): the model reads only the
    planted word. Typos anywhere hurt (val 0.755 at 30%) and lies passed as true rise from 4% to 31%,
    while "not sure" does NOT rise: a misspelt wrong word becomes <unk>, and the model treats <unk> as safe
    (the text-noise augmentation only ever put <unk> on correct words). Fix: put <unk> on the wrong word too.
  - Blank photo: val F1 0.753, but "not sure" jumps to 41% (test 57%) and almost no lie passes as true.
    The rejection works for a missing photo (modality dropout).
  - Swapped photo: val F1 0.686, and "not sure" barely moves (10% -> 13%): the system cannot tell that the
    photo is the wrong one. A risk for the model card.
  - Covering 25-50% of the photo costs at most 1.5 points.
  - Truncation raises F1 (val 0.902 at 60% kept). Caveat: false captions are never cut before the planted
    word, so after truncation they are longer on average than true ones.
  - On test the model points at the right word 91% of the time but flags only 36% of false captions:
    the word head finds the lie, the sentence decision misses it. Root cause for failure analysis.
  - <unk> share is about 2% on both val and test, so unseen words do not explain the test drop.
- Failure cases (`results/failure_cases.csv`): in 4 of 6 (A airplane, B racket, D airplane, F bench) the planted word
  was rarely or never a planted word in training (0-0.16% of train foils). The model judges a word mostly by how
  often it was a lie in training, not by the photo. This ties together the shift (0.443), the shortcut checks
  and the failures. Fix: plant every object word about equally often in training.
  Photo checks: A is a boat on a beach (model looked at the boat, but "airplane" was never a lie in training);
  E is a cat in a costume hat with googly eyes (face hidden, so it does not look like a cat);
  F shows a red fire hydrant at the bottom edge, but attention went to the building and trees, not the hydrant.
