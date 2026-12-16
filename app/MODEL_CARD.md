## Model card: SecondLook (S1 + noise + modality dropout, seed 2026)

### Intended use
- **What it does:** an AI system writes a description of a photo for a blind or low-vision person. SecondLook
  checks the description one sentence at a time and answers **read aloud** (matches the photo), **warn** (a word
  probably does not match the photo; the word is named) or **not sure** (ask someone to check).
- **Users:** blind and low-vision people using photo-description apps; the developers of those apps.
- **Scope:** English captions of everyday photos like MS-COCO. It checks **object words only** (dog, bench,
  racket...). It does **not** check colours, counts, positions, actions or text in the photo.
- **Not for:** medical, legal, financial or safety decisions; fact-checking news; any use where a missed error
  causes harm without a person to ask.

### Model
- Text: word embeddings + BiLSTM. Photo: frozen EfficientNet-B0 (ImageNet weights), 7x7 grid of regions.
  Fusion: each word attends to the 49 photo regions (cross-attention). Two heads: "is the sentence false?" and
  "which word is wrong?".
- 1.57M trainable parameters, 5.58M including the frozen photo encoder; 6.3 MB (4.1 MB with INT8).
- Loss: sentence BCE + 0.5 x word BCE. Augmentation: feature noise, word dropout to `<unk>`, photo dropped 20%
  of the time (modality dropout). Temperature 3.58 and the two answer thresholds were fitted on validation only.

### Data
- **FOIL-COCO** (official October 2018 release): COCO captions where one object word was replaced by a wrong one.
  10,000 train / 1,500 validation images from the FOIL train file, split by image (no image in two splits).
  The test set is 2,000 images from the official FOIL **test** file. Its planted words differ from training
  (distance 0.443 against 0.084 between train and validation), so we use it as the **shifted** test set.

### Results
| | Validation (in-distribution) | Shifted test |
|---|---|---|
| Macro F1 | 0.873 | 0.586 |
| Recall on false captions (flagged "warn") | 0.901 | 0.385 |
| False captions passed as "read aloud" | 0.037 | 0.424 |
| ECE after temperature scaling | 0.020 | 0.250 |
| Points at the right wrong word (false captions) | 0.977 | 0.909 |

Latency 48 ms per photo + sentence on one CPU thread; the photo encoder is 45 ms of it.


### External evaluation: M-HalDetect

We additionally evaluated the frozen SecondLook model on M-HalDetect to examine its performance on an external dataset. No additional training or fine-tuning was performed.

- Sentences evaluated: 12,191
- Macro F1: 0.513
- Recall on false captions: 15.7%
- Not-sure rate: 8.7%

Performance varied across error categories:
- Object-word errors: 21.3% recall
- Other errors: 6.1% recall

These results show that the model does not generalize reliably to this external evaluation dataset. Its low recall means that many false captions are not identified. This reinforces the need for human verification and further testing before real-world use.

Full results: `results/mhal_test.csv`.


### Limitations
- **Distribution shift:** on the shifted test, 42% of false captions are passed as true. The model judges a word
  largely by how often it was a planted word in training; words never planted in training (e.g. "airplane")
  are trusted almost always.
- **Typos hide errors:** a misspelt wrong word becomes unknown, and the model treats unknown words as safe
  (lies passed as true rise from 4% to 31% with typos on 30% of words). The demo lists unknown words.
- **A wrong photo is not noticed:** with a photo of another scene, "not sure" barely rises (10% to 13%).
- **"Not sure" thresholds fitted on validation do not transfer under shift:** calibration error is 0.25 on the
  shifted test.
- A missing (blank) photo is handled: "not sure" rises to 41-57% and almost no false caption is passed as true.

### Ethical risks
- **False reassurance** is the most harmful error for a blind user: a wrong sentence read aloud with confidence.
  The system must not be presented as a guarantee; "read aloud" means "no object error found", not "true".
- **Over-reliance:** users may stop asking people to check. The interface says what is and is not checked.
- **Data bias:** COCO photos over-represent some places, people and objects; errors may be more frequent on
  photos unlike COCO.
- **Privacy:** photos can show people and private places. The demo processes photos in memory and does not
  store them.

### Sources and licences
- FOIL-COCO: Shekhar et al., "FOIL it! Find One mismatch between Image and Language caption", ACL 2017
  (foilunitn.github.io). Built on MS-COCO: annotations CC BY 4.0, images under the Flickr terms of use.
- EfficientNet-B0 (Tan and Le, 2019) and MobileNetV3-Large (Howard et al., 2019): torchvision ImageNet weights,
  torchvision code under BSD-3-Clause.
- Code: this repository. AI coding assistance is disclosed in the README.
