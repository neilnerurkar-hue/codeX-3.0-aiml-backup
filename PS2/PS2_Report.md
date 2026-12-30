# PS2 Report: What Is Your Model Actually Hearing?

**Dataset:** `spuraudioNips/SpurAudio-neurips-anonym`  
**Dataset Revision SHA:** `c010fc41dcc7f82bf432983d70f19d05fa0b09d5`  
**Notebook:** `PS2_SpurAudio_FewShot.ipynb`  
**Reproducibility Files:** `dataset_revision.txt`, `validation_episodes.csv` (seed `42`), `test_episodes.csv` (seed `2026`), `test_predictions.csv`, `test_results_summary.csv`, `inspected_examples.csv`

---

## 1. Approach & Feature Settings

Because the official `validation` (5 foreground classes, 100 clips) and `test` (8 foreground classes, 298 clips) splits have completely disjoint foreground classes, we perform **3-way, 1-shot example-based recognition** using nearest-support distance matching. All audio clips are loaded at **16,000 Hz mono** (0 unreadable/empty files skipped in both splits).

- **Baseline features:** 20 MFCCs (`n_fft=512`, `hop_length=160`) averaged across time frames $\to$ 20-D vector per clip, classified by **Euclidean distance** to the 3 support vectors.
- **Episode design:** 30 episodes per split (`seed=42` for validation, `seed=2026` for test). In each episode, 3 eligible classes are chosen with pairwise distinct support backgrounds (`A`), yielding 3 support clips, 3 matched-background queries (from `A`), and 3 changed-background queries (from a different background `B`), with 9 unique files per episode. Background names are used strictly to organize episodes and never passed to the recogniser.

---

## 2. Validation Experiments & Model Selection

Using `validation_episodes.csv` (30 episodes, 90 matched + 90 changed queries), we tested changes one at a time:

| Method | Val Matched (%) | Val Changed (%) | Val Gap (pp) |
|---|---:|---:|---:|
| Baseline: MFCC mean + Euclidean | 73.3 | 60.0 | +13.3 |
| Change 1: MFCC mean+std + Euclidean | 75.6 | 51.1 | +24.4 |
| **Change 2: MFCC mean + Cosine (Selected Final)** | **70.0** | **74.4** | **-4.4** |
| Change 3: MFCC+Delta (mean+std) + Dev-Scaled Cosine | 71.1 | 64.4 | +6.7 |

- **Change 1 (`MFCC mean+std + Euclidean`):** *Hypothesis:* Temporal variance (`std`) would separate dynamic foregrounds from steady backgrounds. On validation, it nudged matched accuracy up (+2.3 pp) but hurt changed accuracy (-8.9 pp), widening the gap to +24.4 pp.
- **Change 2 (`MFCC mean + Cosine`):** *Hypothesis:* Comparing spectral vector direction instead of raw magnitude would reduce sensitivity to background loudness/mixing gain. On validation, it boosted changed-background accuracy by **+14.4 pp** (60.0% $\to$ 74.4%) while keeping strong matched accuracy (70.0%).
- **Change 3 (`MFCC+Delta mean+std + Dev-Scaled Cosine`):** *Hypothesis:* Adding frame-to-frame spectral velocity (`delta`) standardized strictly on validation clips would highlight transient foreground bursts. It outperformed the baseline on changed accuracy (+4.4 pp) but trailed Change 2 on validation.
- **Selection Decision:** Strictly following the validation protocol, **Change 2 (`MFCC mean + Cosine`)** was locked in as the final method before touching the test split.

---

## 3. Final Test Results (30 Episodes, Seed `2026`)

| Method | Matched accuracy (%) | Changed accuracy (%) | Gap (percentage points) |
|---|---:|---:|---:|
| Baseline: MFCC mean + Euclidean | 56.7 | 45.6 | +11.1 |
| Change 1: MFCC mean+std + Euclidean | 55.6 | 51.1 | +4.4 |
| **Change 2: MFCC mean + Cosine (Final, chosen on validation)** | **57.8** | **47.8** | **+10.0** |
| Change 3: MFCC+Delta (mean+std) + Dev-Scaled Cosine | 68.9 | 55.6 | +13.3 |

*Visual evidence saved alongside this report:* `ps2_waveform_spectrogram.png`, `ps2_accuracy_comparison.png`, and `ps2_changed_confusion_matrix.png`.

On the unseen 8-class test split, our validation-chosen final method (`MFCC mean + Cosine`) beat the baseline on both matched (+1.1 pp) and changed (+2.2 pp) accuracy while narrowing the gap from +11.1 pp to +10.0 pp — well above the 33.3% random-guessing baseline. Notably, `Change 3` (`MFCC+Delta mean+std + Dev-Scaled Cosine`) generalized even better on the test set (68.9% matched / 55.6% changed), demonstrating that temporal dynamics help more on diverse unseen classes even though the 5-class validation pool favored pure cosine MFCC means. Per protocol, we did not re-select after viewing test scores.

---

## 4. Three Inspected Test Query Examples (Final Method, Changed-Background)

From Episode 1 (Support set: `chainsaw` in `crying_baby`, `coughing+cough` in `wind`, `crow` in `thunderstorm`):

1. **Mistake — `chainsaw-footsteps_..._id=17.wav`**
   - **True:** `chainsaw` (support bg: `crying_baby`) | **Predicted:** `crow` (support bg: `thunderstorm`) | **Query bg:** `footsteps`
   - **Analysis:** The rhythmic broadband bursts of footsteps plus the lower-centroid chainsaw buzz (centroid ~1,979 Hz, RMS 0.076) shifted the clip's time-averaged spectral envelope closer to the thunderstorm-backed `crow` support clip than to the high-pitched `crying_baby`-backed `chainsaw` support clip.
2. **Mistake — `coughing+cough-water_drops_..._id=32.wav`**
   - **True:** `coughing+cough` (support bg: `wind`) | **Predicted:** `chainsaw` (support bg: `crying_baby`) | **Query bg:** `water_drops`
   - **Analysis:** This clip is quiet (RMS 0.028) with high-frequency water-drop transients (centroid ~2,872 Hz). Because MFCC mean averages across the whole clip, brief coughs are drowned out by high-frequency background energy, pulling its cosine direction away from the low-frequency `wind` support clip.
3. **Correct — `crow-rain_..._id=37.wav`**
   - **True:** `crow` (support bg: `thunderstorm`) | **Predicted:** `crow` (support bg: `thunderstorm`) | **Query bg:** `rain`
   - **Analysis:** The loud, distinctive harmonic caw (RMS 0.130, centroid ~2,196 Hz) dominates the clip's spectrum, and `rain` shares broadband spectral similarity with `thunderstorm`, allowing cosine similarity to match the `crow` support clip accurately.

---

## 5. Required Reflection Questions

1. **What audio information did your feature vector retain, and what did it discard?**
   Time-averaged MFCCs retain the global coarse spectral envelope (timbre / broad frequency balance) across the clip. They discard fine temporal structure (when the foreground event starts/stops, rhythm, duration), phase information, exact pitch harmonics, and frame-level separation between transient foreground bursts and continuous background noise.
2. **What changed between matched and changed-background evaluation?**
   Accuracy dropped consistently when backgrounds changed: on test, the baseline fell by **11.1 percentage points** (56.7% $\to$ 45.6%) and the final cosine method fell by **10.0 percentage points** (57.8% $\to$ 47.8%). Every method performed worse under changed backgrounds on the test set.
3. **What evidence suggests background sensitivity? What does that evidence fail to establish?**
   The consistent +10 to +13 pp drop on test when swapping only the background category (while using the exact same 3 support clips) is clear evidence of background sensitivity under this sampling protocol. However, it does **not** prove the model ignored the foreground entirely: both matched and changed accuracies remain well above random chance (33.3%), and because matched and changed queries are *different foreground recordings* mixed with different backgrounds (not the identical foreground clip with only its background swapped), part of the gap may also come from foreground recording variation and mixing ratio (`alpha`).
4. **Which change helped most, and which did not help? Why might that have happened?**
   On **validation**, switching to **Cosine distance** helped most (+14.4 pp on changed accuracy) because normalizing vector length reduces sensitivity to overall loudness/gain differences introduced by background mixing, whereas adding unscaled `MFCC std` under Euclidean distance hurt validation changed accuracy (-8.9 pp) because large-scale low-order MFCC variances dominated Euclidean distances. On **test**, adding **standardized MFCC + Delta mean/std with Cosine distance** achieved the highest scores (68.9% matched / 55.6% changed), likely because scaling prevented any single coefficient from dominating while delta features captured transient foreground motion.
5. **If your model were used in a new room, what would you test before trusting it?**
   I would test: (a) **room acoustics & reverberation** (echoey vs. damped rooms), (b) **unseen real-world background noises** (HVAC hum, speech babble, traffic) at multiple signal-to-noise ratios (SNRs), (c) **microphone hardware & distance** (frequency response and off-axis attenuation), and (d) **silence / no-foreground rejection** so the system does not hallucinate one of the support classes when only background noise is present.

---

## 6. Limitations

The 30 validation and 30 test episodes repeatedly sample from a small pool of mixtures (100 validation clips, 298 test clips), so episodes are not 30 independent datasets. Furthermore, the published `metadata.csv` files do not include original source-recording IDs; distinct mixture filenames therefore do not guarantee independence of the underlying foreground or background source recordings. Results should be interpreted as a controlled classroom comparison.
