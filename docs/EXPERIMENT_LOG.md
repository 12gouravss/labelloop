# Experiment log

Chronological record of every experiment: what was tried, what failed, what was changed, and the measured effect.
Numbers come from the scripts in `eval/` and the files in `results/`. Unless stated otherwise, model numbers are on the
COCO development split (45 images, 97 objects ≥ 100 px², image-level split, seed 0); the COCO test split is kept
untouched for the final run.

---

## 1. Data access for the benchmark

| Problem | Change | Result |
|---|---|---|
| COCO image host unreachable from the development machine (HTTP 403 / no connection) | `eval/prepare_coco_subset.py --source hf`: same COCO 2017 images and annotations from a Hugging Face mirror; licence filter; round-robin over classes | 150 images, 380 instances available offline |

## 2. Click-to-outline model (SAM 2.1)

Metric: number of user actions (box or click) until the outline reaches IoU ≥ 0.85 with the ground truth; oracle
clicks placed in the largest error region; box prompts jittered by 5 %.

| Iteration | Problem found | Change | Effect |
|---|---|---|---|
| 1 | Adding a click sometimes made the outline *worse* (IoU not monotonic) | Feed the previous low-resolution mask back as an input (`mask_feedback`) | Outlines improve click by click |
| 2 | First click on an ambiguous object (e.g. a bus window vs. the bus) picked a part | Tried "highest predicted score" among the 3 candidate masks: no gain; switched to "largest" candidate | Kept "largest" |
| 3 | Small objects scored badly partly because of the ground truth itself | Ground-truth polygons rasterised with OpenCV `fillPoly` were too coarse; switched to `pycocotools` (official COCO rasterisation) | Fair small-object numbers |
| 4 | Latency numbers on Apple GPU (MPS) were misleadingly low | Asynchronous execution; added `torch.mps.synchronize()` before timing | Correct timings |
| 5 | Dev and test split shared images | Image-level split | No leakage |
| 6 | Zoom-in refinement for small objects (crop and re-run) | Implemented and measured | Made small objects *worse*; kept off by default, reported as a negative result |
| 7 | Box first vs. click first | Measured both | Box first: 3.02 vs 3.58 actions, difference −0.56 [−0.79, −0.32] (paired bootstrap 95 % CI) → box is the default tool |
| 8 | Larger model (hiera-large) | Measured | 2.77 vs 3.02 actions, −0.25 [−0.45, −0.03], but no gain on small objects; offered as optional "accuracy mode" |
| 9 | Classical baseline | GrabCut with the same box | 6.66 actions; SAM 2 needs 3.6 fewer [2.9, 4.3] |

## 3. From model mask to saved polygon

| Problem found | Change | Effect |
|---|---|---|
| The saved polygon was less accurate than the model's mask (polygon through pixel centres; only the largest piece kept) | Trace pixel *edges* (4× upscaling), keep all pieces, export multi-piece objects (COCO: several polygons; YOLO-seg: zero-width bridges) | Saved outlines match the mask |
| Tiny specks and jagged outlines after keeping all pieces | Drop pieces < 3 % of the outline area (measured on the outline, not the pixel count, so objects with holes such as a mesh fence keep their pieces); simplification floor 0.4 px | App-saved polygons: 2.95 actions to IoU 0.85, IoU after 10 actions 0.896, 14.4 % never reach 0.85 (model mask: 3.02 / 0.895 / 15.5 %) |

## 4. Interface problems found while using the tool

| Problem | Change |
|---|---|
| After drawing a box, further clicks were ignored | Box and clicks now refine the same object |
| Fast clicks were lost | Click state kept in refs instead of waiting for React re-renders |
| "Mark done" while an outline was still unsaved silently lost it (8 outlines in the user study) | "Mark done" is blocked until the outline is accepted (Enter) or discarded (Esc); the 8 images were re-labelled and the analysis reports results with and without them |

## 5. User study (single annotator, ABBA design, 63 images: warm-up + 4 × 15)

| Measure | Manual | AI-assisted | Difference |
|---|---|---|---|
| Actions per object | 30.3 | 4.7 | −85 % (significant) |
| Seconds per object, all images | 81 | 57 | −30 %, CI includes 0 |
| Seconds per object, without the 8 re-done images | 81 | 44 | −46 %, CI 9–69 s |
| IoU of the outlined objects (vs COCO gold) | 0.844 | 0.862 | about equal |
| IoU with missed objects counted as 0 | 0.78 | 0.65 | lower with AI help |
| COCO objects missed | 4 | 12 | **assisted mode skipped more secondary objects** → motivated the missed-object check (section 8) |

## 6. New requirements (any image domain, user-defined labels)

| Problem | Change | Effect |
|---|---|---|
| Only browser image formats were accepted | Ingest step: 16-bit and multi-band TIFF (percentile stretch, false colour for 2-band SAR), DICOM | Medical and SAR images open in the app; the original file is kept and exported |
| DICOM looked wrong: first a plain min–max stretch, then a misreading of the value range returned by pydicom's VOI LUT helper | Standard linear window formula from the DICOM standard (PS3.3 C.11.2.1.2), MONOCHROME1 inverted | Exact grey levels verified by tests; SAM 2 outlined a DICOM lesion in one box (estimated IoU 0.98) |
| 2-band SAR TIFF test failed: only page 0 was read | Read the whole image series | Both bands available |
| `.dcm` files hidden in the upload dialog | Upload filter extended | |
| Labels were fixed at project creation | Label editor: add, rename (propagates to annotations), recolour, reorder, delete with reassign or delete | Labels are project data |

## 7. Label assistance: models and first measurements

Models (pretrained, not fine-tuned): SigLIP base (label suggestion), OWLv2 base (auto-annotate, missed-object check),
SAM 2.1 (outlines of the proposals). The project's label names are the text input; the user's labelled objects are
the few-shot examples.

| Problem found | Change | Effect |
|---|---|---|
| Synthetic end-to-end test: an object whose label is not in the project still got a *confident* label (the ranking always picks an existing label) | Open-set guard from SigLIP's per-label sigmoid score | Shows "none of your labels fits – new label?" |
| OWLv2 pads images to a square; risk of shifted boxes | Box conversion compared with the library's own post-processing | Max difference 1e-5 px (landscape and portrait) |
| SigLIP text model needs the `sentencepiece` tokenizer | Added to requirements | |

COCO dev, first run:

| Feature | Result |
|---|---|
| Label suggestion from label names | top-1 91.8 % (small objects 77 %), top-3 100 % |
| With 1 / 10 examples per label | 92.8 % / 92.8 % (6 easy labels: little room to improve) |
| Auto-annotate, sensitivity high / normal / strict | precision 0.41 / 0.68 / 0.82, recall 0.95 / 0.81 / 0.52 |
| Missed-object check, class-agnostic objectness | 84 % of forgotten objects found, but **8.6 false flags per image** – unusable |
| Speed (Apple M-series, MPS) | 0.3 s per image (detector), 15–29 ms per object (label suggestion) |

## 8. Calibration on COCO dev (second run)

| Problem found | Change | Effect |
|---|---|---|
| Automatic label at p ≥ 0.6 was wrong 1 in 13 times | Threshold 0.7 | Used for 91 % of objects, right 95.5 % (names only); 66 % / 98.4 % with the user's examples. The "lead over the second label" rule had no effect in any setting |
| Missed-object check flagged anything object-like (chairs, windows) | Prompt OWLv2 with the project's own labels instead of class-agnostic objectness | At 0.15: 78 % found with **0.96 false flags per image** (objectness at a similar 74 %: 8.5 per image) |
| Open-set guard: requiring both signals (label name *and* similarity to the user's examples) caught only 24 % of objects with a missing label; examples alone separate weakly (AUROC 0.81) | Name signal decides (threshold 0.0008, keeps 95 % of normal objects, AUROC 0.94); examples overrule only when clearly similar (≥ 0.78) | 77 % of missing-label objects caught on COCO dev |
| In the running app, a motorcycle was flagged as a possibly missed "bicycle" (the project had no "motorcycle" label) | None: look-alike of a class the user did not define; the flag is one click to dismiss | Documented failure case |
| In the running app, the first suggestion for "bicycle" had no examples ready: examples were prepared label by label with a cap of 48 per request | Prepare examples alternating across labels | Every label gets examples from the first request |

## 9. Generalisation to other image domains (Roboflow 100, thresholds frozen from COCO)

Six Roboflow 100 datasets (CC BY 4.0), 60 test images each (36 for circuit-elements), objects ≥ 100 px²;
`eval/prepare_rf100.py`, `eval/eval_domains.py`. Download from Hugging Face was rate-limited (HTTP 429) and resumed
automatically.

| Domain | Labels | Suggestion, names | Suggestion, 10 examples | Auto label used / right | Auto-annotate precision / recall | Missed check found / false per image |
|---|---|---|---|---|---|---|
| COCO dev (reference) | 6 | 0.92 | 0.93 | 0.91 / 0.95 | 0.68 / 0.81 | 0.78 / 0.96 |
| Thermal camera (flir-camera-objects) | bicycle, car, dog, person | 0.65 | 0.72 | 0.62 / 0.78 | 0.48 / 0.51 | 0.54 / 4.38 |
| Documents (document-parts) | table, title | 0.64 | 0.69 | 0.76 / 0.67 | 0.31 / 0.06 | 0.05 / 1.20 |
| Electronics (circuit-elements) | 15 component types | 0.34 | 0.33 | 0.21 / 0.54 | 0.10 / 0.01 | 0.05 / 2.22 |
| Microscopy (stomata-cells) | close, open | 0.31 | 0.34 | **1.00 / 0.31** | 0 / 0 | 0 / 0 |
| Brain MRI (brain-tumor) | label0, label1, label2 | 0.27 | 0.40 | 0 / – | 0 / 0 | 0 / 0 |
| Satellite clouds (cloud-types) | Fish, Flower, Gravel, Sugar | 0.26 | 0.29 | 0.10 / 0.50 | 0 / 0 | 0 / 0 |

Findings:

1. Label names help only when they describe what the object looks like in words the models learned from web images
   (thermal: 65 %; documents: 64 %). Meaningless names (label0), misleading names (cloud patterns called "Fish") and
   states (open / close) give chance-level suggestions and **no auto-annotate detections at all**.
2. Learning from the user's examples, as built so far, barely helps (+0 to +13 points with 10 examples per label).
3. The confidence rule does not transfer: on stomata the label was set automatically for 100 % of objects and was
   right for 31 %. Out of domain, a fixed threshold set on COCO is unsafe.
4. The open-set guard almost never fires outside COCO (≤ 6 % caught, except documents 55 %).
5. Dense images (circuit boards, ~240 objects per image) exceed the detector's caps (100 detections, 20 missed-object
   flags), so recall there is understated; the dataset also has near-duplicate labels ("Resistor" / "Ressistor").

These results set the next iteration (section 10).

## 10. Goal for the next iterations: "never confidently wrong", not "100 % right"

100 % correct recognition is not a realistic target for an any-domain tool, and the evaluation shows why:

- When a label name carries no information (e.g. "label0" for a tumour type), no model can know its meaning; it can
  only be learned from objects the user has labelled.
- Some of these domains are hard even for detectors trained on them: the Roboflow 100 authors report that their
  trained baseline failed on brain-tumor and circuit-elements (github.com/roboflow/roboflow-100-benchmark).
- Current vision-language detectors reach under 2 % zero-shot accuracy on difficult medical datasets of
  Roboflow100-VL (Robicheaux et al., NeurIPS 2025 Datasets and Benchmarks).

The design goal is therefore: high accuracy where label names describe the object, accuracy that grows with the
user's labels where they do not, and no automatic label unless the AI has proven itself on the user's own labels.
Planned in this order, each measured with section 9 unchanged and kept only if it helps:

1. The AI checks itself on the user's labels (section 11).
2. A trained classifier on the user's examples instead of nearest-neighbour averaging (section 11).
3. SAM 3 (Carion et al., 2025), which finds all instances of a concept from a text phrase *or image examples*, as a
   replacement for OWLv2 + SAM 2 in auto-annotate and the missed-object check. Licence (SAM License) to be checked.
4. DINOv3 image features (Siméoni et al., 2025) as an alternative to SigLIP for learning from examples on medical
   and microscopy images. Licence to be checked.

## 11. Iteration: label suggestion that checks itself on the user's labels

| Problem (section 9) | Change |
|---|---|
| A threshold set on COCO set labels automatically on stomata for every object, right 31 % of the time | Per project, the three ways to name an object (label names; a classifier trained on the user's labelled objects; both averaged) are cross-validated on the user's own labelled objects, grouped by image. The most accurate one is used. A label is set automatically only from the probability at which that method was right ≥ 95 % of the time on the user's labels (at least 8 cases), and never before 6 labelled objects across 2 labels |
| Learning from examples barely helped (nearest-neighbour averaging blended with possibly meaningless names) | Logistic regression on the image embeddings (balanced classes), trained per project, cached until the labels change |
| The user could not see how far to trust the AI | The suggestion bar shows "AI on your labels: NN %" and what the AI relies on (label names / your labelled objects / both) |

Evaluation: `eval/eval_assist.py` (`suggestion_calibrated`) simulates a project with K labelled objects per label from
other images, for every image; results to be added from `results/assist_domains/domains.md`.

Results (`results/assist_domains_v2`, same images as section 9, 10 labelled objects per label unless stated):

| Domain | Auto label used / right, before (fixed threshold) | After (self-check) | Correct suggestion, before → after | AI's own estimate vs actual |
|---|---|---|---|---|
| COCO dev | 91 % / 95.5 % | 85 % / 96 % | 93 % → 93 % | 95 % vs 93 % |
| Stomata | **100 % / 31 %** | 0 % | 34 % → 44 % | 57 % vs 44 % |
| Brain MRI | 0 % | 0 % | 40 % → 39 % | 40 % vs 39 % |
| Satellite clouds | 1 % / 0 % | 0 % | 29 % → 39 % | 36 % vs 39 % |
| Thermal | 40 % / 89 % | < 1 % | 72 % → 66 % | 55 % vs 66 % |
| Documents | 71 % / 69 % | 1 % / 100 % | 69 % → 65 % | 72 % vs 65 % |
| Electronics | 0 % | 0 % | 33 % → 30 % | 31 % vs 30 % |

Findings:

1. The confidently-wrong behaviour is gone (stomata: from 100 % automatic at 31 % right to 0 % automatic).
2. The self-check is honest: the AI's estimate of its own accuracy on the user's labels is close to its real
   accuracy (within 0–13 points).
3. Recognition in the hard domains improved only a little (+10 points on stomata and clouds, none on MRI). With
   SigLIP features, even a trained classifier cannot separate these classes well: the bottleneck is the image
   features, not the classifier.
4. A remaining loophole: with 5 examples per label, documents got automatic labels that were right only 55 % of the
   time; 8 successful checks were accepted as proof.

Fixes after this run:

| Problem | Change |
|---|---|
| A few lucky checks were accepted as proof | Automatic labels require the lower 90 % confidence bound (Wilson) of the precision on the user's labels to be ≥ 90 %. 8 of 8 right is no longer enough; about 15+ consecutive right answers are |
| The classifier's probabilities are cautious (≈ 0.45 when always right), so fixed probability levels never triggered | Thresholds are taken from the method's own out-of-fold probabilities instead of a fixed ladder |

## 12. Iteration: image features for learning from examples (DINOv2)

| Problem | Change |
|---|---|
| SigLIP features barely separate the classes in MRI, microscopy and satellite images (section 11) | Option to learn from the user's examples with DINOv2 base features (Oquab et al., 2023; Apache-2.0; class token + mean patch token), while label names are still scored with SigLIP. DINOv3 (custom licence, gated download) only if DINOv2 helps |

Results (`results/assist_domains_v3` = SigLIP with the stricter rule, `results/assist_domains_dino` = DINOv2; same
images; correct suggestions with 10 labelled objects per label):

| Domain | SigLIP | DINOv2 | Difference |
|---|---|---|---|
| COCO dev | 93 % | 93 % | 0 |
| Electronics | 30 % | 46 % | **+16** |
| Thermal | 66 % | 72 % | +6 |
| Documents | 65 % | 67 % | +2 |
| Brain MRI | 39 % | 41 % | +2 |
| Satellite clouds | 39 % | 38 % | −1 |
| Stomata | 44 % | 43 % | −1 |

- DINOv2 helps on average (+4 points) but only clearly on electronics and thermal images; no gain on MRI, satellite
  and microscopy. Not integrated into the app yet: it would need a second stored embedding per object for a small
  average gain; detection (section 13) is the larger gap.
- The stricter evidence rule removed the unreliable automatic labels on documents (now none). On COCO, automatic
  labels are now set for 98 % of objects and are right 93 % of the time (before the rule change: 85 % / 96 %).

## 13. Iteration: auto-annotate from the user's examples instead of label names

Problem (section 9): auto-annotate and the missed-object check find nothing in 4 of 6 domains, because the detector is
queried with the label *names*.

Option considered first: SAM 3 (Carion et al., 2025), which segments all instances of a concept from a noun phrase or
from example boxes. Not adopted because:

| Issue | Detail |
|---|---|
| Access | The weights are gated on Hugging Face and access requests are reviewed by Meta; many academic requests are publicly reported as rejected. A course project with a fixed deadline cannot depend on it |
| Examples must be in the same image | The documented exemplar prompts are boxes in the image being searched; objects labelled in *other* images cannot be used as examples |
| Size | 0.9 B parameters (vs. 0.15 B for OWLv2 base), slower on a laptop GPU |
| Licence | SAM License (custom, permits research and commercial use) – not a blocker |

Change: the detector already in use (OWLv2) is queried with *visual examples*: the embedding of each object the user
labelled in other images (the region whose predicted box best matches the user's box, as in OWL-ViT's
image-conditioned detection), scored through the detector's own class head. A label's score is the best match over
its examples. This needs no label name, no new model and no gated download. Measured as "visual" and
"names or visual" (the higher of both scores), with 1, 5 and 10 examples per label.

First attempt (`results/assist_domains_v4`) – failed in an instructive way:

| Domain | Recall, label names | Recall, 10 visual examples | Precision, 10 visual examples |
|---|---|---|---|
| COCO dev | 81 % | 79 % | 2 % |
| Documents | 6 % | **91 %** | 2 % |
| Stomata | 0 % | **62 %** | 4 % |
| Brain MRI | 0 % | **41 %** | 1 % |
| Satellite clouds | 0 % | **34 %** | 1 % |
| Electronics | 1 % | **20 %** | 8 % |
| Thermal | 51 % | 72 % | 6 % |

Precision was 1–8 % at *every* threshold from 0.3 to 0.9: the detector's class head is calibrated for comparing
image regions with *text*; image-to-image similarity is much higher, so the sigmoid saturated near 1 for almost every
region. The examples did find the objects (recall rose from near 0 to 20–91 % in the domains where label names
failed), but the ranking was lost among false hits.

Fix: score regions by cosine similarity to the closest example, and by the *margin* over the closest region of the
user's background (parts of the labelled images that no annotation covers): a region is proposed only if it looks
more like the user's objects than like the user's background. The threshold is chosen on COCO dev (best F1) and used
unchanged on the six domains.

Second attempt (`results/assist_domains_v5`), F1 of auto-annotate (harmonic mean of precision and recall), 10
visual examples per label, background margin; threshold 0.1 chosen on COCO dev; the last column uses the best
threshold for each domain chosen *after* seeing its results (an optimistic upper bound):

| Domain | Label names | Visual examples, COCO threshold | Visual examples, best threshold per domain |
|---|---|---|---|
| COCO dev | **0.74** (P 0.68, R 0.81) | 0.57 (P 0.54, R 0.62) | 0.57 |
| Thermal | **0.50** | 0.17 | 0.31 |
| Documents | 0.10 | 0.10 | 0.32 (P 0.33, R 0.31) |
| Stomata | 0.00 | 0.07 | 0.29 (P 0.20, R 0.52) |
| Electronics | 0.01 | 0.06 | 0.22 |
| Satellite clouds | 0.00 | 0.07 | 0.12 |
| Brain MRI | 0.00 | 0.00 | 0.06 |

Findings:

1. The background margin fixed the ranking (COCO precision 2 % → 54 %); plain cosine similarity stays unusable
   (best F1 ≤ 0.26 everywhere).
2. Visual examples find objects that label names cannot (stomata, documents, electronics), but precision stays low:
   even with a threshold picked per domain after the fact, F1 is 0.06–0.32. Most proposals would be wrong, so the user
   would spend more time rejecting proposals than the feature saves.
3. The best threshold differs by domain (0.03–0.1), the same pattern as label suggestion (section 9): a threshold
   set on one domain does not transfer.
4. MRI and satellite images barely work: the detector's region features hardly distinguish the classes there.

Decision: **not integrated into the app.** Auto-annotate and the missed-object check keep using label names, which
work on natural and thermal images; in other domains the user relies on SAM 2 outlines and the self-checking label
suggestion (section 11). Future work: per-project threshold self-check (as in section 11) and detectors fine-tuned on
the user's labels once a project has enough of them.

## 14. Project insights: measuring the AI's help live in every project

Problem: the effort saving was measured once, on COCO, with an analysis script. A user labelling their own images
(e.g. microscopy) cannot see whether the AI pays off for them.

Change: `GET /api/projects/{id}/insights` and a Project insights page in the app. It computes from the project's
telemetry, with the same rules as the user study (`eval/analyze_telemetry.py`: active time per image = gaps between
events, each capped at 30 s):

- seconds and actions per object in manual and AI-assisted mode, and the share saved;
- how often the AI's first label suggestion was the label the user kept, per block of 10 objects in labelling order;
- where outlines came from (AI outline, auto-annotate, drawn by hand); auto-annotate and missed-object check usage;
- objects per label.

Result on the stomata dataset (section 8 of the report):

| Measure | Value |
|---|---|
| Effort | 27.6 min active, 33.1 s and 4.28 actions per object (50 saved outlines, 2 later deleted → 48 objects) |
| Label suggestion kept, objects 1–10 / 11–20 / 21–30 / 31–40 / 41–50 | 60 % / 90 % / 70 % / 70 % / 100 % (78 % overall) |
| Outlines from the AI | 48 of 48 |
| Labels set automatically | 0 (self-check below the 90 % bar) |

Correction: the report first gave 28 s per object for the stomata dataset. That figure counted time only up to each
image's last saved object (23.3 min). The user study counts all active time on the image, so for a fair comparison the
report now uses the same rule: 33 s per object, still below the 44 s of the COCO user study.

Tests: `backend/tests/test_insights.py` (effort with a capped break, saving, learning blocks, sources, endpoint, 404).

## 15. Checking every number in the report against its evidence

Before submission every statement with a number in the report was compared with the result files. Corrections:

| Statement in the draft | Checked against | Correction |
|---|---|---|
| User study: outline quality 0.844 vs 0.862, "assisted slightly better"; objects never labelled 3 vs 11 | `data_eval/study/results/study_summary.json` | 0.844 / 0.862 is the IoU of the objects that were outlined; missed objects were 4 vs 12, and with misses counted as 0 the IoU is 0.78 vs 0.65. Both are now reported |
| Zoom-in refinement: small objects never reaching 0.85, 32 % → 64 % | `results/dev2/tiny_box*/per_instance.csv` | 36 % → 59 % (tiny model) |
| Mask feedback: outline worse for 38 → 19 of 100 objects | `results/sam2*/per_instance.csv` | Correct when "worse" means an IoU drop of more than 0.05 after a correction; the definition is now stated |
| Logistic regression: +10–13 points in hard domains | sections 11, 12 | +10 on stomata and clouds, none on MRI |
| Learning from the user's labels: +10–13 points | `results/assist_domains_v5/domains.md` | +12–13 on MRI, satellite, microscopy; not on electronics (34 → 30 %) |
| New-label warning catches 77 % | `results/assist_coco_dev_v5/summary.json` | 77 % is the name signal alone; the rule used in the app catches 71 % and wrongly warns on 5 % |
| DINOv2: none on MRI | section 12 | +2 on MRI; now "+16 electronics, +6 thermal, at most +2 elsewhere" |
| Large model: four times slower to open an image | `results/dev3/*/summary.json` | 4.5 times (523 vs 115 ms) |
| Stomata dataset: 67 % of fully visible stomata (29 of 43), 8 of 30 cut off; self-check 73–83 % | no script | New `eval/eval_dataset.py` → `results/dataset_stomata.json`: 68 % (30 of 44, border = box within 2 px of the edge), 7 of 29 cut off; self-check 50–88 % (70–83 % from 30 labelled objects) |
| Circuit boards ~240 objects per image | `data_eval/rf100/circuit-elements/instances.json` | Correct on average (up to 890); only ~38 per image are ≥ 100 px² and were evaluated |

Result files (`results/`, user-study results and telemetry in `data_eval/study/`) were excluded from git; they are now
committed (without images) so that every number can be checked.

## 16. Learning curve: more labelled objects, better suggestions?

Question: the evaluations above stop at 10 labelled objects per label. Does the label suggestion keep improving when
the user labels more, and when does the self-check start labelling by itself?

Script: `eval/learning_curve.py` (only label suggestion, no detector; same features, data and app method
`calibrated_eval` as `eval_assist.py`). For every image the simulated project holds K labelled objects per label from
other images. Output: `results/learning_curve/learning_curve.json` and `.csv`.

| Dataset | K = 0 (names) | 5 | 10 | 20 | 40 | AI labels by itself (right) |
|---|---|---|---|---|---|---|
| COCO dev | 92 % | 92 % | 92 % | 90 % | 92 % | from K = 5: 87–98 % of objects (91–94 % right) |
| Stomata | 31 % | 41 % | 43 % | 54 % | 62 % | never |
| Brain MRI | 27 % | 34 % | 43 % | 45 % | 49 % | never |
| Satellite clouds | 26 % | 35 % | 41 % | 41 % | 47 % | never |
| Circuit boards | 34 % | 23 % | 28 % | 41 % | 46 % | K = 20: 7 objects (2 right); K = 40: 13 (all right) |
| Documents | 64 % | 62 % | 64 % | 67 % | 74 % | at most 3 objects |
| Thermal | 65 % | 58 % | 60 % | 63 % | 62 % | K = 40: 8 % of objects (95 % right) |

Findings:
- Where label names are weak, more labelled objects clearly help (stomata 31 → 62 %, MRI 27 → 49 %).
- On COCO the names are already good; more labels mainly let the AI label by itself (self-check passes from K = 5).
- With few labelled objects the curves can dip (thermal, circuit boards) before rising.
- One self-check failure: circuit boards, K = 20, 7 automatic labels of which only 2 were right.

Caveats: one random draw of examples per point (differences of a few points are noise; the 10-shot values differ by
up to 6 points from section 12 because a different set of examples is drawn); some test sets have fewer than 40 objects
of a label (COCO ≥ 10, MRI and clouds ≥ 27), so K is capped at what exists.
