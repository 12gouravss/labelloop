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
| Outline quality (IoU vs COCO gold) | 0.844 | 0.862 | assisted slightly better |
| Objects never labelled | 3 | 11 | **assisted mode skipped more secondary objects** → motivated the missed-object check (section 8) |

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

## 10. Next iteration (planned)

- Self-calibration per project: estimate from the user's own labelled objects (leave-one-out) how reliable the label
  names and the examples are, weight them accordingly, and set a label automatically only when the estimated accuracy
  on the user's own labels is high.
- A stronger learner on the user's examples (logistic regression on the image embeddings instead of nearest-neighbour
  averaging).
- Visual examples for the detector: OWLv2 queried with embeddings of the user's labelled boxes (image-conditioned
  detection), so auto-annotate and the missed-object check work when label names carry no meaning.
- Re-run section 9 unchanged to measure the effect.
