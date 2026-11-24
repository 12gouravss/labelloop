# How the project maps to the AI Vision lectures

Based on the decks *01 Introduction, 02 Image Processing, 05 Object Detection, 06 Image Segmentation* (and the CNN / Convnets-in-practice decks as background). Use this table when writing the report so every design choice cites a taught concept.

| Lecture concept | Where it appears in LabelLoop |
|---|---|
| Image as a 2-D function / digital image (01) | Pixel-coordinate model for all annotations; EXIF normalisation at upload |
| Classical segmentation: threshold, edge, region, clustering (06) and their failure on texture/lighting | `grabcut` backend = classical seeded baseline the learned model is compared against |
| Semantic vs instance vs panoptic (06) | Project scope: **instance** masks (countable objects, separate IDs) |
| "Data hunger: pixel-level labels are expensive" (06) | The problem statement of the whole project |
| Encoder-decoder, skip connections, U-Net (06) | SAM 2 = heavy image encoder + light mask decoder; the decoder-only-per-click design is what the embedding cache exploits |
| Mask R-CNN / two-stage vs one-stage detectors (05, 06) | Candidate offline detector fine-tuned on exported labels for the mAP evaluation |
| DETR / transformers in vision (05) | SAM 2's ViT-style (Hiera) encoder; option for the detector |
| IoU, precision/recall, mAP, NMS (05) | `eval/metrics.py` (IoU, Dice), NoC built on IoU, mAP via COCO protocol |
| COCO / PASCAL VOC / Open Images benchmarks (05) | Main-dataset options and the COCO/YOLO export formats |
| Transfer learning / pretrained backbones (07) | Pretrained SAM 2 + frozen feature extractor for class suggestion instead of training from scratch |
