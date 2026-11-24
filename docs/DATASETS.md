# Datasets

Two roles, deliberately different:

1. **Main dataset** — has ground-truth masks, so model quality (NoC, IoU, mAP) can be measured, *and* its images may be redistributed in the exported dataset.
2. **Domain-shift set** — checks honestly where the model breaks.

## Options for the main dataset

| Option | Why | Caveats |
|---|---|---|
| **COCO 2017 subset** (recommended) | Industry-standard format and metrics (`pycocotools`); the benchmark named in the lecture; instance masks ground truth | Annotations CC BY 4.0, but each *image* has its own Flickr license — filter on the per-image `license` field to CC BY / CC BY-SA and keep attribution in the export. SAM is likely to look better here than in the wild (see EVALUATION.md). |
| **Open Images V7 (segmentation subset)** via FiftyOne | Large scale, also named in the lecture; FiftyOne is widely used in industry | Heavier download; check per-image licenses (mostly CC BY 2.0). |
| **Roboflow Universe industrial dataset** (PPE, defects, warehouse…) | Strong "company use case" story | Licenses vary per dataset; read each one. Quality of labels varies. |
| Cityscapes / ADE20K | Named in the lecture | Not suitable here: licenses restrict redistribution, but your export must ship the images. |

**Domain-shift set:** the Sentinel-1 SAR tiles from the previous deep-learning project (Copernicus data is open). Expect SAM to degrade on SAR speckle: report it as a failure analysis.

> Verify every license yourself before redistributing; the table is a starting point, not legal advice.
