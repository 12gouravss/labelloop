# STOMATA dataset, annotated with LabelLoop

20 microscopy images of leaf stomata, 48 objects, two labels: **open** and **closed**. Every image has at least one annotation.

![All 20 images with their annotations](preview_all.jpg)

| File | What it is |
|---|---|
| `STOMATA-coco.zip` | The export from LabelLoop: `images/` and `annotations.json` (COCO format, polygons and boxes) |
| `STOMATA-coco/` | The same export, unzipped |
| `preview/` | Each image with its saved outlines drawn on top (green = open, red = closed), only for viewing |
| `telemetry_events.json` | Every action I made while labelling, used for the effort numbers in the report |
| `ATTRIBUTION.md` | Source and licence of the images |

The images in `images/` are left unchanged on purpose: COCO and YOLO keep the outlines in the annotation file, not drawn on the pictures. The `preview/` images were drawn from `annotations.json`.
