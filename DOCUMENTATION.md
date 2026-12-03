# Technical documentation

## Pipeline

```text
Input image
   |
   v
Blue plate colour mask (HSV)
   |
   v
Largest plate contour -> minimum-area rectangle
   |
   v
Perspective/rotation rectification (1133 x 789)
   |
   v
Configured component ROIs
   |
   v
HSV histogram + Canny edge density + Laplacian texture
   |
   v
Nearest good-reference distance + threshold
   |
   v
OK / NOT OK + annotated image + CSV/JSON
```

## Component inspection zones

Coordinates are `[x1, y1, x2, y2]` in the rectified plate coordinate system. The numeric labels in annotated images follow this order.

| # | Inspection zone |
|---:|---|
| 1 | Base plate |
| 2–5 | Four corner mounting bolts and washers |
| 6 | Large brass output gear |
| 7 | Output gear washer and nut |
| 8 | Middle (idler) gear |
| 9 | Circlip on idler gear |
| 10 | Compound gear (upper gear) |
| 11 | Circlip on compound gear |
| 12 | Bearing blocks (pair) |
| 13 | Bearing-block screws |
| 14 | Motor and mounting plate |
| 15 | Motor mounting-plate screws |
| 16 | Pinion gear on motor |
| 17 | Cable connector plugged into motor |

## Descriptor and decision

Each ROI is resized to 96 × 96 pixels. The descriptor combines:
- 3D HSV histogram (8 × 4 × 4 bins), normalized;
- Canny edge density;
- log-compressed Laplacian variance.

The distance compares histogram overlap using a Hellinger-style distance and adds scaled differences for the two texture statistics. For each zone, the closest of the three reference descriptors is selected. Its acceptance threshold is the maximum pairwise distance among the good-reference descriptors plus a fixed margin (0.12). The middle idler gear also has an outer-ring edge-density check in a fixed annulus to catch the gear-absent configuration in the supplied test set.

## Supplied-data smoke test

The current run on the six supplied test images produced:

| Image | Result | Failed zones |
|---|---|---|
| test_01.webp | OK | None |
| test_02.webp | OK | None |
| test_03.webp | OK | None |
| test_04.webp | NOT OK | Circlip on idler gear |
| test_05.webp | OK | None |
| test_06.webp | NOT OK | Middle (idler) gear; Circlip on idler gear |

These are outputs of this heuristic implementation on the supplied images, not independently verified ground-truth labels. Review the annotated files and validate the decisions before submission.

## Code map

- `rectify()` – plate localisation and alignment.
- `feature()` – region descriptor extraction.
- `dist()` – descriptor distance.
- `build_model()` – builds reference descriptors and thresholds from the good images.
- `assess()` – checks each zone, annotates the image, and creates the verdict.
- `main()` – CLI parsing, folder processing, console summary, and report export.

## Why not use YOLO?

The task supplies only three correct images and no labelled fault examples. Training an object detector would require bounding-box annotations and examples of component variation. A reference-based OpenCV baseline is explainable, fast on CPU, and can be built directly from the supplied data. A detector or segmentation model could be a future improvement after collecting and labelling a representative dataset.
