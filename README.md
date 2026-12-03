# Vinfotech – Case Study 1: Assembly Verification

A CPU-only, reference-based visual inspection prototype for the **gear assembly** case study. It uses OpenCV to locate and rectify the blue inspection plate, then compares predefined component regions against the three supplied good-reference images. It produces an `OK` / `NOT OK` verdict, component-level findings, annotated images, and a CSV/JSON report.

> Scope: **Case Study 1 only.** Case Study 2 (traffic analytics) is intentionally not implemented.

## 1. Project structure

```text
vinfotech_assembly_verification/
├── inspect.py
├── requirements.txt
├── README.md
├── DOCUMENTATION.md
├── APPROACH.md
├── data/
│   ├── reference_good/       # 3 supplied good images
│   └── test_images/           # 6 supplied test images
└── outputs/                   # generated at runtime
```

## 2. Requirements

- Windows 10/11, macOS, or Linux
- Python 3.9+ (3.10 or 3.11 recommended)
- CPU only; no NVIDIA GPU or model download required
- Internet only for installing Python packages

## 3. Setup on Windows (PowerShell)

1. Extract the ZIP file.
2. Open PowerShell in the extracted `vinfotech_assembly_verification` folder.
3. Create a virtual environment:

   ```powershell
   py -3 -m venv .venv
   ```

4. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in the current terminal:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## 4. Run the project

### Inspect one image

```powershell
python inspect.py --image data/test_images/test_01.webp
```

### Inspect all six test images

```powershell
python inspect.py --folder data/test_images
```

### Choose a custom output directory and save JSON

```powershell
python inspect.py --folder data/test_images --output outputs --json outputs/report.json
```

### Use your own reference and test folders

```powershell
python inspect.py --image path/to/new_assembly.jpg --references path/to/good_references --output outputs
```

At least two good reference images are required. The program accepts PNG, JPG, JPEG, and WEBP images.

### Web interface (Streamlit)

```powershell
streamlit run app.py
```

This opens a browser UI (default `http://localhost:8501`) where you can:

- use the bundled good references or upload your own (sidebar)
- pick sample test images or upload new ones, then click **Run inspection**
- see an OK / NOT OK summary, original vs. annotated images, and per-zone distance/threshold tables
- download the summary CSV, full JSON report, annotated and rectified images
- view all inspection zones drawn on a rectified reference in the **Inspection zones** tab

Annotated images from the web UI are saved to `outputs/streamlit/` by default.

## 5. Output

For each input, the program writes `outputs/<image-name>_annotated.jpg`.

- Green rectangle: inspection zone resembles the supplied good references.
- Red rectangle: inspection zone differs beyond the learned threshold / geometric check.
- The number on each rectangle maps to the ordered component list in `DOCUMENTATION.md`.

Folder mode also writes:
- `outputs/summary.csv`
- `outputs/report.json` only when `--json outputs/report.json` is supplied.

The console prints a verdict and each failed inspection zone.

## 6. Assumptions

1. The assembly is on the supplied blue rectangular plate and the plate is visible.
2. The camera is approximately top-down; translation, small rotation, and mild perspective changes can be corrected using the plate boundary.
3. Lighting and exposure are reasonably close to the supplied examples.
4. The three `reference_good` images represent valid assemblies.
5. Each component remains within its configured region after plate rectification.
6. The gears may rotate freely; the descriptor uses colour/texture statistics rather than requiring identical tooth orientation.
7. The idler gear outer-tooth-ring check uses a fixed approximate centre and radius in rectified plate coordinates.
8. A zone that differs substantially from the good examples is reported as `MISSING_OR_MISPLACED`. This is an anomaly label, not proof of the exact physical cause.

## 7. Known limitations

- This is a small-data classical-CV baseline, not a production-certified inspection system.
- Only three good examples and no labelled faulty training examples were provided. Thresholds are therefore heuristic.
- Some inspection zones overlap because parts are physically close. A missing component can affect neighbouring zones.
- The current program does not independently count every individual screw or distinguish every possible wrong screw type.
- The output gear washer/nut, circlips, and small fasteners are subtle and can be difficult to verify under different lighting, blur, or occlusion.
- The idler gear geometry check is calibrated to the supplied camera framing and may need recalibration for a substantially different view.
- `OK` means all configured checks passed; it does not guarantee every microscopic defect or every possible misplaced component has been detected.

## 8. Suggested improvements

1. Collect 30–100 good images across lighting and pose variation.
2. Collect labelled examples for each fault type and build a per-component validation set.
3. Replace broad overlapping zones with instance segmentation or dedicated detectors for each component.
4. Add explicit geometric checks for bolt count, gear centres, radii, concentricity, circlip shape, and connector insertion depth.
5. Calibrate thresholds using a held-out validation set and report per-component precision/recall.
6. Add confidence scores and a human-review state for uncertain cases.

## 9. Interview explanation

Start with the problem: verify the assembly against known-good examples despite small camera movement. Explain the plate rectification, reference feature comparison, component ROIs, anomaly thresholds, and annotated output. Be clear that the three reference images are insufficient to claim universal fault coverage. See `APPROACH.md` for the concise submission write-up and `DOCUMENTATION.md` for the technical details.
