# How It Works: Gear Assembly Verification

This document explains, step by step, how the project checks a gear-assembly photo and decides **OK** or **NOT OK**. It also lists the important files and what each one does.

---

## 1. Important files

| File / folder | What it is | Why it matters |
|---|---|---|
| `assembly_inspector.py` | Core inspection engine and command-line tool | All the computer-vision logic lives here: plate detection, zone checks, verdict, annotated output, CSV/JSON reports. |
| `app.py` | Streamlit web interface | Browser UI on top of `assembly_inspector.py`. It does not change the inspection logic; it only calls its functions. |
| `requirements.txt` | Python dependencies | `opencv-python`, `numpy` (engine) and `streamlit`, `pandas` (web UI). |
| `data/reference_good/` | 3 known-good assembly photos | Used to "learn" what each component should look like. At least 2 are required. |
| `data/test_images/` | 10 sample test photos | Images to inspect (6 `.webp` + 4 `.png`). |
| `outputs/` | Generated results (CLI) | `*_annotated.jpg`, `summary.csv`, and `report.json` (when `--json` is passed). |
| `outputs/streamlit/` | Generated results (web UI) | Annotated images saved by the Streamlit app. |
| `README.md` | Setup and usage guide | Installation, commands, assumptions, limitations. |
| `DOCUMENTATION.md` | Technical reference | Pipeline diagram, zone list, descriptor details. |
| `APPROACH.md` | ~200-word summary | Short write-up of the method for submission. |
| `HOW_IT_WORKS.md` | This file | Step-by-step walkthrough. |

### Key functions in `assembly_inspector.py`

| Function / constant | Role |
|---|---|
| `ZONES` | List of 17 inspection zones: name, box `(x1, y1, x2, y2)`, and type. |
| `order_points()` | Sorts 4 corner points into top-left, top-right, bottom-right, bottom-left order. |
| `rectify()` | Finds the blue plate and straightens it into a fixed 1133 × 789 image. |
| `feature()` | Turns a zone crop into a numeric "fingerprint" (colour + texture). |
| `dist()` | Measures how different two fingerprints are. |
| `crop_zone()` | Cuts a zone out of the straightened plate. |
| `build_model()` | Builds fingerprints and thresholds from the good reference images. |
| `assess()` | Inspects one image, draws the annotated output, returns the verdict. |
| `main()` | Command-line entry point (`--image` / `--folder`). |

---

## 2. The pipeline at a glance

```text
 Good reference images ──► rectify ──► crop 17 zones ──► fingerprints + thresholds   (MODEL)
                                                                     │
 Test image ──► rectify ──► crop 17 zones ──► fingerprints ──► compare with MODEL
                                                                     │
                                                    each zone: PRESENT or MISSING_OR_MISPLACED
                                                                     │
                                         all PRESENT → OK      any missing → NOT OK
                                                                     │
                                            annotated image + CSV / JSON report
```

The process has two phases:
- **Phase A – Learn** from the good references (done once).
- **Phase B – Inspect** each test image against what was learned.

---

## 3. Phase A – Learning from good references (`build_model`)

### Step A1: Load the reference images
Every image in `data/reference_good/` (PNG, JPG, JPEG, WEBP) is read with OpenCV.

### Step A2: Straighten each reference (`rectify`)
Each photo is aligned onto the same flat 1133 × 789 grid (see Step B2 for details). After this, every component sits at the same pixel position in every image.

### Step A3: Fingerprint each zone (`feature`)
For each of the 17 zones, the zone is cropped and turned into a fingerprint (see Step B4).

### Step A4: Set a threshold per zone
The good references are compared with each other, zone by zone:

```
threshold = (largest difference between any two good references) + 0.12
```

The largest difference shows how much a correct assembly can naturally vary (lighting, gear rotation, and so on). The extra `0.12` is a safety margin. Each zone gets its own threshold.

**Result:** a model holding, for every zone, the reference fingerprints, the threshold, the box, and the type.

---

## 4. Phase B – Inspecting a test image (`assess`)

### Step B1: Read the image
The test photo is loaded. If it cannot be read, an error is raised.

### Step B2: Find and straighten the blue plate (`rectify`)
1. Convert the image from BGR to **HSV** colour space (easier to pick out a colour).
2. Keep only **blue** pixels (hue 85–135) to make a mask.
3. Apply **morphological closing** (31 × 31) to fill holes left by the parts sitting on the plate.
4. Find the **largest blue contour**: this is the plate.
5. Fit a **minimum-area rectangle** around it and get its 4 corners.
6. Sort the corners (`order_points`) and apply a **perspective warp** to a fixed **1133 × 789** image.

This removes small shifts, rotation, and mild camera tilt. If no blue plate is found, the image fails with *"Could not locate the blue assembly plate."*

### Step B3: Crop the 17 inspection zones (`crop_zone`)
Each zone in `ZONES` is a fixed rectangle on the straightened plate:

| # | Zone | # | Zone |
|---:|---|---:|---|
| 1 | Base plate | 10 | Compound gear (upper gear) |
| 2 | Top-left mounting bolt + washer | 11 | Circlip on compound gear |
| 3 | Top-right mounting bolt + washer | 12 | Bearing blocks (pair) |
| 4 | Bottom-left mounting bolt + washer | 13 | Bearing-block screws |
| 5 | Bottom-right mounting bolt + washer | 14 | Motor and mounting plate |
| 6 | Large brass output gear | 15 | Motor mounting-plate screws |
| 7 | Output gear washer and nut | 16 | Pinion gear on motor |
| 8 | Middle (idler) gear | 17 | Cable connector plugged into motor |
| 9 | Circlip on idler gear | | |

The numbers match the labels drawn on the annotated images.

### Step B4: Make a fingerprint for each zone (`feature`)
Each crop is resized to 96 × 96, then three measurements are combined:

| Part | What it captures |
|---|---|
| **HSV colour histogram** (8 × 4 × 4 = 128 bins) | The mix of colours, e.g. brass gear vs. blue plate vs. silver bolt. |
| **Edge density** (Canny) | How many edges there are; gear teeth and screws create many. |
| **Texture sharpness** (Laplacian variance, log-scaled) | How detailed or busy the surface is. |

These measurements do not depend on exactly where the gear teeth point, so freely rotating gears do not cause false failures.

### Step B5: Compare against the references (`dist`)
For each zone:
1. Compute the distance from the test fingerprint to **each** reference fingerprint.
   - Colour part: Hellinger distance between histograms (0 = identical).
   - Texture part: difference in edge density and sharpness, × 1.5.
2. Keep the **smallest** distance (closest good example).
3. Decide:
   - `distance ≤ threshold` → **PRESENT**
   - `distance > threshold` → **MISSING_OR_MISPLACED**

### Step B6: Extra check for the middle (idler) gear
When the idler gear is missing, the bracket underneath can look similar in colour. So this zone gets a shape check as well:
- Look at a ring (radius 105–145 px) around the gear centre (620, 520).
- Measure the edge density in that ring, which is where the gear teeth are.
- If it is below **0.025**, there are no teeth, so the gear is marked **MISSING_OR_MISPLACED**.

### Step B7: Draw the annotated image
- **Green** box = PRESENT, **red** box = MISSING_OR_MISPLACED.
- Each box is labelled with its zone number (`01`–`17`).
- The verdict (`OK` or `NOT OK`) is written in the top-left corner.
- Saved as `<image-name>_annotated.jpg`.

### Step B8: Final verdict
- All 17 zones PRESENT → **OK**
- Any zone failed → **NOT OK**, and the failed component names are listed.

---

## 5. How to run

### Setup (once, PowerShell)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option 1 – Web interface (Streamlit)
```powershell
streamlit run app.py
```
Then open `http://localhost:8501`.

1. **Sidebar:** choose *Default folder* (bundled references) or *Upload my own*. Wait for **"Reference model ready (17 zones)"**.
2. **Inspect tab:** choose *Sample test images* or *Upload images*.
3. Click **Run inspection**.
4. Review the results:
   - Counts: images inspected / OK / NOT OK / errors
   - Summary table, with **Summary CSV** and **Full JSON report** downloads
   - Per image: verdict, failed components, original vs. annotated image, a check table (distance, threshold, margin), and downloads for the annotated and straightened images
5. **Inspection zones tab:** shows all 17 zones drawn on a straightened reference, with their coordinates and learned thresholds.

### Option 2 – Command line
```powershell
# One image
python assembly_inspector.py --image data/test_images/test_01.webp

# Whole folder + JSON report
python assembly_inspector.py --folder data/test_images --output outputs --json outputs/report.json

# Custom references
python assembly_inspector.py --image my_photo.jpg --references path/to/good_refs
```

> Note: `README.md` refers to `inspect.py`; the actual script is `assembly_inspector.py`.

---

## 6. How the web app is wired (`app.py`)

| Step | What happens |
|---|---|
| 1 | The sidebar collects reference images (folder or upload) as `(name, bytes)` pairs. |
| 2 | `get_model()` writes them to a temp folder and calls `build_model()`. The model is **cached**, so it is rebuilt only when the reference files change. |
| 3 | The user selects or uploads test images and clicks **Run inspection**. |
| 4 | `run_inspection()` saves each image to a temp file and calls `assess()`. It also calls `rectify()` to provide the straightened-plate download. |
| 5 | If an image fails (e.g. no blue plate), it is marked **ERROR** instead of crashing the app. |
| 6 | Results are kept in `st.session_state`, so clicking a download button does not clear them. |
| 7 | Tables are built with pandas; statuses are coloured green or red. |

---

## 7. Reading the results

| Field | Meaning |
|---|---|
| `verdict` | `OK`, `NOT OK`, or `ERROR` (web UI only). |
| `failed` | Names of the zones that failed. |
| `status` | `PRESENT` or `MISSING_OR_MISPLACED` for each zone. |
| `distance` | How different the zone is from the closest good reference (lower = more similar). |
| `threshold` | The highest distance still accepted for that zone. |
| `margin` (web UI) | `threshold − distance`. Positive = passed; negative = failed; close to 0 = borderline. |

Example from `outputs/report.json`:
```json
{ "component": "Base plate", "status": "PRESENT", "distance": 0.0076, "threshold": 0.1401 }
```

---

## 8. Current results on the sample images

| Image | Verdict |
|---|---|
| test_01.webp | OK |
| test_02.webp | OK |
| test_03.webp | OK |
| test_04.webp | NOT OK |
| test_05.webp | OK |
| test_06.webp | NOT OK |
| test_07.png | NOT OK |
| test_08.png | NOT OK |
| test_09.png | NOT OK |
| test_10.png | NOT OK |

The CLI and the web app give the same verdicts. These are the program's outputs, not independently verified ground truth.

---

## 9. Changing the behaviour

| To change… | Edit |
|---|---|
| Zone positions or add a zone | `ZONES` in `assembly_inspector.py` (coordinates on the 1133 × 789 straightened plate) |
| How strict the checks are | The `+ 0.12` margin in `build_model()` (higher = more lenient) |
| Blue plate colour range | The `inRange` HSV values in `rectify()` |
| Idler gear tooth check | The centre `(620, 520)`, radius `105–145`, and `0.025` limit in `assess()` |
| What "good" looks like | Add more photos to `data/reference_good/` (more variety = more reliable thresholds) |

---

## 10. Limitations (short version)

- Only 3 good references, so the thresholds are heuristic.
- Some zones overlap, so one missing part can make a neighbouring zone fail too.
- Small parts (circlips, washers, screws) are hard to verify under different lighting or blur.
- It assumes a roughly top-down camera with the blue plate fully visible.
- `MISSING_OR_MISPLACED` means the zone looks different from the references, not a confirmed physical cause.

See `README.md` sections 6–8 for the full list and suggested improvements.
