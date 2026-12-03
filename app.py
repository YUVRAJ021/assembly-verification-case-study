#!/usr/bin/env python3
"""
Streamlit frontend for the reference-based gear assembly inspector.

Run with:
    streamlit run app.py

All inspection logic lives in assembly_inspector.py; this file only handles
the UI: choosing references, uploading/selecting images, and showing results.
"""
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from assembly_inspector import ZONES, assess, build_model, rectify

APP_DIR = Path(__file__).resolve().parent
DEFAULT_REFS = APP_DIR / "data" / "reference_good"
DEFAULT_TESTS = APP_DIR / "data" / "test_images"
DEFAULT_OUTPUT = APP_DIR / "outputs" / "streamlit"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

st.set_page_config(page_title="Assembly Verification", page_icon="⚙️", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def list_images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def files_digest(items):
    """Stable hash of (name, bytes) pairs so the cached model rebuilds only when refs change."""
    h = hashlib.sha256()
    for name, data in items:
        h.update(name.encode())
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


@st.cache_resource(show_spinner="Building reference model…")
def get_model(digest: str, _ref_items):
    """Write reference images to a temp dir (build_model expects paths) and build the model."""
    tmp = Path(tempfile.mkdtemp(prefix="refs_"))
    paths = []
    for name, data in _ref_items:
        p = tmp / Path(name).name
        p.write_bytes(data)
        paths.append(p)
    return build_model(sorted(paths))


def run_inspection(items, model, out_dir: Path):
    """items: list of (name, bytes). Returns a list of report dicts (or error dicts)."""
    work = Path(tempfile.mkdtemp(prefix="inspect_"))
    reports = []
    progress = st.progress(0.0, text="Inspecting…")
    for i, (name, data) in enumerate(items, start=1):
        src = work / Path(name).name
        src.write_bytes(data)
        out = out_dir / f"{src.stem}_annotated.jpg"
        try:
            r = assess(src, model, out)
            r["_original"] = data
            r["_annotated"] = out.read_bytes()
            r["_rectified"] = cv2.imencode(".jpg", rectify(decode(data)))[1].tobytes()
        except Exception as e:  # e.g. blue plate not found, unreadable file
            r = {"image": name, "verdict": "ERROR", "failed": [], "checks": [],
                 "annotated": "", "error": str(e), "_original": data}
        reports.append(r)
        progress.progress(i / len(items), text=f"Inspected {i}/{len(items)}: {name}")
    progress.empty()
    return reports


def summary_csv(reports):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image", "verdict", "failed_components", "annotated"])
    for r in reports:
        w.writerow([r["image"], r["verdict"], "; ".join(r["failed"]) or r.get("error", ""), r["annotated"]])
    return buf.getvalue()


def public_report(reports):
    """Strip in-memory image bytes before JSON export."""
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in reports]


def zone_overlay(plate):
    """Draw all configured zones with their index numbers on a rectified plate."""
    img = plate.copy()
    palette = [(255, 170, 0), (0, 200, 255), (255, 0, 200), (0, 255, 120), (80, 80, 255)]
    for idx, (name, (x1, y1, x2, y2), kind) in enumerate(ZONES, start=1):
        color = palette[idx % len(palette)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{idx:02d}", (x1 + 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    return img


def verdict_badge(verdict):
    if verdict == "OK":
        st.success("✅  Verdict: **OK** — all inspection zones match the good references.")
    elif verdict == "NOT OK":
        st.error("❌  Verdict: **NOT OK** — one or more components are missing or misplaced.")
    else:
        st.warning("⚠️  Verdict: **ERROR** — the image could not be inspected.")


def style_status(val):
    if val == "PRESENT":
        return "color: #1b8a3a; font-weight: 600"
    if val == "MISSING_OR_MISPLACED":
        return "color: #d32f2f; font-weight: 600"
    return ""


# --------------------------------------------------------------------------- #
# Sidebar: references and settings
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Settings")

ref_source = st.sidebar.radio("Good reference images", ["Default folder", "Upload my own"],
                              help="At least two known-good assembly images are required.")
if ref_source == "Default folder":
    ref_items = [(p.name, p.read_bytes()) for p in list_images(DEFAULT_REFS)]
    st.sidebar.caption(f"`{DEFAULT_REFS.relative_to(APP_DIR)}` — {len(ref_items)} image(s)")
else:
    uploads = st.sidebar.file_uploader("Upload good references", type=["png", "jpg", "jpeg", "webp"],
                                       accept_multiple_files=True, key="ref_upload")
    ref_items = [(u.name, u.getvalue()) for u in uploads or []]

if ref_items:
    with st.sidebar.expander(f"Preview references ({len(ref_items)})"):
        for name, data in ref_items:
            img = decode(data)
            if img is not None:
                st.image(to_rgb(img), caption=name, width="stretch")

out_dir = Path(st.sidebar.text_input("Annotated output folder", str(DEFAULT_OUTPUT)))

st.sidebar.divider()
st.sidebar.markdown(
    "**How it works**  \n"
    "1. Find & rectify the blue plate  \n"
    "2. Crop each component zone  \n"
    "3. Compare colour/texture features to the good references  \n"
    "4. Flag zones whose distance exceeds the learned threshold"
)

model = None
if len(ref_items) < 2:
    st.sidebar.error("Need at least two good reference images.")
else:
    try:
        model = get_model(files_digest(ref_items), ref_items)
        st.sidebar.success(f"Reference model ready ({len(ZONES)} zones).")
    except Exception as e:
        st.sidebar.error(f"Could not build model: {e}")

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.title("Gear Assembly Verification")
st.caption("CPU-only, reference-based visual inspection using OpenCV. "
           "Upload assembly photos or pick sample images to get an OK / NOT OK verdict per image.")

tab_inspect, tab_zones = st.tabs(["🔍 Inspect", "🗺️ Inspection zones"])

# ----------------------------- Inspect tab --------------------------------- #
with tab_inspect:
    src = st.radio("Image source", ["Sample test images", "Upload images"], horizontal=True)

    items = []
    if src == "Sample test images":
        samples = list_images(DEFAULT_TESTS)
        if not samples:
            st.info(f"No sample images found in `{DEFAULT_TESTS}`.")
        else:
            chosen = st.multiselect("Choose images", [p.name for p in samples],
                                    default=[p.name for p in samples])
            items = [(p.name, p.read_bytes()) for p in samples if p.name in chosen]
    else:
        ups = st.file_uploader("Upload assembly images", type=["png", "jpg", "jpeg", "webp"],
                               accept_multiple_files=True, key="test_upload")
        items = [(u.name, u.getvalue()) for u in ups or []]

    run = st.button("Run inspection", type="primary", disabled=model is None or not items)
    if run:
        st.session_state["reports"] = run_inspection(items, model, out_dir)

    reports = st.session_state.get("reports")
    if reports:
        st.divider()
        n_ok = sum(r["verdict"] == "OK" for r in reports)
        n_bad = sum(r["verdict"] == "NOT OK" for r in reports)
        n_err = sum(r["verdict"] == "ERROR" for r in reports)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images inspected", len(reports))
        c2.metric("OK", n_ok)
        c3.metric("NOT OK", n_bad)
        c4.metric("Errors", n_err)

        summary = pd.DataFrame([{
            "Image": r["image"],
            "Verdict": r["verdict"],
            "Failed zones": len(r["failed"]),
            "Failed components": "; ".join(r["failed"]) or r.get("error", "—"),
        } for r in reports])
        st.subheader("Summary")
        st.dataframe(
            summary.style.map(
                lambda v: "color: #1b8a3a; font-weight: 600" if v == "OK"
                else ("color: #d32f2f; font-weight: 600" if v in ("NOT OK", "ERROR") else ""),
                subset=["Verdict"]),
            width="stretch", hide_index=True)

        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("⬇️ Summary CSV", summary_csv(reports), "summary.csv", "text/csv")
        d2.download_button("⬇️ Full JSON report", json.dumps(public_report(reports), indent=2),
                           "report.json", "application/json")

        st.subheader("Per-image results")
        for r in reports:
            icon = {"OK": "✅", "NOT OK": "❌"}.get(r["verdict"], "⚠️")
            with st.expander(f"{icon}  {r['image']} — {r['verdict']}", expanded=r["verdict"] != "OK"):
                verdict_badge(r["verdict"])
                if r["verdict"] == "ERROR":
                    st.code(r["error"])
                    st.image(to_rgb(decode(r["_original"])), caption="Original", width="stretch")
                    continue

                if r["failed"]:
                    st.markdown("**Missing or misplaced:** " + ", ".join(f"`{c}`" for c in r["failed"]))

                col_a, col_b = st.columns(2)
                col_a.image(to_rgb(decode(r["_original"])), caption="Original", width="stretch")
                col_b.image(to_rgb(decode(r["_annotated"])),
                            caption="Annotated (green = present, red = missing/misplaced)", width="stretch")

                checks = pd.DataFrame(r["checks"])
                checks.insert(0, "#", range(1, len(checks) + 1))
                checks["margin"] = (checks["threshold"] - checks["distance"]).round(4)
                checks.columns = ["#", "Component", "Status", "Distance", "Threshold", "Margin"]
                st.dataframe(checks.style.map(style_status, subset=["Status"]),
                             width="stretch", hide_index=True)

                b1, b2, _ = st.columns([1, 1, 3])
                b1.download_button("⬇️ Annotated image", r["_annotated"],
                                   f"{Path(r['image']).stem}_annotated.jpg", "image/jpeg",
                                   key=f"dl_ann_{r['image']}")
                b2.download_button("⬇️ Rectified plate", r["_rectified"],
                                   f"{Path(r['image']).stem}_rectified.jpg", "image/jpeg",
                                   key=f"dl_rect_{r['image']}")
        st.caption(f"Annotated images are also saved to `{out_dir}`.")

# ----------------------------- Zones tab ----------------------------------- #
with tab_zones:
    st.markdown("Zones are defined in the rectified plate coordinate system (1133 × 789). "
                "Each number matches the annotated images and the per-image check table.")
    thresholds = {}
    if model is not None:
        thresholds = {name: round(v[1], 4) for name, v in model.items()}

    if ref_items:
        try:
            plate = rectify(decode(ref_items[0][1]))
            st.image(to_rgb(zone_overlay(plate)),
                     caption=f"Zones drawn on rectified reference: {ref_items[0][0]}", width="stretch")
        except Exception as e:
            st.warning(f"Could not rectify reference image for preview: {e}")

    zones_df = pd.DataFrame([{
        "#": i,
        "Component": name,
        "Type": kind,
        "Box (x1, y1, x2, y2)": str(box),
        "Learned threshold": thresholds.get(name, None),
    } for i, (name, box, kind) in enumerate(ZONES, start=1)])
    st.dataframe(zones_df, width="stretch", hide_index=True)
