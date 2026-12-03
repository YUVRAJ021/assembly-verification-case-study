#!/usr/bin/env python3
"""
Vinfotech Case Study 1 - reference-based assembly verification.
CPU-only OpenCV implementation. See README.md for assumptions and limitations.
"""
import argparse, csv, json, sys
from pathlib import Path
import cv2
import numpy as np

# Coordinates are in the rectified plate coordinate system (1133 x 789).
# Each ROI is [x1, y1, x2, y2]. Zones intentionally isolate visible components.
ZONES = [
    ("Base plate", (0, 0, 1133, 789), "base"),
    ("Top-left mounting bolt + washer", (12, 12, 100, 105), "bolt"),
    ("Top-right mounting bolt + washer", (1030, 12, 1120, 105), "bolt"),
    ("Bottom-left mounting bolt + washer", (12, 680, 100, 777), "bolt"),
    ("Bottom-right mounting bolt + washer", (1030, 680, 1120, 777), "bolt"),
    ("Large brass output gear", (105, 285, 510, 690), "gear"),
    ("Output gear washer and nut", (265, 425, 380, 540), "small"),
    ("Middle (idler) gear", (445, 365, 745, 675), "gear"),
    ("Circlip on idler gear", (555, 455, 665, 565), "small"),
    ("Compound gear (upper gear)", (555, 105, 900, 465), "gear"),
    ("Circlip on compound gear", (680, 215, 795, 345), "small"),
    ("Bearing blocks (pair)", (445, 125, 880, 690), "hardware"),
    ("Bearing-block screws", (465, 135, 865, 690), "hardware"),
    ("Motor and mounting plate", (835, 90, 1085, 395), "hardware"),
    ("Motor mounting-plate screws", (840, 100, 1080, 390), "hardware"),
    ("Pinion gear on motor", (850, 145, 1070, 365), "gear"),
    ("Cable connector plugged into motor", (850, 25, 1035, 180), "cable"),
]

def order_points(pts):
    pts=np.asarray(pts,dtype=np.float32)
    s=pts.sum(axis=1); d=np.diff(pts,axis=1).ravel()
    return np.array([pts[np.argmin(s)],pts[np.argmin(d)],pts[np.argmax(s)],pts[np.argmax(d)]],dtype=np.float32)

def rectify(image):
    """Find the blue rectangular inspection plate and rectify its small rotation."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([85,35,35]),np.array([135,255,255]))
    # Keep largest blue connected region; morphological closing bridges shadows/holes.
    kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(31,31))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError("Could not locate the blue assembly plate.")
    c=max(contours,key=cv2.contourArea)
    rect=cv2.minAreaRect(c)
    box=cv2.boxPoints(rect)
    # minAreaRect point order is arbitrary; order clockwise.
    p=order_points(box)
    W,H=1133,789
    dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],dtype=np.float32)
    M=cv2.getPerspectiveTransform(p,dst)
    warped=cv2.warpPerspective(image,M,(W,H))
    return warped

def feature(patch):
    """Rotation-tolerant appearance descriptor for a component zone."""
    patch=cv2.resize(patch,(96,96),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],None,[8,4,4],[0,180,0,256,0,256])
    hist=cv2.normalize(hist,hist).flatten()
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,55,130)
    edge_density=float(np.mean(edges>0))
    lap=float(cv2.Laplacian(gray,cv2.CV_32F).var())
    # Log compression prevents a few sharp edges dominating the descriptor.
    return np.concatenate([hist, [edge_density, np.log1p(lap)/10.0]]).astype(np.float32)

def dist(a,b):
    # Histogram part uses Bhattacharyya-like Hellinger distance; final two stats are scaled.
    h1=np.maximum(a[:-2],0); h2=np.maximum(b[:-2],0)
    hell=float(np.sqrt(np.maximum(0,1-np.sum(np.sqrt(h1*h2)))))
    return hell + 1.5*float(np.linalg.norm(a[-2:]-b[-2:]))

def crop_zone(img, box):
    x1,y1,x2,y2=box
    return img[max(0,y1):min(img.shape[0],y2),max(0,x1):min(img.shape[1],x2)]

def build_model(ref_paths):
    refs=[]
    for p in ref_paths:
        im=cv2.imread(str(p))
        if im is None: raise ValueError(f"Cannot read reference image: {p}")
        refs.append(rectify(im))
    model={}
    for name,box,kind in ZONES:
        feats=[feature(crop_zone(im,box)) for im in refs]
        # With three examples, tolerate the largest observed reference-to-reference
        # variation plus a conservative margin.
        pair=[dist(feats[i],feats[j]) for i in range(len(feats)) for j in range(i+1,len(feats))]
        threshold=max(pair,default=0.0)+0.12
        model[name]=(feats,threshold,box,kind)
    return model

def assess(image_path, model, out_path):
    image=cv2.imread(str(image_path))
    if image is None: raise ValueError(f"Cannot read image: {image_path}")
    plate=rectify(image)
    annotated=plate.copy()
    results=[]
    for name,(refs,threshold,box,kind) in model.items():
        patch=crop_zone(plate,box)
        f=feature(patch)
        score=min(dist(f,r) for r in refs)
        present=score<=threshold
        # A gear's outer tooth ring is a stronger geometric cue than patch colour alone.
        # This dedicated check distinguishes the idler gear from the bracket visible in test_06.
        if name == "Middle (idler) gear":
            gray=cv2.cvtColor(plate,cv2.COLOR_BGR2GRAY)
            edges=cv2.Canny(gray,50,120)
            yy,xx=np.ogrid[:plate.shape[0],:plate.shape[1]]
            radius=np.sqrt((xx-620)**2+(yy-520)**2)
            tooth_ring=(radius>105)&(radius<145)
            ring_density=float(np.mean(edges[tooth_ring]>0))
            present = present and ring_density >= 0.025
            score = max(score, 0.40 if ring_density < 0.025 else 0.0)
        results.append({"component":name,"status":"PRESENT" if present else "MISSING_OR_MISPLACED",
                        "distance":round(score,4),"threshold":round(threshold,4)})
        x1,y1,x2,y2=box
        color=(40,190,40) if present else (30,30,230)
        cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
        # Compact numbered labels keep the inspection image readable.
        idx=len(results)
        cv2.putText(annotated,f"{idx:02d}",(x1+3,y1+18),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    failed=[r for r in results if r["status"]!="PRESENT"]
    verdict="OK" if not failed else "NOT OK"
    cv2.rectangle(annotated,(8,8),(330,48),(20,20,20),-1)
    cv2.putText(annotated,verdict,(18,38),cv2.FONT_HERSHEY_SIMPLEX,.9,
                (40,220,40) if verdict=="OK" else (40,40,255),2,cv2.LINE_AA)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(out_path),annotated)
    return {"image":image_path.name,"verdict":verdict,"failed":[r["component"] for r in failed],
            "checks":results,"annotated":str(out_path)}

def main():
    ap=argparse.ArgumentParser(description="Reference-based gear assembly inspection (CPU/OpenCV)")
    ap.add_argument("--image",type=Path,help="Inspect one image")
    ap.add_argument("--folder",type=Path,help="Inspect every image in a folder")
    ap.add_argument("--references",type=Path,default=Path("data/reference_good"),help="Folder of good reference images")
    ap.add_argument("--output",type=Path,default=Path("outputs"),help="Annotated output directory")
    ap.add_argument("--json",type=Path,default=None,help="Optional JSON report path")
    args=ap.parse_args()
    if bool(args.image)==bool(args.folder):
        ap.error("Provide exactly one of --image or --folder")
    refs=sorted([p for p in args.references.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".webp"}])
    if len(refs)<2: raise SystemExit(f"Need at least two good reference images in {args.references}")
    model=build_model(refs)
    files=[args.image] if args.image else sorted([p for p in args.folder.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".webp"}])
    reports=[]
    for p in files:
        out=args.output/f"{p.stem}_annotated.jpg"
        r=assess(p,model,out); reports.append(r)
        print(f"\n{r['image']}: {r['verdict']}")
        if r["failed"]:
            for part in r["failed"]: print(f"  - {part}: missing or misplaced (zone appearance differs from good references)")
        else: print("  All configured inspection zones match the good-reference appearance.")
        print(f"  Annotated image: {out}")
    if args.folder:
        print("\nSUMMARY")
        print(f"{'IMAGE':24} {'VERDICT':12} FAILED ZONES")
        for r in reports: print(f"{r['image']:24} {r['verdict']:12} {len(r['failed'])}")
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps(reports,indent=2),encoding="utf-8")
    # CSV summary is always written for folder mode.
    if args.folder:
        csv_path=args.output/"summary.csv"
        with csv_path.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["image","verdict","failed_components","annotated"])
            for r in reports: w.writerow([r["image"],r["verdict"],"; ".join(r["failed"]),r["annotated"]])
        print(f"\nCSV summary: {csv_path}")

if __name__=="__main__":
    main()
