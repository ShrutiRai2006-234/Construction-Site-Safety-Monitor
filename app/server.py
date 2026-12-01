"""Construction Safety Monitor - dashboard backend (FastAPI). Run: python -m app.server  (binds 127.0.0.1:8000)."""
import csv, io, json, re, subprocess, sys, threading, time, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import truststore; truststore.inject_into_ssl()
import cv2
import numpy as np
import torch
import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from app.codemap import router as codemap_router
from csm.data import CROP_NAMES, FIGS, MODELS, REPORTS, ROOT
from csm.engine import CFG, DEV, INC, REVIEW, Engine, Store, load_zones
from csm.models import grad_cam, preprocess
from csm.safety import DEFAULT_POLICY

UP, EXP = ROOT / "data/uploads", ROOT / "data/exports"
for d in (UP, EXP, REVIEW / "verified"): d.mkdir(parents=True, exist_ok=True)
CAM_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
JOBS = {"lab_unit1": ["tools/lab_unit1.py"], "lab_unit2": ["tools/lab_unit2.py"], "lab_unit3": ["tools/lab_unit3.py"],
        "train_lstm": ["tools/train_lstm.py"], "evaluate_detectors": ["tools/evaluate_detectors.py"], "tests": ["-m", "pytest", "-q", "tests"]}

store = Store(); engine = Engine(store); lock = threading.Lock()
app = FastAPI(title="Construction Safety Monitor")


def placeholder(text):
    img = np.full((540, 960, 3), (28, 24, 22), np.uint8)
    cv2.putText(img, text, (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 160, 170), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


class Runner:
    def __init__(self):
        self.jpeg, self.raw, self.thread, self.stop_evt = placeholder("No source - choose Webcam, Video, Image or Demo"), None, None, threading.Event()
        self.state = {"status": "idle", "kind": None, "name": None, "export": None, "progress": None}; self.show_seg = False

    def stop(self):
        self.stop_evt.set()
        if self.thread and self.thread.is_alive(): self.thread.join(timeout=5)
        if self.state["status"] == "running": self.state["status"] = "stopped"

    def start(self, kind, src, camera, name):
        self.stop(); self.stop_evt = threading.Event()
        with lock: engine.reset(camera)
        self.state = {"status": "running", "kind": kind, "name": name, "export": None, "progress": 0.0, "started": time.time()}
        self.thread = threading.Thread(target=self._loop, args=(kind, src), daemon=True); self.thread.start()

    def _emit(self, frame, out):
        self.raw = cv2.imencode(".jpg", frame)[1].tobytes(); self.jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _loop(self, kind, src):
        try:
            if kind == "demo":  # test-split images as a playlist; each held 20 frames (no temporal meaning between images)
                paths = sorted((ROOT / "data/processed/construction_ppe/images/test").glob("*.jpg"))
                i = 0
                while not self.stop_evt.is_set() and paths:
                    frame = cv2.imread(str(paths[i % len(paths)])); frame = cv2.resize(frame, (1280, int(1280 * frame.shape[0] / frame.shape[1])))
                    with lock:  # unrelated image: close/forget all tracks, keep trend + alert history
                        engine.rules.expire(time.time(), ttl=-1); engine.lstm_state.clear(); engine.health.ref_hist = None
                        engine.rules._last.clear()  # ids restart per image, so cooldowns from the previous image don't apply
                    for _ in range(20):
                        if self.stop_evt.is_set(): break
                        with lock: out = engine.process(frame, track=False, show_seg=self.show_seg)
                        self._emit(frame, out)
                    i += 1; self.state["progress"] = (i % len(paths)) / len(paths)
                return
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if kind == "webcam" else cv2.VideoCapture(str(src))
            if not cap.isOpened():
                self.state["status"] = "error"; self.jpeg = placeholder("Cannot open source (camera busy / unsupported file)"); return
            fps = cap.get(cv2.CAP_PROP_FPS) or 25; total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            writer, n, t_start, fails = None, 0, time.time(), 0
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    if kind == "webcam" and fails < 50:
                        fails += 1; engine.last_health = engine.health.check(None); time.sleep(0.1); continue
                    break
                fails = 0
                now = t_start + n / fps if kind == "video" else time.time()  # video: rules run on video time
                with lock: out = engine.process(frame, now=now, show_seg=self.show_seg)
                if kind == "video":
                    if writer is None:
                        p = EXP / f"{Path(self.state['name']).stem}_{engine.session}_annotated.mp4"; self.state["export"] = p.name
                        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
                    writer.write(out); self.state["progress"] = n / total if total else None
                self._emit(frame, out); n += 1
            cap.release()
            if writer: writer.release()
            if kind == "webcam" and fails >= 50: self.jpeg = placeholder("Camera disconnected")
        except Exception as e:  # keep the server alive; surface the error in the UI
            self.state["error"] = repr(e); self.state["status"] = "error"; self.jpeg = placeholder(f"Error: {e}"[:70]); raise
        finally:
            if self.state["status"] == "running": self.state["status"] = "finished"


runner = Runner(); jobs = {}


# ---------------- live ----------------
@app.get("/stream.mjpg")
def stream():
    def gen():
        last = None
        while True:
            j = runner.jpeg
            if j is not last:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"; last = j
            time.sleep(0.03)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    with lock: s = engine.stats()
    s["runner"] = runner.state; s["show_seg"] = runner.show_seg
    s["totals"] = store.q("SELECT type, severity, COUNT(*) n FROM alerts GROUP BY type, severity", fetch=True)
    s["review_pending"] = store.q("SELECT COUNT(*) n FROM review WHERE verdict='pending'", fetch=True)[0]["n"]
    s["gpu"] = torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU"
    return s


def _cam(c):
    if not CAM_RE.match(c or ""): raise HTTPException(400, "camera id must be 1-32 chars [A-Za-z0-9_-]")
    return c


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mov", ".mkv"}: raise HTTPException(400, "unsupported file type")
    p = UP / f"{uuid.uuid4().hex[:10]}{ext}"; p.write_bytes(await file.read())
    return {"path": p.name, "name": file.filename, "kind": "image" if ext in {".jpg", ".jpeg", ".png", ".bmp"} else "video"}


@app.post("/api/source")
def source(body: dict = Body(...)):
    kind, cam = body.get("kind"), _cam(body.get("camera", "cam0"))
    if kind == "stop": runner.stop(); return runner.state
    if kind == "webcam": runner.start("webcam", int(body.get("index", 0)), cam, f"webcam {int(body.get('index', 0))}"); return runner.state
    if kind == "demo": runner.start("demo", None, cam, "demo playlist (test split)"); return runner.state
    p = UP / Path(body.get("path", "")).name  # name only: no path traversal
    if not p.exists(): raise HTTPException(404, "upload not found")
    if kind == "video": runner.start("video", p, cam, body.get("name", p.name)); return runner.state
    if kind == "image":
        runner.stop(); frame = cv2.imread(str(p))
        if frame is None: raise HTTPException(400, "cannot decode image")
        with lock:
            engine.reset(cam); out = None
            for _ in range(engine.rules.p["window_frames"]): out = engine.process(frame, track=False, show_seg=runner.show_seg)  # fill rule window
            s = engine.stats()
        name = f"{p.stem}_annotated.jpg"; cv2.imwrite(str(EXP / name), out); runner._emit(frame, out)
        runner.state = {"status": "finished", "kind": "image", "name": body.get("name", p.name), "export": name, "progress": 1.0}
        return {**runner.state, "tracks": s["tracks"]}
    raise HTTPException(400, "kind must be webcam|video|image|demo|stop")


@app.post("/api/segmentation")
def toggle_seg(body: dict = Body(...)):
    runner.show_seg = bool(body.get("on")); return {"show_seg": runner.show_seg}


@app.get("/api/snapshot")
def snapshot():
    return Response(runner.raw or runner.jpeg, media_type="image/jpeg")


@app.get("/exports/{name}")
def export(name: str):
    p = EXP / Path(name).name
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p, filename=p.name)


# ---------------- zones & policy ----------------
@app.get("/api/zones/{camera}")
def get_zones(camera: str): return load_zones(_cam(camera))


@app.put("/api/zones/{camera}")
def put_zones(camera: str, body: dict = Body(...)):
    zones = []
    for z in body.get("zones", []):
        pts = z.get("points", [])
        if len(pts) < 3 or not all(len(p) == 2 and 0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in pts): raise HTTPException(400, "zone needs >=3 normalised points")
        zones.append({"name": str(z.get("name", "zone"))[:40], "points": [[float(a), float(b)] for a, b in pts]})
    cfg = {"camera": _cam(camera), "coords": "normalised image coordinates (x/width, y/height)", "zones": zones}
    (CFG / f"zones_{camera}.json").write_text(json.dumps(cfg, indent=1))
    with lock:
        if engine.camera == camera: engine.zones = zones
    return cfg


@app.get("/api/policy")
def get_policy():
    with lock: return engine.rules.p


@app.put("/api/policy")
def put_policy(body: dict = Body(...)):
    new = {}
    for k, v in body.items():
        if k not in DEFAULT_POLICY or k == "severity": continue
        d = DEFAULT_POLICY[k]
        try: new[k] = bool(v) if isinstance(d, bool) else type(d)(v)
        except (TypeError, ValueError): raise HTTPException(400, f"bad value for {k}")
    pf = CFG / "policy.json"; saved = json.loads(pf.read_text()) if pf.exists() else {}
    pf.write_text(json.dumps({**saved, **new}, indent=1))
    with lock: engine.rules.p.update(new)
    return engine.rules.p


# ---------------- incidents ----------------
@app.get("/api/alerts")
def alerts(limit: int = 300, type: str = "", severity: str = "", status: str = ""):
    sql, args = "SELECT * FROM alerts WHERE 1=1", []
    for col, v in (("type", type), ("severity", severity), ("status", status)):
        if v: sql += f" AND {col}=?"; args.append(v)
    return store.q(sql + " ORDER BY uid DESC LIMIT ?", (*args, min(limit, 2000)), fetch=True)


@app.post("/api/alerts/{uid}/ack")
def ack(uid: int):
    r = store.q("SELECT session,id FROM alerts WHERE uid=?", (uid,), fetch=True)
    if not r: raise HTTPException(404)
    store.q("UPDATE alerts SET status='acknowledged' WHERE uid=?", (uid,))
    with lock:
        if r[0]["session"] == engine.session: engine.rules.acknowledge(r[0]["id"])
    return {"ok": True}


@app.post("/api/alerts/{uid}/review")
def review_alert(uid: int, body: dict = Body(...)):
    v = body.get("verdict")
    if v not in ("confirmed", "false_alert", "pending"): raise HTTPException(400)
    store.q("UPDATE alerts SET review=? WHERE uid=?", (v, uid)); return {"ok": True}


@app.get("/api/alerts.csv")
def alerts_csv():
    rows = store.q("SELECT * FROM alerts ORDER BY uid", fetch=True); buf = io.StringIO()
    if rows: w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=safety_alerts.csv"})


@app.get("/api/report.pdf")
def report_pdf():
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    rows = store.q("SELECT * FROM alerts ORDER BY uid DESC LIMIT 200", fetch=True); ss = getSampleStyleSheet(); buf = io.BytesIO()
    el = [Paragraph("Construction Site Safety - Incident Report", ss["Title"]),
          Paragraph(time.strftime("Generated %Y-%m-%d %H:%M"), ss["Normal"]),
          Paragraph("Alerts are rule-based <b>potential</b> compliance observations for human review. They are not verified incidents "
                    "and must not be used for disciplinary or legal decisions.", ss["Italic"]), Spacer(1, 10)]
    by = {}
    for r in rows: by[(r["type"], r["severity"])] = by.get((r["type"], r["severity"]), 0) + 1
    el += [Paragraph("Summary", ss["Heading2"]), Table([["Type", "Severity", "Count"]] + [[a, b, c] for (a, b), c in sorted(by.items())]), Spacer(1, 10)]
    data = [["#", "Camera", "Worker", "Type", "Severity", "Start", "Duration s", "Status", "Review"]]
    for r in rows:
        data.append([r["uid"], r["camera"], r["track_id"], r["type"], r["severity"], time.strftime("%H:%M:%S", time.localtime(r["start"])),
                     f"{r['end'] - r['start']:.1f}", r["status"], r["review"]])
    t = Table(data, repeatRows=1); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                                          ("FONTSIZE", (0, 0), (-1, -1), 7), ("GRID", (0, 0), (-1, -1), .25, colors.grey)]))
    el += [Paragraph("Alert log (latest 200)", ss["Heading2"]), t, Spacer(1, 10), Paragraph("Screenshots (latest 6)", ss["Heading2"])]
    for r in rows[:6]:
        p = INC / (r["screenshot"] or "-")
        if p.exists(): el += [Paragraph(f"#{r['uid']} {r['message']}", ss["Normal"]), RLImage(str(p), width=400, height=225), Spacer(1, 6)]
    SimpleDocTemplate(buf, pagesize=A4).build(el)
    return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=safety_report.pdf"})


# ---------------- review queue ----------------
@app.get("/api/review")
def review_list(verdict: str = "pending", limit: int = 60):
    return store.q("SELECT * FROM review WHERE verdict=? ORDER BY uid DESC LIMIT ?", (verdict, min(limit, 500)), fetch=True)


@app.post("/api/review/{uid}")
def review_set(uid: int, body: dict = Body(...)):
    v, corrected = body.get("verdict"), body.get("corrected")
    if v not in ("confirmed", "false_alert", "corrected"): raise HTTPException(400)
    if v == "corrected" and corrected not in CROP_NAMES + ["Person", "not_a_person"]: raise HTTPException(400, "unknown class")
    r = store.q("SELECT * FROM review WHERE uid=?", (uid,), fetch=True)
    if not r: raise HTTPException(404)
    store.q("UPDATE review SET verdict=?, corrected=? WHERE uid=?", (v, corrected, uid))
    if v in ("confirmed", "corrected"):  # verified examples become candidates for the next training round
        label = corrected or f"{r[0]['kind']}_{r[0]['predicted']}"; d = REVIEW / "verified" / label; d.mkdir(parents=True, exist_ok=True)
        src = REVIEW / r[0]["image"]
        if src.exists(): (d / src.name).write_bytes(src.read_bytes())
    return {"ok": True}


# ---------------- model reports, explainability, jobs ----------------
@app.get("/api/reports")
def reports():
    out = {}
    for f in REPORTS.glob("*.json"):
        try: out[f.stem] = json.loads(f.read_text())
        except json.JSONDecodeError: out[f.stem] = {"error": "unreadable"}
    out["_figures"] = sorted(p.name for p in FIGS.glob("*.png"))
    out["_models"] = {p.name: round(p.stat().st_size / 2 ** 20, 1) for p in MODELS.glob("*.pt")}
    return out


@app.post("/api/gradcam")
async def gradcam(file: UploadFile = File(...)):
    if engine.cls is None: raise HTTPException(503, "classifier not trained yet")
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "cannot decode image")
    crops = []
    if max(img.shape[:2]) <= 200: crops = [img]
    else:
        with lock: r = engine.det.predict(img, conf=0.3, imgsz=832, verbose=False)[0]
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            if c in (0, 2, 6, 11) and len(crops) < 8:
                x1, y1, x2, y2 = b.astype(int); w, h = x2 - x1, y2 - y1
                crops.append(img[max(0, y1 - h // 7):y2 + h // 7, max(0, x1 - w // 7):x2 + w // 7])
    if not crops: raise HTTPException(422, "no helmet/vest evidence detected in this image")
    tiles, preds = [], []
    for c in crops:
        h, w = c.shape[:2]; s = 64 / max(h, w); c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))))
        pad = np.full((64, 64, 3), 114, np.uint8); y0, x0 = (64 - c.shape[0]) // 2, (64 - c.shape[1]) // 2; pad[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c
        x = preprocess(torch.from_numpy(cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))[None].to(DEV))
        with lock: cam, k, p = grad_cam(engine.cls, x)
        heat = cv2.applyColorMap((cam.cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_JET)
        big = lambda a: cv2.resize(a, (192, 192), interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([big(pad), big(cv2.addWeighted(pad, .55, heat, .45, 0))])
        cv2.putText(tile, f"{CROP_NAMES[k]} {p:.2f}", (6, 186), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile); preds.append({"class": CROP_NAMES[k], "prob": p})
    name = f"gradcam_{uuid.uuid4().hex[:8]}.png"; cv2.imwrite(str(EXP / name), np.vstack(tiles))
    return {"image": f"/exports/{name}", "predictions": preds}


@app.post("/api/jobs/{name}")
def run_job(name: str):
    if name not in JOBS: raise HTTPException(404, "unknown job")
    if jobs.get(name, {}).get("status") == "running": return jobs[name]
    log = ROOT / f"experiments/logs/job_{name}.log"; jobs[name] = {"status": "running", "started": time.time(), "log": log.name}

    def work():
        with open(log, "w") as f:
            rc = subprocess.call([sys.executable, *JOBS[name]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        jobs[name].update(status="passed" if rc == 0 else "failed", returncode=rc, finished=time.time())
    threading.Thread(target=work, daemon=True).start(); return jobs[name]


@app.get("/api/jobs")
def list_jobs():
    out = {}
    for k in JOBS:
        j = dict(jobs.get(k, {"status": "not run"})); p = ROOT / f"experiments/logs/job_{k}.log"
        j["tail"] = p.read_text(errors="replace")[-3000:] if p.exists() else ""; out[k] = j
    return out


app.include_router(codemap_router)
app.mount("/figures", StaticFiles(directory=FIGS), name="figures")
app.mount("/incidents", StaticFiles(directory=INC), name="incidents")
app.mount("/review-img", StaticFiles(directory=REVIEW), name="review")
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")

if __name__ == "__main__":
    if "--open" in sys.argv:  # models are already loaded at import, so the page is ready almost immediately
        import webbrowser; threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
