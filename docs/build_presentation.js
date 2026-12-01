// Builds docs/PRESENTATION.pptx. Every number is read from reports/*.json (the same files the dashboard reads);
// every file:line comes from configs/code_map.yaml resolved by app/codemap.py at build time.
// Run from the project root:  node docs/build_presentation.js   (needs: npm install pptxgenjs@3.12.0)
const fs = require("fs"), path = require("path"), { execFileSync } = require("child_process");
const pptxgen = require("pptxgenjs");
const ROOT = path.resolve(__dirname, "..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const M = J("reports/metrics.json"), D = J("reports/detection.json"), CL = J("reports/classifier.json"), L = J("reports/lstm.json");
const S = J("reports/segmentation.json"), V = J("reports/vae.json"), DS = J("reports/dataset_stats.json"), U1 = J("reports/unit1.json"), U2 = J("reports/unit2.json");
const PL = JSON.parse(execFileSync("python", ["-c",
  "import json,sys; sys.path.insert(0,'.'); from app.codemap import load_topics, resolve; print(json.dumps({t['id']: [resolve(p) for p in t['places']] for t in load_topics()}))"],
  { cwd: ROOT, encoding: "utf8" }));
const ref = (id, i = 0) => { const p = PL[id][i]; if (!p.line) throw new Error(`stale code map place ${id}/${i}`); return `${p.file}:${p.line}`; };
const csv = fs.readFileSync(path.join(ROOT, "experiments/yolo/ppe_yolo11s/results.csv"), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
const col = csv[0].indexOf("metrics/mAP50(B)"), ep1 = +csv[1][col], epN = +csv[csv.length - 1][col];
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%", n0 = (x) => Math.round(x).toLocaleString("en-US"), f = (x, d = 2) => Number(x).toFixed(d);
const Y = D.YOLO11s, RN = D["RetinaNet-R50-FPN"], C4 = M.classification, MY = M.detection.YOLO11s, LS = L.results;
const LSTM = LS["LSTM (p>0.5, 3 frames)"], THR = LS["Threshold (inside, 3 frames)"], MAV = LS["Moving average (proximity, 5 frames)"];
const TOT = (s) => Object.values(DS.boxes_per_class[s]).reduce((a, b) => a + b, 0);
const nhRow = MY.confusion[DS.classes.indexOf("no_helmet")], nhTotal = nhRow.reduce((a, b) => a + b, 0);
const rb = D.robustness_YOLO11s;
const PROJECT_TESTS = +execFileSync("python", ["-m", "pytest", "-q", "--collect-only", "tests"], { cwd: ROOT, encoding: "utf8" }).match(/(\d+) tests? collected/)[1];

const THEME = { name: "Site Safety", headFontFace: "Arial", bodyFontFace: "Calibri",
  colors: { dk1: "1F2328", lt1: "FFFFFF", dk2: "2B3138", lt2: "F2F3F5", accent1: "F5A524", accent2: "2E86AB", accent3: "2F9E62",
    accent4: "D64545", accent5: "6B7280", accent6: "FFD166", hlink: "2E86AB", folHlink: "6B7280" } };
const K = THEME.colors, INK = K.dk1, MUTE = K.accent5, ORANGE = K.accent1, BLUE = K.accent2, GREEN = K.accent3, RED = K.accent4, CARD = K.lt2;
const MONO = "Consolas";

const pres = new pptxgen(); pres.layout = "LAYOUT_WIDE"; pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Construction Site Safety Compliance Monitor"; pres.subject = "Deep Learning viva";
pres.defineSlideMaster({ title: "DARK", background: { color: K.dk2 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Arial", valign: "bottom" }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 1.45, y: 0.32, w: 11.3, h: 0.75, fontSize: 26, bold: true, color: INK, fontFace: "Arial", valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Construction Site Safety Monitor · CSAI3027P PBL Project 09", options: { x: 0.6, y: 7.08, w: 7, h: 0.3, fontSize: 10, color: MUTE } } }],
  slideNumber: { x: 12.2, y: 7.08, w: 0.6, h: 0.3, fontSize: 10, color: MUTE, align: "right" } });

const W = 13.333;
function content(section, badge, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: 0.37, w: 0.66, h: 0.66, fill: { color: ORANGE }, line: { color: ORANGE }, objectName: "badge" });
  s.addText(String(badge), { x: 0.6, y: 0.37, w: 0.66, h: 0.66, fontSize: badge.length > 2 ? 12 : 18, bold: true, color: INK, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "badge text" });
  s.addText(title, { placeholder: "title" });
  return s;
}
function code(s, refs) {
  s.addText([{ text: "Code  ", options: { bold: true, color: ORANGE, fontFace: "Arial" } }, { text: refs.join("   ·   "), options: { color: MUTE, fontFace: MONO } }],
    { x: 0.6, y: 6.62, w: 12.1, h: 0.36, fontSize: 11, margin: 0, valign: "middle", isTextBox: true, objectName: "code refs" });
}
function card(s, x, y, w, h, head, items, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || CARD }, line: { color: o.fill || CARD }, objectName: `card ${head}` });
  const runs = [{ text: head, options: { bold: true, fontSize: o.headSize || 15, color: o.headColor || INK, breakLine: true, paraSpaceAfter: 4 } }];
  items.forEach((t, i) => runs.push({ text: t, options: { bullet: o.bullets === false ? false : { indent: 14 }, fontSize: o.size || 14, color: o.color || INK, breakLine: i < items.length - 1, paraSpaceAfter: 3 } }));
  s.addText(runs, { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16, valign: "top", margin: 4, isTextBox: true, fit: "none" });
}
function stat(s, x, y, w, value, label, color = INK) {
  s.addText([{ text: value, options: { fontSize: 34, bold: true, color, fontFace: "Arial", breakLine: true } }, { text: label, options: { fontSize: 12, color: MUTE } }],
    { x, y, w, h: 1.15, margin: 0, valign: "top", isTextBox: true, objectName: `stat ${label}` });
}
const hdr = (cells, fill = K.dk2) => cells.map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: fill } } }));
const tbl = (s, rows, o) => s.addTable(rows, { fontSize: 12, color: INK, border: { type: "solid", pt: 0.5, color: "D9DCE1" }, margin: 0.05, valign: "middle", fontFace: "Calibri", ...o });
const chartBase = { catAxisLabelColor: MUTE, valAxisLabelColor: MUTE, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, titleFontSize: 12, titleColor: INK };
const mix = (hex, a) => { const c = [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)); return c.map((v) => Math.round(255 + (v - 255) * a).toString(16).padStart(2, "0")).join("").toUpperCase(); };

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: 1.0, w: 0.9, h: 0.9, fill: { color: ORANGE }, line: { color: ORANGE } });
  s.addText("Construction Site Safety Compliance Monitor", { placeholder: "title" });
  s.addText("Detecting helmets, vests and restricted-zone entry from CCTV with deep learning — YOLO11s, a ResNet-style CNN, U-Net and an LSTM",
    { x: 0.8, y: 3.9, w: 11.2, h: 0.9, fontSize: 18, color: "D7DBE0", isTextBox: true, valign: "top" });
  s.addText([{ text: "CSAI3027P Deep Learning · PBL Project 09", options: { breakLine: true } }, { text: "[YOUR NAME · ROLL NUMBER · GUIDE]   ·   Viva presentation", options: { color: ORANGE } }],
    { x: 0.8, y: 5.4, w: 11.5, h: 0.9, fontSize: 15, color: "FFFFFF", isTextBox: true });
  s.addNotes(`WHAT TO SAY
Good morning. My project is a Construction Site Safety Compliance Monitor. A camera watches a construction site. The system finds every worker, checks whether they wear a helmet and a safety vest, watches restricted zones that an operator draws, and turns all of this into alerts that a safety officer reviews on a dashboard.

The deep-learning parts are: a YOLO11s object detector (the main model), a small ResNet-style CNN that gives a second opinion on helmet and vest crops, a U-Net for segmentation, and a 2-layer LSTM that forecasts zone entry. I also compared YOLO11s with a second detector, RetinaNet.

Fill in your name, roll number and guide on this slide before presenting.

HOW THE TALK IS ORGANISED
I follow the 11 rubric points in order: problem, data, architecture, learning, pipeline, metrics, reproducibility, architecture type, the whole story, baselines and task-appropriate metrics. Every slide shows the real file and line where that part is implemented, and every number comes from the stored results in the reports folder.

IMPORTANT HONESTY POINT
The PBL brief asks for C, C++ or Java. The whole project is in Python (PyTorch). This is recorded as a deviation in REQUIREMENTS_TRACEABILITY.md. If the examiner asks, say it was a decision taken with the project owner and that it should be confirmed with the instructor.`);
}

// ---------------------------------------------------------------- 2 problem (point 1)
pres.addSection({ title: "1 Problem" });
{
  const s = content("1 Problem", "1", "Problem: are workers wearing PPE and out of danger zones?");
  card(s, 0.6, 1.3, 4.0, 2.55, "Problem and use case", ["Site CCTV must be watched for missing helmets / vests and zone entry; people cannot watch every camera", "Output goes to a safety officer as a potential observation to review, never a disciplinary decision"]);
  card(s, 0.6, 3.98, 4.0, 2.5, "Input → output", ["Input: a webcam, CCTV video or image frame", "Output: boxes for 12 classes, worker IDs, helmet / vest status (compliant · violation · uncertain), zone alerts with screenshots, LSTM risk score"]);
  card(s, 4.8, 1.3, 3.7, 2.55, "Dataset", [`Construction-PPE (Ultralytics, ${DS.license})`, `${n0(DS.images.train + DS.images.val + DS.images.test)} images, ${DS.classes.length} classes`, `Split ${DS.images.train} / ${DS.images.val} / ${DS.images.test} (seed ${DS.seed})`]);
  card(s, 4.8, 3.98, 3.7, 2.5, "Why deep learning", ["PPE looks different with colour, angle, distance, light and occlusion — hand-made pixel rules fail", `Transfer learning works with few images: YOLO11s val mAP@0.5 went ${pct(ep1)} (epoch 1) → ${pct(epN)} (epoch 60)`]);
  s.addText("Measurable objective → test result", { x: 8.75, y: 1.3, w: 4.0, h: 0.35, fontSize: 15, bold: true, color: INK, margin: 0, isTextBox: true });
  stat(s, 8.75, 1.75, 2.0, pct(Y.mAP50), "PPE detection mAP@0.5\n(YOLO11s, test)", ORANGE);
  stat(s, 10.8, 1.75, 2.0, pct(C4.macro.f1), "helmet/vest crop macro-F1\n(test)", BLUE);
  stat(s, 8.75, 3.15, 2.0, `${f(Y.fps, 0)} FPS`, `detector speed\n(${f(Y.latency_ms_mean, 1)} ms, RTX 3050)`, GREEN);
  stat(s, 10.8, 3.15, 2.0, pct(THR.recall), "zone-entry event recall\n(rule, SIMULATED data)", INK);
  card(s, 8.75, 4.6, 4.0, 1.88, "Targets", ["No numeric target is written in the project records", "[PLACEHOLDER: add the targets your brief set, e.g. mAP@0.5 ≥ …, real-time ≥ … FPS]"], { size: 12, fill: "FFF4DD" });
  code(s, [ref("problem", 0), ref("problem", 2), ref("problem", 1)]);
  s.addNotes(`WHAT TO SAY (plain language)
The problem: on a construction site, safety officers need to know if workers wear helmets and high-visibility vests, and if anyone walks into a restricted (dangerous) zone. Nobody can watch every camera all day, so I built a system that watches the video and raises alerts.

Input and output: the input is a video frame — from a webcam, a CCTV video file, or a single image. The output is: boxes around 12 kinds of objects (helmet, vest, gloves, boots, goggles, person, forklift and the "no_..." violation classes), an ID for every worker that stays the same across frames, a status for each worker (compliant, violation, or uncertain if the head or body is not visible), zone-entry alerts with a screenshot, and an experimental LSTM risk score.

Intended use: a safety officer looks at the alerts on the dashboard and confirms or rejects them. The alerts are "potential compliance observations" — never used for discipline. This is written in README.md.

Dataset: Construction-PPE from Ultralytics, licence CC BY 4.0, 1,000 images, 12 classes. I split it into 720 train, 200 validation and 80 test images with seed 42.

Measurable objective and results (all from reports/detection.json, reports/metrics.json and reports/lstm.json, test split):
- Detection mAP@0.5 = ${pct(Y.mAP50)}, mAP@0.5:0.95 = ${pct(Y.mAP50_95)}.
- Crop classifier macro-F1 = ${pct(C4.macro.f1)}, accuracy ${pct(C4.accuracy)}.
- Speed: ${f(Y.fps, 1)} frames per second, mean latency ${f(Y.latency_ms_mean, 1)} ms on the RTX 3050 laptop GPU, so it runs in real time.
- Zone-entry alerts: the threshold rule finds ${pct(THR.recall)} of entry events with zero false alerts; the LSTM finds ${pct(LSTM.recall)} but gives ${f(LSTM.false_alerts_per_hour, 1)} false alerts per hour. These are on SIMULATED trajectories only.

Targets: the project records do not contain a numeric target (for example "mAP must be at least 0.75"). I must not invent one. If your brief gave targets, write them in the placeholder box and compare. The measurable alert rules (15-frame window, 60% violation fraction, minimum confidence 0.35, 5-frame zone persistence, 30 s cooldown) are in csm/safety.py DEFAULT_POLICY.

Why deep learning: a helmet can be white, yellow or orange, seen from the front or back, small or big, in shadow or half hidden. Writing rules by hand for pixels does not work. A convolutional network learns these visual patterns from labelled examples. Transfer learning — starting from weights trained on the COCO dataset — lets a small dataset of 720 images work: in experiments/yolo/ppe_yolo11s/results.csv the validation mAP@0.5 rose from ${pct(ep1)} after epoch 1 to ${pct(epN)} at epoch 60.

POSSIBLE VIVA QUESTION: "Why not just classify the whole image?" — Because one image has many workers; we need to know WHO is missing PPE and WHERE, so we need detection (boxes) and tracking.`);
}

// ---------------------------------------------------------------- 3 data (point 2a)
pres.addSection({ title: "2 Data" });
{
  const s = content("2 Data", "2", "Data: 1,000 labelled images, split so the test stays unseen");
  const names = DS.classes;
  s.addChart(pres.charts.BAR, ["train", "val", "test"].map((k) => ({ name: k, labels: names, values: names.map((n) => DS.boxes_per_class[k][n]) })),
    { x: 0.6, y: 1.25, w: 7.4, h: 4.1, barDir: "col", barGrouping: "clustered", chartColors: [ORANGE, BLUE, MUTE], showLegend: true, legendPos: "t", legendFontSize: 10,
      title: "Labelled boxes per class (reports/dataset_stats.json)", catAxisLabelRotate: -40, ...chartBase });
  s.addText("Rare classes: the no_* violation classes and forklift have 3–7× fewer boxes than their positive classes — exactly the classes that matter for alerts.",
    { x: 0.6, y: 5.45, w: 7.4, h: 0.9, fontSize: 13, color: INK, isTextBox: true, valign: "top", margin: 2 });
  tbl(s, [hdr(["Split", "Images", "Boxes", "Used for"]),
    ["train", DS.images.train, n0(TOT("train")), "learning the weights"], ["val", DS.images.val, n0(TOT("val")), "choosing epoch / model"],
    ["test", DS.images.test, n0(TOT("test")), "final numbers only"]], { x: 8.25, y: 1.3, w: 4.5, colW: [0.8, 0.85, 0.85, 2.0] });
  card(s, 8.25, 3.0, 4.5, 3.4, "Origin, labels, quality", [`Ultralytics Construction-PPE, ${DS.license}, YOLO-format boxes`,
    `${Object.keys(DS.excluded_bad).length} corrupt and ${DS.excluded_duplicates.length} exact-duplicate images (MD5 check)`,
    "Mix of human-collected and AI-generated images, labelled by experts + AI auto-annotation (manifest)",
    "Test = fixed 10% of official train, seed 42"]);
  code(s, [ref("dataset_audit", 1), ref("dataset_audit", 2), ref("split_leakage", 0)]);
  s.addNotes(`WHAT TO SAY
Origin: the Construction-PPE dataset from Ultralytics, licence CC BY 4.0, so I must credit Ultralytics (done in README and DATASET_AUDIT.md). It has 1,000 images, typically 2048×1360 pixels, with 12 classes: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift and no_vest. Labels are boxes in YOLO format (class, centre x, centre y, width, height, all normalised).

Quality checks (tools/prepare_construction_ppe.py): every image is opened and verified, so corrupt files would be excluded — there were ${Object.keys(DS.excluded_bad).length}. Every image is hashed with MD5 to find exact duplicates — there were ${DS.excluded_duplicates.length}. The manifest says the images are a mix of human-collected and generated images. Generated images can make in-domain scores look better than on real CCTV.

Size of each split (reports/dataset_stats.json): train ${DS.images.train} images / ${n0(TOT("train"))} boxes, validation ${DS.images.val} / ${n0(TOT("val"))}, test ${DS.images.test} / ${n0(TOT("test"))}.

The chart shows the class imbalance. For example in train: helmet ${DS.boxes_per_class.train.helmet} boxes but no_helmet only ${DS.boxes_per_class.train.no_helmet}; vest ${DS.boxes_per_class.train.vest} but no_vest only ${DS.boxes_per_class.train.no_vest}. The violation classes are rare, and these are exactly the ones that matter for alerts. That is why I report macro-F1 and per-class AP, not only accuracy.

How the split was made: the official validation set stays the validation set. A deterministic 10% of the official training set (random.Random(42).sample) becomes my test set. The test set is never used for training or for choosing the best epoch — it is used only once at the end.

VIVA QUESTION: "Why only 80 test images?" — To keep the official validation set intact and still have an untouched test set. The cost: rare-class numbers are noisy (forklift has only 18 test boxes, no_goggle 20). This is stated in EXPERIMENT_LOG.md "Known gaps".`);
}

// ---------------------------------------------------------------- 4 preprocessing (point 2b)
{
  const s = content("2 Data", "2", "Preprocessing, augmentation, leakage and synthetic data");
  card(s, 0.6, 1.3, 3.95, 2.55, "Preprocessing", ["Crops: helmet/vest boxes +15% padding, letterboxed to 64×64 (shape kept, grey pad), boxes < 8 px dropped", "Pixels scaled to [−1, 1]", "Detector: 832 px letterbox · U-Net: 384×256"]);
  card(s, 4.69, 1.3, 3.95, 2.55, "Augmentation", ["Classifier: random horizontal flip + brightness ×0.75–1.25", "YOLO (args.yaml): mosaic 1.0, flip 0.5, HSV, scale 0.5, translate 0.1", "U-Net / RetinaNet: flip image and labels together"]);
  card(s, 8.78, 1.3, 3.95, 2.55, "Leakage prevention", ["Each image is in exactly one split", "Crops inherit their image's split", "Best epoch chosen on validation only; test touched once", "Caveat: no scene grouping → near-duplicate scenes possible"]);
  card(s, 0.6, 3.98, 5.9, 2.5, "Synthetic data (both labelled clearly)", [`CVAE crops: ${V.synthetic_added.no_helmet} no_helmet + ${V.synthetic_added.no_vest} no_vest added → no_vest recall fell ${pct(V.augmentation_experiment["class-balanced"].test_recall.no_vest)} → ${pct(V.augmentation_experiment["class-balanced + CVAE synthetic"].test_recall.no_vest)} (negative result)`,
    `LSTM trained on SIMULATED worker paths (${L.splits.train}/${L.splits.val}/${L.splits.test} sequences) — no real CCTV exists`]);
  card(s, 6.64, 3.98, 6.09, 2.5, "Limitations", ["Some images are AI-generated → expect lower accuracy on real CCTV", "Segmentation masks are rectangles painted from boxes (weak labels)", "SHWD and CIS datasets audited but not downloaded", "No consented site video → no real event or tracking metrics"], { fill: "FDECEC" });
  code(s, [ref("preprocessing", 0), ref("preprocessing", 1), ref("augmentation", 0), ref("split_leakage", 2), ref("synthetic", 1)]);
  s.addNotes(`WHAT TO SAY
Preprocessing (what happens before the network sees the data):
- For the crop classifier, tools/export_crops.py cuts out every helmet, no_helmet, vest and no_vest box, adds 15% padding, and "letterboxes" it to 64×64: it shrinks the crop keeping its shape and fills the rest with grey (value 114). Boxes smaller than 8 pixels are dropped because they carry no information. Then csm/models.py preprocess() turns pixel values 0–255 into −1…+1, which keeps the numbers centred around zero and makes training more stable.
- For the detector, Ultralytics letterboxes the whole image to 832 pixels.
- For the U-Net, images are resized to 384×256.

Augmentation (making the training set look bigger by changing images randomly):
- Classifier: half the images are flipped left-right and brightness is multiplied by a random factor 0.75–1.25 (tools/train_classifier.py augment()).
- YOLO uses its built-in augmentation; experiments/yolo/ppe_yolo11s/args.yaml records mosaic 1.0, horizontal flip 0.5, HSV colour jitter, scale 0.5, translate 0.1.
- U-Net and RetinaNet: random flips, and the mask / boxes are flipped too so labels stay correct.

Leakage prevention (making sure the test score is honest): each image is put into exactly one split. Crops are taken from the split of their source image, so a crop of a test image never appears in training. The best epoch is chosen using validation macro-F1 only. One honest caveat: images are not grouped by site or scene in the manifest, so two very similar photos of the same scene could be in different splits — only exact duplicates were checked.

Synthetic data: (1) A conditional VAE generated extra no_helmet and no_vest crops. This made things worse — no_vest recall dropped from ${pct(V.augmentation_experiment["class-balanced"].test_recall.no_vest)} (class-balanced sampling only) to ${pct(V.augmentation_experiment["class-balanced + CVAE synthetic"].test_recall.no_vest)}, because 64×64 VAE images are blurry and lose the fine details that separate vest from no_vest. I kept this negative result. (2) The LSTM is trained on simulated worker trajectories (csm/events.py simulate()) because there is no consented real site video.

Limitations: generated images in the dataset, box-derived segmentation masks, only one dataset, no real video.`);
}

// ---------------------------------------------------------------- 5 architecture (point 3)
pres.addSection({ title: "3 Architecture" });
{
  const s = content("3 Architecture", "3", "Model architecture and hyperparameters, each with a reason");
  const r = (cells) => cells.map((t, i) => ({ text: String(t), options: i === 0 ? { bold: true } : {} }));
  tbl(s, [hdr(["Model", "Layers", "Activation · output", "Loss", "Optimizer · LR", "Batch · epochs", "Why this choice"]),
    r(["YOLO11s (main detector)", `CNN backbone + neck + 3-scale head, ${f(Y.params_M, 1)} M params`, "library default · boxes + 12 class scores", "box + class + DFL (results.csv)", "AdamW, lr0 0.000625, cosine (args.yaml)", "8 · 60, 832 px", `real time: ${f(Y.fps, 0)} FPS, ${f(Y.model_size_mb, 1)} MB; COCO start`]),
    r(["PPE crop CNN (ResNet-style)", "conv stem + 4 residual blocks (32-64-128-128), global avg pool, dropout 0.3, linear", "ReLU · softmax over 4", "cross-entropy", "AdamW 2e-3, OneCycle, wd 1e-4", "64 · 15", `cheap second opinion: ${f(CL.latency_ms_per_crop, 2)} ms/crop, ${n0(CL.n_params)} params`]),
    r(["U-Net", "4-level encoder–decoder with skip connections (32→256)", "BN + ReLU · softmax per pixel (4)", "class-weighted cross-entropy", "AdamW 2e-3, OneCycle", "8 · 25", "skips keep fine detail for pixel labels"]),
    r(["Event LSTM", "2 LSTM layers, hidden 64, 10 inputs/frame, linear", "gates σ/tanh · sigmoid", "binary cross-entropy", "Adam 3e-3", "32 · 40 (best val kept)", "remembers motion history to forecast 1 s ahead"]),
    r(["RetinaNet-R50-FPN (comparison)", "ResNet-50 + FPN, new 12-class head", "library default", "focal + box loss (torchvision)", "SGD 0.005, mom. 0.9, cosine", "2 · 6", "second architecture for the benchmark"])],
    { x: 0.6, y: 1.3, w: 12.13, colW: [1.75, 2.55, 1.55, 1.45, 1.75, 1.18, 1.9], fontSize: 12.5 });
  s.addText("Learned parameters vs hyperparameters: weights and biases are learned by gradient descent; layer sizes, learning rate, batch size, epochs, dropout and weight decay are chosen by me and checked on the validation set.",
    { x: 0.6, y: 5.55, w: 12.1, h: 0.8, fontSize: 14, color: INK, isTextBox: true, margin: 2 });
  code(s, [ref("arch_classifier", 0), ref("hyperparameters", 0), ref("arch_detector", 0), ref("arch_lstm", 0)]);
  s.addNotes(`WHAT TO SAY — go row by row.

1) YOLO11s — the main detector. A convolutional network with a backbone (extracts features), a neck (mixes features from different scales) and a detection head at 3 scales (so it can find small and large objects). ${f(Y.params_M, 1)} million parameters, ${f(Y.model_size_mb, 1)} MB. I did not change the library's internal activations or loss. results.csv shows its three loss parts: box loss (how well boxes fit), class loss, and DFL (distribution focal loss for box edges). Settings from tools/train_yolo.py and experiments/yolo/ppe_yolo11s/args.yaml: 60 epochs, image size 832, batch 8, seed 42, cosine learning-rate schedule, AdamW with lr0 0.000625, weight decay 0.0005. Why: it is fast enough for real-time video (${f(Y.fps, 1)} FPS), small enough for a 4 GB laptop GPU, and starts from COCO weights so 720 images are enough. Batch 8 because a bigger batch at 832 px does not fit in 4 GB.

2) PPE crop classifier (csm/models.py PPENet) — a small ResNet. Stem: 3×3 convolution with 32 filters + BatchNorm + ReLU. Then 4 residual blocks with 32, 64, 128, 128 channels (three of them halve the image size with stride 2). Then global average pooling, dropout 0.3, and a linear layer to 4 classes. ReLU activations; softmax at the output. Loss: cross-entropy. Optimizer AdamW, max learning rate 2e-3 with OneCycle schedule, weight decay 1e-4, batch 64, 15 epochs. ${n0(CL.n_params)} parameters, ${f(CL.latency_ms_per_crop, 2)} ms per crop on GPU. Why: it checks the detector's helmet/vest decision on a close-up crop; if they disagree the worker is marked uncertain instead of raising a false alert.

3) U-Net (tools/train_segmentation.py): encoder goes down 4 levels (32→256 channels), decoder goes back up with transposed convolutions, and skip connections copy encoder features to the decoder so fine detail is kept. Loss: cross-entropy with class weights (rare classes count more). AdamW 2e-3, OneCycle, batch 8, 25 epochs.

4) LSTM (csm/models.py EventLSTM): 2 layers, 64 hidden units, input = 10 numbers per frame (position, velocity, distance to zone, inside flag, helmet/vest missing, detector confidence, number of workers). Output = probability of entering a zone within the next 1 second. Loss: binary cross-entropy. Adam, learning rate 3e-3, batch 32, 40 epochs, best validation loss kept.

5) RetinaNet-R50-FPN — only as a comparison. SGD lr 0.005, momentum 0.9, batch 2, only 6 epochs (the 4 GB GPU became too slow at 15 epochs), so the comparison is not equal-budget.

VIVA QUESTION: "Difference between a parameter and a hyperparameter?" — Parameters (weights, biases) are learned from data by gradient descent. Hyperparameters (learning rate, batch size, number of layers, dropout, epochs) are chosen by me before training and tuned on validation data. reports/unit1.json lists both: e.g. the MLP [256, 64, 4] has ${n0(U1.parameters_vs_hyperparameters["parameters (learned)"]["MLP [256, 64, 4]"])} learned parameters.`);
}

// ---------------------------------------------------------------- 6 learning (point 4)
pres.addSection({ title: "4 Learning" });
{
  const s = content("4 Learning", "4", "Learning: forward pass, loss, backpropagation, update");
  const box = (x, w, head, lines, color) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.3, w, h: 3.05, rectRadius: 0.08, fill: { color: CARD }, line: { color: CARD } });
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 1.42, w: 0.42, h: 0.42, fill: { color }, line: { color } });
    s.addText(head, { x: x + 0.65, y: 1.4, w: w - 0.8, h: 0.45, fontSize: 15, bold: true, color: INK, margin: 0, isTextBox: true, valign: "middle" });
    s.addText(lines.map((t, i) => ({ text: t[0], options: { fontFace: t[1] ? MONO : "Calibri", fontSize: t[1] ? 13 : 12.5, color: t[1] ? INK : MUTE, breakLine: i < lines.length - 1, paraSpaceAfter: 5 } })),
      { x: x + 0.15, y: 1.95, w: w - 0.3, h: 2.35, margin: 0, valign: "top", isTextBox: true });
  };
  box(0.6, 2.9, "1 Forward", [["z = a·W + b", 1], ["a = f(z)   f = ReLU, tanh, σ", 1], ["p = softmax(z_out)", 1], ["each layer: weighted sum, then a non-linearity", 0]], ORANGE);
  box(3.65, 2.9, "2 Loss", [["L = −log p_true", 1], ["(cross-entropy)", 0], ["BCE = −[y log p + (1−y) log(1−p)]", 1], ["low loss = confident and correct", 0]], BLUE);
  box(6.7, 3.0, "3 Backpropagation", [["δ_out = (p − y) / n", 1], ["∂L/∂W = aᵀ·δ", 1], ["δ_prev = (δ·Wᵀ) ⊙ f′(z)", 1], ["chain rule, last layer → first", 0]], GREEN);
  box(9.85, 2.88, "4 Update", [["W ← W − η·∂L/∂W", 1], ["v ← μv − η·g ;  W ← W + v", 1], ["(momentum; Adam adapts η per weight)", 0], ["repeat for every mini-batch", 0]], RED);
  card(s, 0.6, 4.5, 6.0, 1.95, "Evidence it is correct (stored results)", [`Backprop vs numerical gradient: max relative error ${U1.gradient_check_max_rel_error.toExponential(1)}`,
    `Unit II: analytical vs autograd error ${U2.gradient_check.analytical_vs_autograd_rel_err.toExponential(1)}`,
    `Too-high learning rate 0.5 → val acc ${pct(U1.experiments.learning_rate["lr=0.5"].final_val_acc)}; zero init → ${pct(U1.experiments.initialization.zero.final_val_acc)} (symmetry never breaks)`]);
  card(s, 6.75, 4.5, 5.98, 1.95, "Intuition for the chosen models", ["Convolution: one small filter slides over the image → same weights find a helmet anywhere", "Residual block: y = F(x) + x → gradient has a short path back, deep nets train", "LSTM: cₜ = fₜ⊙cₜ₋₁ + iₜ⊙gₜ → gates decide what to remember"]);
  code(s, [ref("forward", 0), ref("loss", 0), ref("backprop", 0), ref("optimizers", 0), ref("backprop", 2)]);
  s.addNotes(`WHAT TO SAY (simple words, then the maths)
Learning = changing the weights so the loss (the error) gets smaller. Four steps repeat for every mini-batch:

1. Forward propagation (csm/nn_numpy.py forward): each layer multiplies its input by a weight matrix W, adds a bias b — z = a·W + b — and passes the result through a non-linear activation f (ReLU, tanh or sigmoid). Without the non-linearity, many layers would collapse into one linear layer. The last layer uses softmax, which turns scores into probabilities that add up to 1.

2. Loss (csm/nn_numpy.py loss): cross-entropy L = −log(probability of the correct class). If the model gives the right class probability 0.9, the loss is small (0.105); if it gives 0.1, the loss is large (2.3). The LSTM uses binary cross-entropy because its answer is yes/no.

3. Backpropagation (csm/nn_numpy.py backward): the chain rule from calculus, applied from the last layer back to the first. For softmax + cross-entropy the output error is simply (p − y)/n. The gradient for a weight matrix is (input activations)ᵀ × (error). The error is passed backwards by multiplying with Wᵀ and the derivative of the activation f′(z). In PyTorch the same thing happens automatically with loss.backward() (tools/train_classifier.py).

4. Update — gradient descent (csm/nn_numpy.py Optimizer): move every weight a small step against its gradient: W ← W − η·gradient, where η is the learning rate. Momentum keeps a running velocity v so steps keep going in a consistent direction and wobble less. Nesterov looks ahead before computing the gradient. Adam/AdamW (used for the real models) adapt the step size for every weight separately; AdamW also shrinks weights slightly (weight decay) to reduce overfitting.

Proof it works (stored numbers):
- My hand-written backprop matches a numerical (finite-difference) gradient with max relative error ${U1.gradient_check_max_rel_error.toExponential(2)} (reports/unit1.json). Unit II: analytical vs numerical ${U2.gradient_check.analytical_vs_numerical_rel_err.toExponential(2)}, analytical vs PyTorch autograd ${U2.gradient_check.analytical_vs_autograd_rel_err.toExponential(2)}.
- Learning rate 0.5 diverged (val accuracy ${pct(U1.experiments.learning_rate["lr=0.5"].final_val_acc)}), and zero initialisation reached only ${pct(U1.experiments.initialization.zero.final_val_acc)} because all neurons stay identical (symmetry never breaks).

Mathematical intuition of the chosen models:
- CNN: a 3×3 filter is slid over the whole image (convolution). The same 9 weights are reused everywhere, so a helmet is recognised wherever it appears and there are far fewer weights than a fully connected layer.
- ResNet block: output = F(x) + x. The "+ x" skip connection gives gradients a direct path backwards, so deeper networks still train.
- LSTM: a cell state c carries memory. The forget gate f decides what to forget, the input gate i what to add: c_t = f_t ⊙ c_(t−1) + i_t ⊙ g_t. This lets it remember a worker's recent movement.`);
}

// ---------------------------------------------------------------- 7 pipeline (point 5)
pres.addSection({ title: "5 Pipeline" });
{
  const s = content("5 Pipeline", "5", "Training and inference pipeline");
  const flow = (y, label, steps, color) => {
    s.addText(label, { x: 0.6, y, w: 1.5, h: 0.75, fontSize: 13, bold: true, color: INK, margin: 0, valign: "middle", isTextBox: true });
    const w = (12.73 - 2.2) / steps.length;
    steps.forEach((t, i) => {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 2.2 + i * w, y, w: w - 0.14, h: 0.75, rectRadius: 0.06, fill: { color: i % 2 ? mix(color, 0.18) : mix(color, 0.32) }, line: { color: mix(color, 0.5) } });
      s.addText(t, { x: 2.2 + i * w, y, w: w - 0.14, h: 0.75, fontSize: 11, color: INK, align: "center", valign: "middle", margin: 2, isTextBox: true });
    });
  };
  flow(1.3, "Training\ntrain_all.bat", ["prepare data + split", "export crops", "labs Units I–III", "YOLO11s 60 ep", "crop CNN + ablations", "CVAE · U-Net · LSTM", "RetinaNet", "evaluate on test", "export predictions → metrics", "pytest"], ORANGE);
  flow(2.25, "Inference\nper frame", ["camera health", "YOLO11s + ByteTrack IDs", "crop CNN 2nd opinion", "link PPE to worker", "rules A–E (window, zone)", "LSTM risk", "SQLite + review queue", "FastAPI dashboard"], BLUE);
  card(s, 0.6, 3.25, 4.0, 3.2, "Libraries (requirements.txt)", ["Python 3.11, PyTorch 2.11 + torchvision 0.26", "Ultralytics 8.4.215 (YOLO11, ByteTrack)", "OpenCV, NumPy, Matplotlib", "FastAPI + Uvicorn (dashboard), ReportLab (PDF)", "pytest + httpx (tests)"]);
  card(s, 4.74, 3.25, 4.0, 3.2, "Pretrained parts vs trained by me", ["COCO-pretrained → fine-tuned: YOLO11s, RetinaNet", "COCO-pretrained, not fine-tuned: YOLO11n-seg", "Trained from scratch: crop CNN, U-Net, CVAE, LSTM, NumPy MLP"]);
  card(s, 8.88, 3.25, 3.85, 3.2, "Checkpoints (models/)", [`ppe_yolo11s.pt ${f(19186266 / 2 ** 20, 1)} MB = best.pt of the run`, "ppe_classifier / ppe_unet / event_lstm.pt: best validation epoch", "YOLO last.pt let the run resume after the OS stopped it at epoch 30"]);
  code(s, [ref("train_pipeline", 0), ref("inference_pipeline", 0), ref("pretrained", 1), ref("checkpoints", 2)]);
  s.addNotes(`WHAT TO SAY
Training pipeline: one command, train_all.bat, runs every step in order and writes a log for each in experiments/logs. Steps: prepare the dataset and splits → export PPE crops → the three unit labs → train YOLO11s (60 epochs) → train the crop classifier and its ablations → CVAE, U-Net, LSTM → RetinaNet → evaluate both detectors on the test split → export the raw test predictions → recalculate all metrics (reports/metrics.json) → run the unit tests. Steps run one after another so only one job uses the 4 GB GPU at a time.

Inference pipeline (csm/engine.py process, one frame at a time):
1. Camera health — blur, low light, frozen frame, scene change, disconnect.
2. YOLO11s finds all 12 classes; ByteTrack gives each worker a stable ID across frames.
3. The crop CNN re-checks every helmet / vest box; if it disagrees with YOLO the evidence becomes "uncertain".
4. Association (csm/safety.py associate): a helmet belongs to a worker if it is in the head band (top 0–35% of the person box), a vest if it is in the torso band (15–70%).
5. Rule engine A–E (csm/safety.py RuleEngine): evidence is collected over a 15-frame window; a violation needs 60% of the window; low-confidence evidence is "uncertain"; zone entry uses the feet (ground point) + tolerance + 5-frame persistence; cooldown 30 s.
6. LSTM risk score (experimental).
7. Alerts are stored in SQLite with a screenshot; uncertain cases go to the review queue; the FastAPI dashboard shows everything.

Important code blocks to point at: csm/engine.py process (the whole inference), csm/safety.py RuleEngine.update, tools/train_classifier.py fit (training loop), csm/detect_eval.py evaluate (shared evaluator).

Libraries and versions are pinned in requirements.txt (GPU) and requirements-cpu.txt (CPU-only PCs).

Pretrained components: YOLO11s and RetinaNet start from COCO weights and are fine-tuned on Construction-PPE (transfer learning). YOLO11n-seg is used as COCO-pretrained only. The crop CNN, U-Net, CVAE, LSTM and the NumPy MLP are trained from scratch.

Checkpoints: the best model is chosen on validation and saved in models/. The YOLO run was stopped by the operating system at epoch 30 because RAM ran out (cache="ram"); it resumed from last.pt with cache=False, so epoch 30 appears twice in results.csv. This is recorded in EXPERIMENT_LOG.md.`);
}

// ---------------------------------------------------------------- 8 contributions (point 5 continued)
{
  const s = content("5 Pipeline", "5", "Contributions and AI-assistance declaration");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.3, w: 6.0, h: 5.15, rectRadius: 0.08, fill: { color: "FFF4DD" }, line: { color: ORANGE, dashType: "dash", width: 1.5 } });
  s.addText([{ text: "My contribution — PLACEHOLDER", options: { bold: true, fontSize: 16, color: INK, breakLine: true, paraSpaceAfter: 8 } },
    { text: "[Write in your own words what YOU did: which parts you designed, coded, trained, debugged and evaluated, and what you learned.]", options: { fontSize: 14, color: INK, italic: true, breakLine: true, paraSpaceAfter: 10 } },
    { text: "The project records do not contain a contribution record — REQUIREMENTS_TRACEABILITY.md lists it as Pending. Nothing here is filled in on your behalf.", options: { fontSize: 13, color: MUTE } }],
    { x: 0.8, y: 1.45, w: 5.6, h: 4.85, valign: "top", margin: 4, isTextBox: true });
  card(s, 6.75, 1.3, 5.98, 2.65, "What the project records show was built", ["Data preparation, crop export, 3 unit labs", "6 trained models + benchmark + robustness tests", "Live engine, rule engine, dashboard, PDF/CSV reports", "29 unit tests at hand-in (PROJECT_PROGRESS.md)"]);
  card(s, 6.75, 4.08, 5.98, 2.37, "AI assistance (declared honestly)", ["Before this deck: the project files contain no AI-assistance declaration", "The 'Model metrics' section, the 'Code Map' page, their tests and this presentation were produced with an AI coding assistant (Claude Code) on 22 Nov 2026", "[Add your own declaration for the rest of the project]"], { fill: "E8F2F7" });
  code(s, ["REQUIREMENTS_TRACEABILITY.md:28", "PROJECT_PROGRESS.md:33", ref("metrics_all", 1)]);
  s.addNotes(`WHAT TO SAY
This slide is deliberately left for you to complete. The rubric asks for the student's contribution, and I must not invent one.

What the records say: REQUIREMENTS_TRACEABILITY.md (last row) and PROJECT_PROGRESS.md ("Not done" item 4) list the contribution record as Pending. So there is no written record of who did what.

Fill the orange box with your own honest account, for example: which models you trained yourself, which bugs you fixed (the YOLO RAM crash and resume, the apostrophe in the folder name breaking Ultralytics paths — see csm/data.py ypath), which experiments you designed, and what you would do differently.

AI assistance: the project files did not declare AI assistance before. The new "Model metrics" dashboard section (tools/export_predictions.py, tools/build_metrics.py), the "Code Map" page (app/codemap.py, configs/code_map.yaml), their tests (tests/test_metrics.py, tests/test_codemap.py) and this presentation were produced with an AI coding assistant (Claude Code) on 22 November 2026. Say this openly if asked. If other parts of the project were AI-assisted, add that too — examiners value honesty here.`);
}

// ---------------------------------------------------------------- 9 metrics & evidence (point 6)
pres.addSection({ title: "6 Metrics" });
{
  const s = content("6 Metrics", "6", "Metrics and evidence: reading the numbers and the errors");
  const cm = C4.confusion_matrix, mx = Math.max(...cm.flat()), names = M.crop_classes;
  s.addText("Crop classifier confusion matrix (test, rows = true, columns = predicted)", { x: 0.6, y: 1.25, w: 6.2, h: 0.35, fontSize: 13, bold: true, color: INK, margin: 0, isTextBox: true });
  tbl(s, [hdr(["true \\ pred", ...names]), ...cm.map((row, i) => [{ text: names[i], options: { bold: true } },
    ...row.map((v, j) => ({ text: String(v), options: { align: "center", bold: i === j, fill: { color: mix(i === j ? GREEN : RED, i === j ? 0.15 + 0.6 * v / mx : Math.min(0.6, 0.05 + 6 * v / mx)) } } }))])],
    { x: 0.6, y: 1.65, w: 6.2, colW: [1.4, 1.2, 1.2, 1.2, 1.2], fontSize: 13 });
  tbl(s, [hdr(["Class", "Precision", "Recall", "F1", "Support"]), ...names.map((n) => { const x = C4.per_class[n]; return [n, pct(x.precision), pct(x.recall), pct(x.f1), x.support]; }),
    [{ text: "macro avg", options: { bold: true } }, pct(C4.macro.precision), pct(C4.macro.recall), { text: pct(C4.macro.f1), options: { bold: true } }, C4.n_test]],
    { x: 0.6, y: 3.85, w: 6.2, colW: [1.4, 1.2, 1.2, 1.2, 1.2], fontSize: 12 });
  stat(s, 7.1, 1.3, 1.85, pct(Y.mAP50), "YOLO11s mAP@0.5", ORANGE);
  stat(s, 9.0, 1.3, 1.85, pct(Y.mAP50_95), "mAP@0.5:0.95", ORANGE);
  stat(s, 10.9, 1.3, 1.85, pct(MY.mean_iou_tp), "mean IoU of hits", BLUE);
  card(s, 7.1, 2.65, 5.63, 3.8, "How to read the errors", [`Crops: no_vest is weakest (F1 ${pct(C4.weakest.score)}): ${C4.weakest.missed} of ${C4.per_class.no_vest.support} missed, ${C4.weakest.confused_as_count} each as ${C4.weakest.confused_as.join(", ")}; ${C4.weakest.false_from_count} vest crops wrongly called no_vest`,
    `Detection: no_helmet is weakest (AP@0.5 ${pct(MY.weakest.score)}): ${MY.weakest.missed_entirely} of ${nhTotal} test boxes get no box at conf ≥ 0.25; only ${MY.weakest.missed} are labelled helmet → the main error is "not found", not "wrong class"`,
    `Precision ${pct(Y.precision)} / recall ${pct(Y.recall)} at conf 0.25: ${Y.false_positives} false boxes vs ${MY.fn} missed boxes`]);
  code(s, [ref("metrics_classification", 0), ref("metrics_detection", 1), ref("error_analysis", 0), "reports/metrics.json"]);
  s.addNotes(`WHAT TO SAY
All numbers here are recalculated from the stored test predictions (reports/predictions/*.npz) by tools/build_metrics.py and shown on the dashboard's Model Performance → Model metrics section. All ${M.checks.length} recalculated values equal the values the training and evaluation scripts reported (tests/test_metrics.py checks this).

Reading the confusion matrix: each ROW is the true class, each COLUMN is what the model predicted. The diagonal (green) is correct. Example: of ${C4.per_class.helmet.support} true helmet crops, ${cm[0][0]} were predicted helmet, ${cm[0][1]} no_helmet, ${cm[0][3]} no_vest.

Per class: helmet F1 ${pct(C4.per_class.helmet.f1)}, no_helmet ${pct(C4.per_class.no_helmet.f1)}, vest ${pct(C4.per_class.vest.f1)}, no_vest ${pct(C4.per_class.no_vest.f1)}. Accuracy ${pct(C4.accuracy)}, macro-F1 ${pct(C4.macro.f1)}, weighted F1 ${pct(C4.weighted.f1)}.

Detection (YOLO11s on 80 test images): mAP@0.5 ${pct(Y.mAP50)}, mAP@0.5:0.95 ${pct(Y.mAP50_95)}. When a box is found, it overlaps the true box by ${pct(MY.mean_iou_tp)} on average (IoU).

How to read the errors:
- Crop classifier: no_vest is the weakest class. ${C4.weakest.missed} of its ${C4.per_class.no_vest.support} test crops were missed, and they were spread evenly — ${C4.weakest.confused_as_count} each predicted as ${C4.weakest.confused_as.join(", ")}. Going the other way, ${C4.weakest.false_from_count} true vest crops were wrongly called no_vest. no_vest is also the rarest class (${CL.train_counts[3]} training crops).
- Detector: no_helmet is the weakest class. Of ${nhTotal} test no_helmet boxes, ${MY.weakest.missed_entirely} got no matching box at all (IoU ≥ 0.5, confidence ≥ 0.25) and only ${MY.weakest.missed} were confused with helmet. So the problem is mostly NOT FINDING bare heads, not mixing them up. A "no_helmet" is harder: the model must notice the absence of something.
- At confidence 0.25 YOLO produced ${Y.false_positives} false boxes and missed ${MY.fn}. For a safety system a miss is worse than a false alarm, which is why the alert rules add a time window and human review.

Why these metrics: see slide 14 — precision/recall/F1 because classes are imbalanced, IoU and mAP because detection needs correct position as well as class.`);
}

// ---------------------------------------------------------------- 10 reproducibility (point 7)
pres.addSection({ title: "7 Reproducibility" });
{
  const s = content("7 Reproducibility", "7", "Reproducibility: how to get the same numbers again");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.3, w: 6.4, h: 2.9, rectRadius: 0.08, fill: { color: K.dk2 }, line: { color: K.dk2 } });
  s.addText([["REM 1. dashboard (installs packages on first run)", 1], ["run_dashboard.bat", 0], ["REM 2. rebuild every dataset step, model and report", 1], ["train_all.bat", 0],
    ["REM 3. only the metrics (no training, ~1 min)", 1], ["python tools\\export_predictions.py", 0], ["python tools\\build_metrics.py", 0], ["REM 4. tests", 1], ["python -m pytest -q tests", 0]]
    .map(([t, c], i, a) => ({ text: t, options: { color: c ? "9CA3AF" : "FFFFFF", breakLine: i < a.length - 1 } })),
    { x: 0.8, y: 1.42, w: 6.0, h: 2.7, fontFace: MONO, fontSize: 13.5, margin: 0, valign: "top", isTextBox: true });
  card(s, 7.15, 1.3, 5.58, 2.9, "What is stored", ["Code: csm/, tools/, app/, tests/, configs/", "Weights: models/*.pt (+ pretrained COCO files)", `Data: data/processed — ${n0(DS.images.train + DS.images.val + DS.images.test)} images + labels, split list in data/splits/`, "Results: reports/*.json, figures, raw test predictions", "Config: experiments/yolo/ppe_yolo11s/args.yaml"]);
  card(s, 0.6, 4.35, 6.4, 2.1, "Seeds and settings", [`Split seed ${DS.seed}; torch / NumPy seed 42 in every trainer; YOLO seed 42, deterministic=True`, "LSTM simulator seeds 1 / 2 / 3 = train / val / test", "Pinned versions: requirements.txt; Python 3.11; RTX 3050 4 GB"]);
  card(s, 7.15, 4.35, 5.58, 2.1, "Honest limits", ["Single seed, no confidence intervals", "GPU training is not bit-exact; ~3–4 h on GPU, many hours on CPU", "RetinaNet 6 vs YOLO 60 epochs — not equal budget", "Python, not the C/C++/Java the brief asks for"], { fill: "FDECEC" });
  code(s, [ref("reproducibility", 0), ref("reproducibility", 1), ref("reproducibility", 2), ref("libraries", 0)]);
  s.addNotes(`WHAT TO SAY
Everything needed to reproduce the results is in the project folder (and in the portable zip):
- Code: csm/ (library), tools/ (training and evaluation scripts), app/ (dashboard), tests/, configs/.
- Model weights: models/ppe_yolo11s.pt, ppe_classifier.pt, ppe_unet.pt, event_lstm.pt, ppe_cvae.pt, ppe_retinanet.pt, plus the COCO pretrained files in models/pretrained/.
- Dataset and sample inputs: data/processed/construction_ppe has all 1,000 prepared images and labels; data/splits/construction_ppe_splits.json lists which image is in which split. The 80 test images double as the dashboard's Demo playlist.
- Results: reports/*.json, reports/figures, and the raw test predictions in reports/predictions/.
- Configuration and training settings: experiments/yolo/ppe_yolo11s/args.yaml holds every YOLO setting; the other trainers have their settings in the script.

Exact commands: run_dashboard.bat starts the dashboard. train_all.bat re-runs everything (about 3–4 hours on the RTX 3050; far longer on a CPU-only PC). To just recompute metrics from the saved models: python tools\\export_predictions.py then python tools\\build_metrics.py. Tests: python -m pytest -q tests (${PROJECT_TESTS} tests passed on 22 Nov 2026).

Seeds: 42 for the split, the models and the labs; YOLO uses seed=42 and deterministic=True; the LSTM simulator uses seeds 1, 2, 3 for train, validation and test.

Proof it reproduces: re-running all models on the test data gave exactly the stored numbers — ${M.checks.filter((c) => c.ok).length} of ${M.checks.length} checks equal.

Honest limits: only one seed, so no confidence intervals; GPU training is not bit-for-bit identical, so a full retrain can differ slightly; RetinaNet was trained 6 epochs versus 60 for YOLO; the test set is small (80 images); the brief asks for C/C++/Java but the project is Python.`);
}

// ---------------------------------------------------------------- 11 architecture type (point 8)
pres.addSection({ title: "8 Architecture type" });
{
  const s = content("8 Architecture type", "8", "Architecture type: CNNs for images, an LSTM for movement");
  card(s, 0.6, 1.3, 3.95, 3.05, "CNN — YOLO11s, crop ResNet, U-Net", ["Core ops: 3×3 convolution, stride / pooling to shrink, ReLU, BatchNorm, residual skip", "Fits images: local patterns, same filter everywhere, multi-scale features"]);
  card(s, 4.69, 1.3, 3.95, 3.05, "RNN — 2-layer LSTM", ["Core ops: forget / input / output gates over a cell state", "Fits tracks: a zone entry depends on the last seconds of position and speed"]);
  card(s, 8.78, 1.3, 3.95, 3.05, "Strengths / limitations", [`+ fast (${f(Y.fps, 0)} FPS), small, transfer learning works`, "+ LSTM warns early (mean −0.2 s)", "− small / distant workers, rare classes", `− LSTM: ${f(LSTM.false_alerts_per_hour, 1)} false alerts/h, simulated only`]);
  tbl(s, [hdr(["Alternative", "Tested?", "Why not chosen"]),
    ["RetinaNet-R50-FPN (CNN, one-stage)", "Yes", `mAP@0.5 ${pct(RN.mAP50)} vs ${pct(Y.mAP50)}, ${f(RN.fps, 1)} vs ${f(Y.fps, 1)} FPS, ${f(RN.model_size_mb, 0)} MB (only 6 epochs)`],
    ["Simple threshold rule for zones", "Yes", `best event F1 ${pct(THR.f1)} and 0 false alerts, but always late (+${f(THR.mean_delay_s, 2)} s) → kept for alerts`],
    ["Transformer detector / ViT", "No", "not tested; needs more data and GPU memory than 720 images and a 4 GB GPU (reasoning, not a measured result)"],
    ["GRU or Transformer for sequences", "No", "not tested; only simulated sequences exist, so a bigger model could not be validated"]],
    { x: 0.6, y: 4.5, w: 12.13, colW: [2.9, 0.9, 8.33], fontSize: 11.5 });
  code(s, [ref("convolution", 2), ref("arch_classifier", 1), ref("arch_lstm", 0), ref("baselines", 1)]);
  s.addNotes(`WHAT TO SAY
Chosen architecture types: CNNs (convolutional neural networks) for everything that looks at images — YOLO11s, the ResNet-style crop classifier and the U-Net — and an RNN, specifically an LSTM, for the time series of a worker's movement.

Core operations of a CNN: convolution (a small 3×3 filter slides over the image and computes a weighted sum at each position), stride or pooling (shrinks the image so later layers see a bigger area), ReLU (keeps positive values, sets negatives to zero), BatchNorm (normalises each channel so training is stable — removing it cost ${pct(CL.ablations["full (BN+dropout+aug)"].test_macro_f1 - CL.ablations["no BatchNorm"].test_macro_f1)} macro-F1 in my ablation), and residual skip connections.
Why it suits the data: images have local patterns (edges, the round top of a helmet, reflective stripes on a vest). The same filter is used at every position, so a helmet is found anywhere in the frame (translation equivariance), with far fewer weights than a fully connected network.

Core operations of the LSTM: at every frame it updates a cell state using gates — the forget gate decides what to drop, the input gate what to add, the output gate what to show. Why it suits: whether a worker will enter a zone depends on the recent history of position and speed, not just the current frame.

Strengths: YOLO11s runs at ${f(Y.fps, 1)} FPS, is ${f(Y.model_size_mb, 1)} MB, and transfer learning works with little data. The LSTM warns about ${f(Math.abs(LSTM.mean_delay_s), 2)} s before entry.
Limitations: small or distant workers (mAP drops to ${pct(rb.small_distant.mAP50)} when the scene is shrunk to half size), rare violation classes, and the LSTM's ${f(LSTM.false_alerts_per_hour, 1)} false alerts per hour on simulated data.

Alternatives:
- RetinaNet (tested): lower mAP (${pct(RN.mAP50)}), 5× slower (${f(RN.fps, 1)} FPS), ${f(RN.model_size_mb, 0)} MB. Be fair: it only had 6 epochs.
- Threshold rule (tested): the best event F1 and no false alerts, but it is always late, because it only fires once the worker is inside. That is why it is used for real alerts and the LSTM only as a risk score.
- Transformer detectors (DETR/RT-DETR) or a Vision Transformer, and GRU/Transformer sequence models: NOT tested in this project. My reasoning (not a measured result): they usually need more data and memory than I had; for sequences, only simulated data exist, so a larger model could not be validated.`);
}

// ---------------------------------------------------------------- 12 whole story (point 9)
pres.addSection({ title: "9 Whole story" });
{
  const s = content("9 Whole story", "9", "The whole story, and why accuracy alone misleads");
  const chips = [["Dataset", `${n0(DS.images.train + DS.images.val + DS.images.test)} images, 12 classes`], ["Split", `${DS.images.train} / ${DS.images.val} / ${DS.images.test}, seed ${DS.seed}`], ["Architecture", "YOLO11s + crop CNN + LSTM"],
    ["Training", "60 ep transfer learning, best on val"], ["Metrics", `mAP@0.5 ${pct(Y.mAP50)}, macro-F1 ${pct(C4.macro.f1)}`], ["Baseline", `RetinaNet ${pct(RN.mAP50)}; majority ${pct(M.classification.majority_baseline.macro_f1)} F1`], ["Errors", "rare no_* classes, small workers"]];
  const w = 12.13 / chips.length;
  chips.forEach(([h, t], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * w, y: 1.3, w: w - 0.12, h: 1.15, rectRadius: 0.08, fill: { color: i % 2 ? CARD : "FFF4DD" }, line: { color: i % 2 ? CARD : "FFF4DD" } });
    s.addText([{ text: `${i + 1}  ${h}`, options: { bold: true, fontSize: 13, color: INK, breakLine: true } }, { text: t, options: { fontSize: 11.5, color: INK } }],
      { x: 0.66 + i * w, y: 1.33, w: w - 0.24, h: 1.09, margin: 2, valign: "top", isTextBox: true });
  });
  const mb = M.classification.majority_baseline;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 2.65, w: 5.6, h: 3.8, rectRadius: 0.08, fill: { color: "FDECEC" }, line: { color: "FDECEC" } });
  s.addText("Accuracy alone misleads", { x: 0.8, y: 2.75, w: 5.2, h: 0.4, fontSize: 15, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addText(`A "model" that always answers "${mb.always_predict}" (the most common training class):`, { x: 0.8, y: 3.15, w: 5.2, h: 0.55, fontSize: 12.5, color: INK, margin: 0, isTextBox: true });
  stat(s, 0.8, 3.75, 2.5, pct(mb.accuracy), "accuracy — looks OK", RED);
  stat(s, 3.4, 3.75, 2.6, pct(mb.macro_f1), "macro-F1 — finds no violation", RED);
  s.addText(`Real crop CNN: accuracy ${pct(C4.accuracy)}, macro-F1 ${pct(C4.macro.f1)}. With imbalance, check per-class recall of the rare classes.`, { x: 0.8, y: 5.05, w: 5.2, h: 1.3, fontSize: 12.5, color: INK, margin: 0, isTextBox: true, valign: "top" });
  s.addChart(pres.charts.BAR, [{ name: "mAP@0.5", labels: ["clean", "low light", "blur σ=3", "occlusion", "small / distant"], values: ["clean", "low_light", "blur", "occlusion", "small_distant"].map((k) => rb[k].mAP50) }],
    { x: 6.4, y: 2.65, w: 6.33, h: 3.8, barDir: "col", chartColors: [ORANGE, BLUE, BLUE, BLUE, RED], showLegend: false, showValue: true, dataLabelFormatCode: "0.0%", dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: INK,
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", title: "Why errors happen: YOLO11s mAP@0.5 on degraded test images", ...chartBase, invertedColors: [ORANGE] });
  code(s, [ref("baselines", 2), ref("error_analysis", 2), "reports/detection.json", "reports/metrics.json"]);
  s.addNotes(`WHAT TO SAY — the whole project in one minute
1 Dataset: Construction-PPE, ${n0(DS.images.train + DS.images.val + DS.images.test)} images, 12 classes, CC BY 4.0.
2 Split: ${DS.images.train} train / ${DS.images.val} validation / ${DS.images.test} test, seed 42; test never used for training or selection.
3 Architecture: YOLO11s detector + ResNet-style crop CNN second opinion + rule engine + 2-layer LSTM risk score.
4 Training: YOLO11s fine-tuned 60 epochs from COCO weights; crop CNN 15 epochs; best epoch chosen on validation.
5 Metrics: mAP@0.5 ${pct(Y.mAP50)} on the test split; crop macro-F1 ${pct(C4.macro.f1)}.
6 Baseline: RetinaNet ${pct(RN.mAP50)} mAP@0.5; majority-class baseline macro-F1 ${pct(mb.macro_f1)}; threshold rule vs LSTM for alerts.
7 Errors: the rare violation classes (no_helmet, no_vest) and small, distant, blurred or occluded workers.

Accuracy alone misleads — computed from the real test data (tools/build_metrics.py): if a "model" always answered "${mb.always_predict}" (the most common training class), it would score ${pct(mb.accuracy)} accuracy — which sounds acceptable — but macro-F1 of only ${pct(mb.macro_f1)}, and it would never detect a single missing helmet or vest. Because the classes are imbalanced, accuracy is dominated by the common classes. That is why I report macro-F1 and per-class recall.

Reasons for the model's errors (from the robustness test in reports/detection.json, YOLO11s on synthetically degraded test images):
- clean ${pct(rb.clean.mAP50)}, low light ${pct(rb.low_light.mAP50)}, blur ${pct(rb.blur.mAP50)}, occlusion ${pct(rb.occlusion.mAP50)}, small/distant ${pct(rb.small_distant.mAP50)}. Small, distant workers are the biggest weakness (−${f((rb.clean.mAP50 - rb.small_distant.mAP50) * 100, 1)} points) — important for wide CCTV views.
- Rare classes have fewer training examples (no_vest ${DS.boxes_per_class.train.no_vest} train boxes vs vest ${DS.boxes_per_class.train.vest}).
- "No helmet" means detecting an absence — harder than detecting an object.
- Domain shift: some training images are generated, so real CCTV will likely score lower.`);
}

// ---------------------------------------------------------------- 13 baselines (point 10)
pres.addSection({ title: "10 Baselines" });
{
  const s = content("10 Baselines", "10", "Baselines and alternatives: what each comparison shows");
  s.addChart(pres.charts.BAR, [{ name: "YOLO11s", labels: D.classes, values: Y.per_class_AP50 }, { name: "RetinaNet-R50-FPN", labels: D.classes, values: RN.per_class_AP50 }],
    { x: 0.6, y: 1.25, w: 6.6, h: 3.45, barDir: "col", barGrouping: "clustered", chartColors: [ORANGE, MUTE], showLegend: true, legendPos: "t", legendFontSize: 10, catAxisLabelRotate: -40,
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", title: "Per-class AP@0.5, same test split and evaluator", ...chartBase });
  s.addText(`Shows: YOLO11s is better on ${Y.per_class_AP50.filter((v, i) => v > RN.per_class_AP50[i]).length} of 12 classes at 1/${f(RN.model_size_mb / Y.model_size_mb, 0)} the size and ${f(Y.fps / RN.fps, 0)}× the speed. Caveat: RetinaNet had 6 epochs, YOLO 60.`,
    { x: 0.6, y: 4.72, w: 6.6, h: 0.65, fontSize: 13, color: INK, margin: 2, isTextBox: true, valign: "top" });
  tbl(s, [hdr(["Zone alerts (SIMULATED)", "Event F1", "Recall", "False/h", "Delay s"]),
    ...[["LSTM", LSTM], ["Threshold rule", THR], ["Moving average", MAV]].map(([n, v]) => [n, pct(v.f1), pct(v.recall), f(v.false_alerts_per_hour, 1), f(v.mean_delay_s, 2)])],
    { x: 7.4, y: 1.3, w: 5.33, colW: [1.73, 0.9, 0.9, 0.9, 0.9], fontSize: 11.5 });
  const A = CL.ablations;
  tbl(s, [hdr(["Crop CNN ablation", "Test macro-F1"]), ...Object.entries(A).map(([k, v]) => [k, pct(v.test_macro_f1)]),
    ["always predict " + M.classification.majority_baseline.always_predict, pct(M.classification.majority_baseline.macro_f1)]],
    { x: 7.4, y: 3.0, w: 5.33, colW: [3.53, 1.8], fontSize: 11.5 });
  card(s, 0.6, 5.42, 12.13, 1.08, "Why the chosen model is justified", ["YOLO11s: best accuracy and real-time speed · rule engine for alerts (no false alerts) + LSTM as early warning · BatchNorm matters; CVAE data did not"], { size: 13.5, bullets: false });
  code(s, [ref("baselines", 0), ref("baselines", 1), ref("regularisation", 3), "reports/lstm.json"]);
  s.addNotes(`WHAT TO SAY — each comparison and what it proves

1) YOLO11s vs RetinaNet-R50-FPN (reports/detection.json), same 80 test images, same evaluator (csm/detect_eval.py):
mAP@0.5 ${pct(Y.mAP50)} vs ${pct(RN.mAP50)}; mAP@0.5:0.95 ${pct(Y.mAP50_95)} vs ${pct(RN.mAP50_95)}; ${f(Y.fps, 1)} vs ${f(RN.fps, 1)} FPS; ${f(Y.model_size_mb, 1)} vs ${f(RN.model_size_mb, 1)} MB; ${Y.false_positives} vs ${RN.false_positives} false positives at confidence 0.25. RetinaNet is only level on goggles and Person. Shows: the one-stage YOLO11s is the better choice for real-time PPE detection on a small GPU. Fairness caveat: RetinaNet had only 6 epochs because the 4 GB GPU slowed to over 15 minutes per epoch, so this is not an equal-budget comparison. Its low precision mostly means its confidence scores are calibrated differently.

2) LSTM vs simple rules for zone alerts (reports/lstm.json, SIMULATED trajectories):
LSTM: F1 ${pct(LSTM.f1)}, recall ${pct(LSTM.recall)}, ${f(LSTM.false_alerts_per_hour, 1)} false alerts/hour, warns ${f(Math.abs(LSTM.mean_delay_s), 2)} s early.
Threshold (inside zone for 3 frames): F1 ${pct(THR.f1)}, recall ${pct(THR.recall)}, 0 false alerts, ${f(THR.mean_delay_s, 2)} s late.
Moving average of proximity: F1 ${pct(MAV.f1)}, ${f(MAV.false_alerts_per_hour, 1)} false alerts/hour.
Shows: deep learning is not automatically better. The simple rule is more precise; the LSTM is earlier. So the system uses the rule for real alerts and shows the LSTM as an experimental risk score.

3) Ablations of the crop CNN (reports/classifier.json): full model ${pct(A["full (BN+dropout+aug)"].test_macro_f1)}, without BatchNorm ${pct(A["no BatchNorm"].test_macro_f1)}, without dropout ${pct(A["no dropout"].test_macro_f1)}, without augmentation ${pct(A["no augmentation"].test_macro_f1)}. Only BatchNorm has a clear effect; the others are within single-seed noise on 431 test crops.

4) Majority-class baseline: always predicting "${M.classification.majority_baseline.always_predict}" gives macro-F1 ${pct(M.classification.majority_baseline.macro_f1)} — the floor every real model must beat.

5) CVAE augmentation: adding synthetic crops lowered macro-F1 from ${pct(V.augmentation_experiment["class-balanced"].test_macro_f1)} (class-balanced only) to ${pct(V.augmentation_experiment["class-balanced + CVAE synthetic"].test_macro_f1)} — a negative result I kept.`);
}

// ---------------------------------------------------------------- 14 task-appropriate metrics (point 11)
pres.addSection({ title: "11 Task metrics" });
{
  const s = content("11 Task metrics", "11", "Task-appropriate metrics, explained with our numbers");
  const nv = C4.per_class.no_vest, cmv = C4.confusion_matrix, tpv = cmv[3][3], fpv = cmv.reduce((a, r, i) => a + (i === 3 ? 0 : r[3]), 0), fnv = cmv[3].reduce((a, v, j) => a + (j === 3 ? 0 : v), 0);
  const items = [
    ["Precision = TP / (TP + FP)", `"When it says no_vest, how often is it right?" ${tpv} / (${tpv} + ${fpv}) = ${pct(nv.precision)}`],
    ["Recall = TP / (TP + FN)", `"Of all real no_vest crops, how many were found?" ${tpv} / (${tpv} + ${fnv}) = ${pct(nv.recall)}`],
    ["F1 = 2PR / (P + R)", `one number that is low if either P or R is low → no_vest F1 ${pct(nv.f1)}; macro-F1 = mean over classes`],
    ["Confusion matrix", "rows = truth, columns = prediction; off-diagonal cells say which class is mistaken for which"],
    ["IoU = overlap / union", `a box counts only if IoU ≥ 0.5; YOLO hits average ${pct(MY.mean_iou_tp)}`],
    ["AP, mAP@0.5, mAP@0.5:0.95", `area under precision–recall curve per class, averaged → ${pct(Y.mAP50)} / ${pct(Y.mAP50_95)}`],
    ["Event 2×2 + false alerts/h", `LSTM frame table TP ${n0(M.alerts["LSTM (p>0.5, 3 frames)"].frame_2x2.tp)} · FP ${n0(M.alerts["LSTM (p>0.5, 3 frames)"].frame_2x2.fp)} · FN ${n0(M.alerts["LSTM (p>0.5, 3 frames)"].frame_2x2.fn)} · TN ${n0(M.alerts["LSTM (p>0.5, 3 frames)"].frame_2x2.tn)}`],
    ["MAE / RMSE", "not applicable: no model predicts a continuous number"]];
  items.forEach(([h, t], i) => {
    const x = 0.6 + (i % 2) * 6.135, y = 1.3 + Math.floor(i / 2) * 1.3;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.995, h: 1.18, rectRadius: 0.08, fill: { color: i === 7 ? "F3F4F6" : CARD }, line: { color: CARD } });
    s.addText([{ text: h, options: { bold: true, fontSize: 14, color: i === 7 ? MUTE : INK, fontFace: i < 3 || i === 4 ? MONO : "Calibri", breakLine: true } }, { text: t, options: { fontSize: 12.5, color: i === 7 ? MUTE : INK } }],
      { x: x + 0.15, y: y + 0.06, w: 5.7, h: 1.06, margin: 0, valign: "middle", isTextBox: true });
  });
  code(s, [ref("metrics_classification", 0), ref("metrics_detection", 0), ref("metrics_events", 0), ref("metrics_events", 1)]);
  s.addNotes(`WHAT TO SAY — explain the meaning, not just the value. I use the no_vest class of the crop classifier as the worked example (numbers from reports/metrics.json).

TP (true positive) = a real no_vest predicted as no_vest: ${tpv}. FP (false positive) = something else predicted as no_vest: ${fpv}. FN (false negative) = a real no_vest predicted as something else: ${fnv}.

Precision = TP / (TP + FP) = ${tpv} / ${tpv + fpv} = ${pct(nv.precision)}. Meaning: when the model raises "no vest", it is right ${pct(nv.precision, 0)} of the time. Low precision = many false alarms, officers stop trusting the system.

Recall = TP / (TP + FN) = ${tpv} / ${tpv + fnv} = ${pct(nv.recall)}. Meaning: of all workers really without a vest, it catches ${pct(nv.recall, 0)}. Low recall = missed violations — the dangerous kind of error for safety.

F1 = 2·P·R / (P + R) = ${pct(nv.f1)}. It is the harmonic mean, so it is low if either precision or recall is low. Macro-F1 averages F1 over the 4 classes equally (${pct(C4.macro.f1)}), so the rare classes count as much as the common ones. Weighted F1 (${pct(C4.weighted.f1)}) weights by class size and is closer to accuracy.

Confusion matrix: rows are the truth, columns are the prediction. Every off-diagonal number is a specific mistake, e.g. "${cmv[2][3]} vests predicted as no_vest".

Detection metrics: IoU (intersection over union) = area of overlap ÷ area of union of the predicted and true boxes. A prediction counts as correct only if the class is right AND IoU ≥ 0.5. AP = area under the precision–recall curve of one class (precision at every recall level, 101-point interpolation like COCO). mAP@0.5 averages AP over the 12 classes at IoU 0.5 (${pct(Y.mAP50)}); mAP@0.5:0.95 also averages over stricter IoU thresholds 0.5 to 0.95, so it rewards tight boxes (${pct(Y.mAP50_95)}). Segmentation uses IoU and Dice per class (U-Net mean IoU ${pct(M.segmentation.mIoU)}, pixel accuracy ${pct(M.segmentation.pixel_accuracy)} — pixel accuracy is inflated by the large background).

Alerts: a 2×2 table of TP/FP/FN/TN per frame, plus event-level precision/recall/F1 and false alerts per hour, because an officer cares about missed events and false alarms per shift, not per-frame accuracy. At event level there is no TN (you cannot count "non-events").

MAE / MSE / RMSE / bias are for regression — predicting a number like a distance or a count. No model in this project does that (the LSTM forecasts yes/no zone entry), so these are not applicable, and I say so rather than invent them. The same is true for open-set metrics (AUROC, false-rejection rate): the project has no open-set component.`);
}

// ---------------------------------------------------------------- 15 dashboard evidence
pres.addSection({ title: "Evidence" });
{
  const s = content("Evidence", "✓", "Evidence: metrics recalculated, every topic mapped to code");
  const img = (p, x, cap) => {
    s.addImage({ path: path.join(ROOT, p), x, y: 1.3, w: 5.98, h: 5.98 * 950 / 1500, altText: cap });
    s.addText(cap, { x, y: 1.3 + 5.98 * 950 / 1500 + 0.08, w: 5.98, h: 0.6, fontSize: 12, color: MUTE, margin: 0, isTextBox: true, valign: "top" });
  };
  img("docs/figures/dashboard_model_metrics.png", 0.6, `Model Performance → Model metrics: ${M.checks.filter((c) => c.ok).length}/${M.checks.length} recalculated values equal the reported ones; task → metric → why → file table; shaded confusion matrix.`);
  img("docs/figures/dashboard_code_map.png", 6.75, "Code Map: search “backpropagation” → csm/nn_numpy.py:82 highlighted; Open in VS Code jumps to the line.");
  code(s, ["app/static/app.js", ref("metrics_all", 1), "app/codemap.py", "configs/code_map.yaml"]);
  s.addNotes(`WHAT TO SAY
Two dashboard features support this viva.

Left — Model Performance → Model metrics: the dashboard does not just copy numbers from reports. tools/export_predictions.py runs every trained model once on the test data and saves the raw predictions; tools/build_metrics.py recalculates every metric from them using the project's own metric code (csm/detect_eval.py, tools/train_classifier.py metrics(), tools/train_segmentation.py seg_metrics(), csm/events.py event_metrics()) and checks each against the reported value. ${M.checks.filter((c) => c.ok).length} of ${M.checks.length} values are equal. tests/test_metrics.py fails if any differs. The rebuild is part of train_all.bat.

Right — Code Map: type a topic such as "forward propagation", "backpropagation", "F1", "leakage" or "seed" and it lists every file:line where it is implemented, with a note. Clicking shows the file with the line highlighted; "Open in VS Code" opens the editor at that line (Notepad if VS Code is missing). Line numbers are found live by searching for text, so the map never goes stale. It is read-only, only serves project source files, refuses data, weights, outputs and .git, and only answers local requests.

TIP FOR THE VIVA: keep the dashboard open on the Code Map page. If the examiner asks "where is backpropagation?", type it and open the file.`);
}

// ---------------------------------------------------------------- 16 limitations & Q&A
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  s.addText("Limitations, next steps — questions", { x: 0.8, y: 0.6, w: 11.7, h: 0.9, fontSize: 34, bold: true, color: "FFFFFF", fontFace: "Arial", isTextBox: true, margin: 0 });
  const col = (x, head, items, color) => {
    s.addShape(pres.shapes.OVAL, { x, y: 1.85, w: 0.42, h: 0.42, fill: { color }, line: { color } });
    s.addText(head, { x: x + 0.55, y: 1.82, w: 5, h: 0.48, fontSize: 17, bold: true, color: "FFFFFF", margin: 0, isTextBox: true, valign: "middle" });
    s.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
      { x, y: 2.45, w: 5.6, h: 3.9, fontSize: 14, color: "E5E7EB", valign: "top", margin: 0, isTextBox: true });
  };
  col(0.8, "Honest limitations", ["LSTM trained and tested on simulated data only", "80-image test set, single seed, no confidence intervals", "Some dataset images are AI-generated → domain shift", "Zones drawn by hand; segmentation labels are boxes", "Grad-CAM was not more faithful than random deletion", "Python instead of the C/C++/Java in the brief"], RED);
  col(6.9, "Next steps (PROJECT_PROGRESS.md)", ["Record 10–20 consented, staged CCTV clips → real event and tracking metrics (MOTA / IDF1)", "Add SHWD for cross-dataset helmet tests", "Several seeds + confidence intervals", "Equal-budget RetinaNet on a larger GPU"], GREEN);
  s.addText("Thank you — questions?", { x: 0.8, y: 6.5, w: 11.7, h: 0.6, fontSize: 20, bold: true, color: ORANGE, isTextBox: true, margin: 0 });
  s.addNotes(`WHAT TO SAY
Limitations I want to state myself before being asked:
- The LSTM numbers come from simulated trajectories, so they say nothing about real sites yet.
- The test set is 80 images and every number comes from a single training seed — no confidence intervals.
- The dataset contains generated images; real CCTV will probably score lower (domain shift).
- Restricted zones are drawn by the operator, not learned; segmentation labels are rectangles from boxes, and mask AP cannot be measured.
- Grad-CAM failed the deletion test: removing the top-20% Grad-CAM pixels lowered confidence by ${f(CL.gradcam_deletion_test.mean_conf_drop_gradcam_top20, 3)}, removing 20% random pixels by ${f(CL.gradcam_deletion_test.mean_conf_drop_random20, 3)}. So the heat maps are not shown to be faithful.
- The brief asks for C/C++/Java; the project is Python.

Next steps (from PROJECT_PROGRESS.md): consented real CCTV clips for real event and tracking metrics; add the SHWD dataset for cross-dataset tests; multiple seeds with confidence intervals; an equal-budget RetinaNet run.

LIKELY VIVA QUESTIONS AND SHORT ANSWERS
- Why YOLO over RetinaNet? Higher mAP (${pct(Y.mAP50)} vs ${pct(RN.mAP50)}), 5× faster, 7× smaller — with the caveat of RetinaNet's shorter training.
- Why macro-F1, not accuracy? Imbalance: the always-"${M.classification.majority_baseline.always_predict}" baseline gets ${pct(M.classification.majority_baseline.accuracy)} accuracy but ${pct(M.classification.majority_baseline.macro_f1)} macro-F1.
- What is overfitting and how did you handle it? The model memorises training data; I used weight decay, dropout, BatchNorm, augmentation and picked the epoch with the best validation score.
- How do you know backprop is right? Gradient check error ${U1.gradient_check_max_rel_error.toExponential(1)}.
- Why is there an "uncertain" state? A hidden head is not evidence of a missing helmet; this avoids false alerts.
- How would you deploy it? The dashboard already runs live on webcam or video; next is testing on real, consented site footage.`);
}

(async () => {
  const out = path.join(ROOT, "docs/PRESENTATION.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require(process.env.PPTX_SKILL_THEME || "./apply_theme.js");
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
