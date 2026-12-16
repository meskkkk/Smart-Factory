# PPE detector v0.5.0: handoff for the app

This folder has everything needed to build the PPE app. It contains the trained model, its settings, test data with expected answers, and this README. The README explains what the model outputs and how to turn its boxes into a per-person verdict (helmet / vest present or missing).

```
ppe_handoff_v0.5.0/
├── ppe_detector_v5.pt          the model (YOLOv8n, 6.2 MB)
├── config.yaml                 every threshold and setting (don't hard-code them)
├── README.md                   this file
└── test_data/
    ├── images/                 30 held-out photos (cppe_01.jpg … cppe_30.jpg)
    ├── labels/                 their ground-truth labels (YOLO format, see section 7)
    ├── expected_results.json   what a correct app should output for each photo
    ├── expected_annotated/     the same results drawn on the photos
    └── sample_clip.mp4         12 s, 720p clip (slow pans across 6 test photos) to test video input
```

---

## 1. Setup

Tested with Python 3.11, `ultralytics 8.4.242`, `opencv-python 4.x`, on a laptop CPU (no GPU needed).

```bash
pip install ultralytics opencv-python pyyaml
```

```python
import yaml, cv2
from ultralytics import YOLO

cfg = yaml.safe_load(open("config.yaml"))
model = YOLO("ppe_detector_v5.pt")              # load ONCE at startup, not per frame

frame = cv2.imread("test_data/images/cppe_02.jpg")   # BGR, any size
r = model.predict(frame, imgsz=cfg["model"]["imgsz"], conf=0.25,
                  iou=cfg["model"]["iou_nms"], verbose=False)[0]
for (x1, y1, x2, y2), conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
    name = model.names[int(cls)]                   # "person" | "helmet" | "vest"
    if conf >= cfg["thresholds"][name]["min"]:
        print(name, round(conf, 2), int(x1), int(y1), int(x2), int(y2))
```

`conf=0.25` is the lowest `min` threshold in `config.yaml`. Ask the model for everything down to that value, then filter each class with its own threshold.
Boxes come back in **pixels of the original frame**, as `x1, y1, x2, y2` with the origin at the top-left.

Speed: about 30 ms per image on a 4-core CPU. A 720p video runs at about 45 FPS if the model runs on every 2nd frame.

---

## 2. The model

| | |
|---|---|
| Architecture | YOLOv8n (3.0 M parameters), fine-tuned from COCO weights |
| Input size | 640 px (letterboxed automatically by Ultralytics) |
| Classes | `0 = person`, `1 = helmet`, `2 = vest` |
| Training data | SH17, Construction-PPE, Construction Site Safety, Safety Helmet & Reflective Jacket, Hard Hat Workers (30 epochs, T4 GPU) |
| Version | `ppe_detector 0.5.0` (put this in every event) |

Accuracy on held-out test sets (mAP50, higher is better, 1.0 is perfect):

| Test set | person | helmet | vest |
|---|---|---|---|
| Safety Helmet & Reflective Jacket (3,087 helmets, 2,347 vests) | not labelled | 0.93 | 0.91 |
| Hard Hat Workers (1,807 helmets) | not labelled | 0.94 | not labelled |
| Construction Site Safety | 0.75 | 0.85 | 0.79 |
| SH17 (factory photos; small: only 70 helmets, 58 vests) | 0.89 | 0.63 | 0.43 |

The model only draws boxes. It does **not** know whose helmet is whose, and a helmet lying on a shelf is still a "helmet". The rules in sections 3 and 4 decide that.

---

## 3. Confidence thresholds (`thresholds` in config.yaml)

| Class | Keep if confidence ≥ | Counts as "present" if ≥ | Between the two |
|---|---|---|---|
| person | 0.35 | n/a | n/a |
| helmet | 0.25 | 0.45 | "uncertain" |
| vest | 0.25 | 0.45 | "uncertain" |

A weak helmet or vest is never silently treated as present or as missing. It becomes **uncertain**, which means a human should check it (team guide 2.2).

---

## 4. Per-person compliance rules (`association` in config.yaml)

For every **person** box, decide `helmet` and `vest`, each one of `present` / `missing` / `uncertain`.

### 4.1 Regions

Let the person box be `(x1, y1, x2, y2)`, with `w = x2 - x1` and `h = y2 - y1`.

```
head region  = (x1 - 0.15w,  y1 - 0.20h,  x2 + 0.15w,  y1 + 0.30h)
torso region = (x1 - 0.05w,  y1 + 0.10h,  x2 + 0.05w,  y1 + 0.80h)
```

### 4.2 Can this item belong to this person? (match score, 0 = no)

**Helmet → person.** The score is 0 unless all three of these hold:
- the helmet's centre is inside the head region;
- at least `min_overlap_helmet` = 50% of the helmet's area is inside the head region;
- the helmet is no wider than `max_helmet_width` = 1.3 × w.

If they all hold:
```
overlap = area(helmet ∩ head region) / area(helmet)
dx      = |helmet centre x − person centre x| / w
score   = overlap × (1 − min(dx, 0.9))          # prefers helmets centred over the person
```

**Vest → person.** The score is 0 unless both of these hold:
- the vest's centre is inside the torso region;
- at least `min_overlap_vest` = 50% of the vest's area is inside the **person box**.

If they hold:
```
overlap = area(vest ∩ person box) / area(vest)
fill    = area(vest ∩ person box) / area(person box)
score   = overlap × (0.5 + min(fill, 0.5))      # prefers the person the vest fills most
```

### 4.3 Assign each item to at most one person

Do this separately for helmets and for vests:

1. Start every person at `missing`.
2. For each item, score it against every person. Keep the best person and note the runner-up. If `best − runner_up < ambiguity_margin` (0.15), the item is **ambiguous**.
3. Sort the items by their best score, highest first. Go down the list. Skip an item if its best person already has an item of this type. Otherwise give the item to that person:
   - if the item is ambiguous, that person is `uncertain`, and the runner-up is also set to `uncertain` if they were `missing` (the item could be theirs);
   - else, if the item's confidence is at least `confirm` (0.45), the person is `present`;
   - else the person is `uncertain` (low-confidence item).

### 4.4 Extra checks after assignment

- If the person box is shorter than `min_person_height` (48 px), any `missing` becomes `uncertain`, because the person is too small to judge.
- If the person box touches the top of the frame (`y1 ≤ edge_margin`, 4 px), a `missing` helmet becomes `uncertain`, because the head may be outside the frame.

### 4.5 Verdict per person

| helmet | vest | status |
|---|---|---|
| present | present | `compliant` |
| either one uncertain | | `uncertain` |
| missing | present | `helmet_missing` |
| present | missing | `vest_missing` |
| missing | missing | `helmet_and_vest_missing` |

The "either one uncertain" row is checked before the missing rows. So `helmet = missing, vest = uncertain` gives `uncertain`.

Also record a short reason for each uncertain item, for example `"low-confidence helmet (0.39)"`, `"helmet could belong to two overlapping people"` or `"person too small to judge"`. The app can show these to the reviewer.

Suggested colours: green = compliant, red = any `*_missing`, orange = uncertain.

---

## 5. Event format (`events` in config.yaml)

This is the shared contract from team guide section 7. Send **one event per person who is not compliant**. Compliant people produce no event. Until the backend's MQTT is ready, append each event as one JSON line to `outputs/events.jsonl`.

```json
{
  "event_id": "5f967647-ba50-473f-842b-7913e72d69ab",
  "event_type": "ppe_violation",
  "timestamp": "2026-12-16T18:46:11.770Z",
  "camera_id": "CAM_01",
  "area_id": "AREA_01",
  "class": "helmet_and_vest_missing",
  "confidence": 0.9331,
  "bounding_box": {"x1": 737, "y1": 406, "x2": 1121, "y2": 1442},
  "frame_size": {"width": 2048, "height": 1536},
  "helmet_present": false,
  "vest_present": false,
  "reasons": [],
  "tracking_id": "track_3",
  "model_name": "ppe_detector",
  "model_version": "0.5.0",
  "snapshot_ref": "outputs/snapshots/CAM_01_f000058_t3.jpg",
  "review_status": "pending"
}
```

| Field | Rule |
|---|---|
| `event_type` | `ppe_violation` for the three `*_missing` statuses, `ppe_review` for `uncertain` |
| `class` | the person's status from 4.5 |
| `confidence` | the person's confidence. If an item is uncertain, use the lower of that and the item's confidence |
| `bounding_box` | the **person** box, in original-frame pixels with a top-left origin (`frame_size` gives the frame) |
| `helmet_present` / `vest_present` | `true` / `false`, or `null` when uncertain |
| `tracking_id` | video only: a temporary track ID, which is **not** a person's identity. `null` for single photos |
| `review_status` | `pending` for violations, `needs_review` for uncertain |
| `timestamp` | UTC, ISO 8601 |
| `snapshot_ref` | path to the annotated frame saved as evidence (optional, `save_snapshots`) |

CV only reports what it sees. The backend's Alert Engine decides severity and whether an incident is confirmed.

---

## 6. Video and camera input (`video` in config.yaml)

- Run the model on every `frame_stride` = 2nd frame, and redraw the last results on the frames in between.
- **Tracking:** match each new person box to an existing track by the highest IoU, with at least `track_iou` = 0.3, one-to-one. Unmatched people start a new track. Drop a track after `track_max_missed` = 15 processed frames without a match. (Ultralytics' built-in ByteTrack, `model.track(..., persist=True)`, is a good drop-in alternative.)
- **No event spam:** only send an event when a track has kept the same non-compliant status for `persist_frames` = 5 processed frames in a row. Don't send the same (track, status) again within `cooldown_s` = 30 s. For video files, measure time as `frame_index / fps`, not wall-clock time.
- Handle failed reads, the end of a file and camera disconnects without crashing (retry a live camera a few times before giving up).

---

## 7. Test data and how to check your app

`test_data/images/` holds 30 photos from the **Construction-PPE val split** (CC BY 4.0, Ultralytics). The model never trained on these. They were picked so every status appears at least 6 times:

| status | people |
|---|---|
| compliant | 16 |
| helmet_missing | 10 |
| vest_missing | 6 |
| helmet_and_vest_missing | 30 |
| uncertain | 16 |

**`expected_results.json`** gives, for each photo, the people that v0.5.0 plus the rules above produce:

```json
"cppe_03.jpg": {
  "width": 2048, "height": 1360,
  "people": [
    {"status": "uncertain", "helmet": "uncertain", "vest": "present",
     "helmet_present": null, "vest_present": true,
     "person":     {"cls": "person", "confidence": 0.7092, "x1": 1425, "y1": 409, "x2": 1592, "y2": 682},
     "helmet_box": {"cls": "helmet", "confidence": 0.3927, "x1": 1420, "y1": 405, "x2": 1480, "y2": 459},
     "vest_box":   {"cls": "vest",   "confidence": 0.4901, "x1": 1467, "y1": 444, "x2": 1580, "y2": 570},
     "reasons": ["low-confidence helmet (0.39)"]},
    ...
```

To check your app: run it on each photo and compare the list of `status` values with `expected_results.json`. A correct implementation matches on almost every photo. A couple of near-threshold people may differ because of version or rounding differences, so compare boxes with a tolerance of a few pixels. `expected_annotated/` shows the same results drawn, to compare by eye.

**`labels/`** holds the dataset's own human labels, one `.txt` per photo. Each line is `class cx cy w h`, normalised to 0–1. The class IDs belong to **this dataset, not the model**: `0 helmet, 2 vest, 5 person, 6 no_helmet, 11 no_vest` (also 1 gloves, 3 boots, 4 goggles, 7 no_goggle, 8 no_gloves, 9 no_boots, 10 forklift, which you can ignore). Use `no_helmet` / `no_vest` to measure how often the app catches real violations.

**`sample_clip.mp4`** is not real CCTV. It is made of slow pans across six of the test photos (2 s each, 25 FPS). Use it to test video reading, tracking and event de-duplication. For real footage, free construction-site clips from Pexels or Pixabay work well.

### Measured accuracy of the rules (all 200 Construction-PPE val photos, 481 labelled people)

The detector found 424 of the 481 people (88%). For those:

| Labelled | → present | → missing | → uncertain |
|---|---|---|---|
| wearing helmet (267) | 213 | 30 | 24 |
| no helmet (151) | 5 | **126** | 20 |
| wearing vest (320) | 284 | 18 | 18 |
| no vest (104) | 3 | **94** | 7 |

- Missing helmets were caught 83% of the time, and missing vests 90%.
- About 3% of real violations were wrongly called "present".
- False alarms: 11% of helmet-wearers and 6% of vest-wearers were flagged as missing it.

This dataset is partly AI-generated, so expect lower numbers on real factory footage.

---

## 8. Known limitations

- Vest is the weakest class on real factory photos (SH17 vest mAP50 0.43).
- Very small or distant people are often missed, or come out as uncertain.
- The rules assume roughly upright people seen from the front, side or slightly above. Crouching, lying down, or a camera looking straight down can give wrong verdicts.
- Crowded scenes where people overlap produce more `uncertain` results. This is by design.
- Licences: the model weights are AGPL-3.0 (Ultralytics) and were trained partly on SH17, which is non-commercial. That's fine for the student project, but not for a commercial product.
