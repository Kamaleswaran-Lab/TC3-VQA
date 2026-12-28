# Writes results/detector.json into a built deposit: YOLOv8s trained on the released equipment boxes, validated on the
# frame split and on the video split (frames of test-split videos held out), overall and per class. Values are read from
# the validation logs of the runs (yolo detect train and val on the output of build_yolo_dataset); the video-split log is given by
# TC3_VQA_YOLO_VIDEO_LOG because that run is repeated whenever the video split changes.
# Usage: export_detector.py <deposit_dir>
from tc3_vqa.paths import WORK
import csv, json, os, sys

POOL = WORK
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs")
LOGS = {"frame": os.environ.get("TC3_VQA_YOLO_FRAME_LOG", f"{LOG}/yolo_frame.log"),
        "video": os.environ.get("TC3_VQA_YOLO_VIDEO_LOG", f"{LOG}/yolo_video.log")}   # production-group split of 2026-12-24


def read(path):
    rows = [l.split() for l in open(path, errors="replace").read().replace("\r", "\n").split("\n")]
    k = max(i for i, r in enumerate(rows) if r[:1] == ["all"])            # the separate validation run comes last
    return {r[0]: {"frames": int(r[1]), "instances": int(r[2]), "precision": float(r[3]), "recall": float(r[4]),
                   "mAP50": float(r[5]), "mAP50_95": float(r[6])} for r in rows[k:k + 20] if len(r) == 7 and r[1].isdigit()}


def main(dep):
    coco = json.load(open(f"{dep}/data/detection_coco.json"))
    boxed = {im["file_name"] for im in coco["images"] if any(a["image_id"] == im["id"] for a in coco["annotations"])}
    split = {r["video_id"]: r["split"] for r in csv.DictReader(open(f"{dep}/meta/splits/video_split.csv"))}
    out = {"model": "YOLOv8s (ultralytics COCO weights), epochs 100, imgsz 640, batch 32, patience 30, seed 0",
           "note": "Trained on the released boxes. The frame split holds out a random 20% of the frames with boxes (seed 0), so "
                   "frames of one video are on both sides; the video split holds out the frames of the test-split videos of "
                   "meta/splits/video_split.csv. Box positions were not compared with manually drawn boxes, and several classes "
                   "have fewer than ten held-out instances, so class-level values are imprecise.", "splits": {}}
    for name, log in LOGS.items():
        if not log or not os.path.exists(log):
            print(f"detector: no log for the {name} split; results/detector.json not written"); return
        d = f"{POOL}/yolo_release_{name}"
        tr, va = (set(os.listdir(f"{d}/images/{s}")) for s in ("train", "val"))
        assert tr | va == boxed and not tr & va, name                       # the run used the boxed frames of this release
        if name == "video":
            assert va == {f for f in boxed if split[f.split("__")[0]] == "test"}, "the detector run predates the current video split"
        r = read(log)
        assert r["all"]["frames"] == len(va), (name, r["all"]["frames"], len(va))
        out["splits"][name] = {"train_frames": len(tr), "held_out_frames": len(va), "overall": r.pop("all"), "by_class": r}
    json.dump(out, open(f"{dep}/results/detector.json", "w"), indent=1)
    print("detector:", {k: (v["train_frames"], v["held_out_frames"], v["overall"]["mAP50"], v["overall"]["mAP50_95"]) for k, v in out["splits"].items()})


if __name__ == "__main__":
    main(sys.argv[1])
