"""
import_fashionpedia.py  —  ดึงรูปจากชุดข้อมูล Fashionpedia มาเป็น "รูปผู้สมัคร" ของแต่ละคลาส
=========================================================================================

ใช้ ZoneCropper ตัวเดียวกับตอนรันจริง แล้วเดาคลาสจากป้ายกำกับของชุดข้อมูล + สี + ความยาวแขน
ผลลัพธ์อยู่ที่ data/external/candidates/<โซน>/<คลาส>/  ยังไม่ปนกับ data/<โซน>_raw/
** ต้องตรวจด้วยตาก่อนนำไปเทรน เพราะการเดาจากสีผิดได้ **

วิธีรัน (จาก root ของโปรเจ็ค):
    python uniform_pipeline/import_fashionpedia.py data/external/fashionpedia/train-00000.parquet

ที่มา: Fashionpedia (Jia et al., 2020) สัญญาอนุญาต CC BY 4.0 -> ต้องอ้างอิงในรายงาน
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

import config

# ตัดทุกโซนจากรูปเดียว และยอมให้กางเกงตัดถึงแค่เข่า (เหมือนกล้องหลักในโหมด 2 กล้อง)
config.SHOES_CAMERA_INDEX = None
config.TWO_CAMERA_MODE = False
config.LOWER_FROM_KNEES = True

from zone_cropper import (L_ELBOW, L_WRIST, R_ELBOW, R_WRIST, ZoneCropper,  # noqa: E402
                          write_image)

OUT = Path("data/external/candidates")
MAX_PER_CLASS = 900
MIN_SIDE = {"head": 64, "upper": 110, "lower": 110, "shoes": 80}

# หมายเลขหมวดของ Fashionpedia (ดูใน README.md ของชุดข้อมูล)
SHIRT, PANTS, SHORTS, SKIRT, DRESS, JUMPSUIT = 0, 6, 7, 8, 10, 11
OUTER = {2, 3, 4, 5, 9, 12}                 # สเวตเตอร์ คาร์ดิแกน แจ็กเก็ต เสื้อกั๊ก โค้ต เคป
TOPS = {0, 1} | OUTER
HAT, HEADCOVER, SCARF, HOOD, SHOE, SLEEVE = 14, 15, 25, 27, 23, 31


def inside(box, zone_box):
    """สัดส่วนของ box ที่อยู่ในกรอบโซน (0-1)"""
    w = min(box[2], zone_box[2]) - max(box[0], zone_box[0])
    h = min(box[3], zone_box[3]) - max(box[1], zone_box[1])
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    return max(0, w) * max(0, h) / area


def garment_color(image, box, zone_box, band):
    """
    วัดสีเสื้อผ้า คืน (ความสว่างกลาง, ความสดสีกลาง, ความสว่างส่วนมืด, สัดส่วนพิกเซลสีสด)
    band = ช่วงความสูงที่วัด (0 = ขอบบน, 1 = ขอบล่าง) กางเกงวัดเฉพาะช่วงบน
    เพราะช่วงล่างตรงกลางเป็นช่องว่างระหว่างขา จะได้สีพื้นหลังแทนสีกางเกง
    """
    x1, y1 = max(box[0], zone_box[0]), max(box[1], zone_box[1])
    x2, y2 = min(box[2], zone_box[2]), min(box[3], zone_box[3])
    w, h = x2 - x1, y2 - y1
    patch = image[int(y1 + band[0] * h):int(y1 + band[1] * h), int(x1 + .25 * w):int(x1 + .75 * w)]
    if patch.size == 0:
        return None
    pixels = patch.reshape(-1, 3).astype(int)
    value = pixels.max(axis=1)
    chroma = value - pixels.min(axis=1)          # 0 = ดำ/เทา/ขาว, มาก = สีสด
    return (np.median(value), np.median(chroma), np.percentile(value, 15), np.mean(chroma > 40))


def sleeve_length(sleeves, kpts):
    """'long' / 'short' / None (ไม่แน่ใจ) โดยดูว่าแขนเสื้อคลุมถึงข้อมือหรือหยุดเหนือศอก"""
    votes = []
    for elbow, wrist in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        e, w = kpts[elbow], kpts[wrist]
        if e[2] < 0.5 or w[2] < 0.5:
            continue
        pad = 0.25 * float(np.hypot(e[0] - w[0], e[1] - w[1]))

        def covered(p, margin):
            return any(b[0] - margin <= p[0] <= b[2] + margin
                       and b[1] - margin <= p[1] <= b[3] + margin for b in sleeves)
        if covered(w, pad):
            votes.append("long")
        elif not covered(w, 2 * pad):
            votes.append("short")
        else:
            votes.append("unsure")
    return votes[0] if votes and len(set(votes)) == 1 and votes[0] != "unsure" else None


def label_zones(image, objects, crops, kpts):
    """คืน {โซน: คลาส} เฉพาะโซนที่เดาได้ชัดพอ"""
    items = list(zip(objects["category"], objects["bbox"]))
    result = {}

    def found(zone, wanted, share=0.5):
        zone_box = crops[zone].box
        return [(c, b) for c, b in items if c in wanted and inside(b, zone_box) >= share]

    if crops["head"].visible:
        if found("head", {HAT}):
            result["head"] = "other_head"
        elif found("head", {HEADCOVER}, 0.3):
            result["head"] = "_check_headcover"
        elif not found("head", {SCARF, HOOD}, 0.2):
            result["head"] = "hair"

    if crops["upper"].visible:
        tops = found("upper", TOPS | {DRESS, JUMPSUIT}, 0.4)
        kinds = {c for c, _ in tops}
        if kinds == {SHIRT}:
            color = garment_color(image, max(tops, key=lambda t: inside(t[1], crops["upper"].box))[1],
                                  crops["upper"].box, (.2, .8))
            if color is not None:
                value, chroma, dark, vivid = color
                if value >= 155 and chroma <= 32 and dark >= 105 and vivid < 0.15:
                    sleeves = [b for c, b in items if c == SLEEVE]
                    length = sleeve_length(sleeves, kpts) if sleeves else None
                    if length:
                        result["upper"] = f"white_{length}"
                elif chroma >= 50 or value <= 130:
                    result["upper"] = "other_upper"
        elif kinds:
            result["upper"] = "other_upper"

    if crops["lower"].visible:
        lowers = found("lower", {PANTS, SHORTS, SKIRT, DRESS}, 0.4)
        if len(lowers) == 1:
            kind, box = lowers[0]
            color = garment_color(image, box, crops["lower"].box, (.08, .45))
            if color is not None:
                value, chroma, _, vivid = color
                black = value <= 62 and chroma <= 16 and vivid < 0.08
                clearly_not_black = value >= 95 or chroma >= 40
                if kind == SHORTS or (clearly_not_black and kind != DRESS):
                    result["lower"] = "other_lower"
                elif black and kind == PANTS:
                    result["lower"] = "pants"
                elif black and kind == SKIRT:
                    result["lower"] = "skirt"
    return result


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("วิธีใช้: python uniform_pipeline/import_fashionpedia.py <ไฟล์ .parquet> [ส่วนที่/จำนวนส่วน]")
    # แบ่งงานให้หลายโปรเซสช่วยกันได้ เช่น 0/3 1/3 2/3 (ไม่ใส่ = ทำคนเดียวทั้งหมด)
    part, parts = (int(v) for v in sys.argv[2].split("/")) if len(sys.argv) == 3 else (0, 1)
    if parts > 1:
        import torch
        torch.set_num_threads(2)
    cropper = ZoneCropper()
    original_pose = cropper.pose_fn
    last = {}

    def pose_and_remember(frame):
        last["found"] = original_pose(frame)
        return last["found"]
    cropper.pose_fn = pose_and_remember

    counts, rows, seen = Counter(), [], 0
    for number, batch in enumerate(pq.ParquetFile(sys.argv[1]).iter_batches(batch_size=32)):
        if number % parts != part:
            continue
        for row in batch.to_pylist():
            seen += 1
            image = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            ok, crops = cropper.crop(image)
            if not ok:
                continue
            labels = label_zones(image, row["objects"], crops, last["found"][1])
            to_save = {z: (c, crops[z].image) for z, c in labels.items()}

            # รองเท้า: ป้ายกำกับไม่บอกว่าหุ้มส้นหรือแตะ -> เก็บไว้ให้คนแยกเอง
            shoes = [b for c, b in zip(row["objects"]["category"], row["objects"]["bbox"]) if c == SHOE]
            if len(shoes) == 2:
                x1, y1 = min(b[0] for b in shoes), min(b[1] for b in shoes)
                x2, y2 = max(b[2] for b in shoes), max(b[3] for b in shoes)
                m = 0.1 * max(x2 - x1, y2 - y1)
                to_save["shoes"] = ("_unsorted", image[max(0, int(y1 - m)):int(y2 + m),
                                                       max(0, int(x1 - m)):int(x2 + m)])

            for zone, (cls, crop) in to_save.items():
                if min(crop.shape[:2]) < MIN_SIDE[zone] or counts[zone, cls] >= MAX_PER_CLASS // parts:
                    continue
                name = f"fp_{row['image_id']}.jpg"
                if write_image(OUT / zone / cls / name, crop):
                    counts[zone, cls] += 1
                    rows.append([zone, cls, name, row["image_id"]])
        if seen % 640 == 0:
            print(f"ดูแล้ว {seen} รูป", flush=True)

    with (OUT / f"manifest_{part}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["zone", "class", "file", "fashionpedia_image_id"], *rows])
    print(f"ดูทั้งหมด {seen} รูป")
    for (zone, cls), n in sorted(counts.items()):
        print(f"  {zone:6} {cls:18} {n}")


if __name__ == "__main__":
    main()
