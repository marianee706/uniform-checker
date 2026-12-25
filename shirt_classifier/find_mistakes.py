"""
find_mistakes.py  —  ดูว่าโมเดลทายภาพไหนผิด (จะได้รู้ว่าควรเก็บภาพเพิ่มแบบไหน)
===========================================================================

ตัวเลข accuracy บอกแค่ "ผิดกี่ภาพ" แต่ไม่บอกว่า "ผิดภาพอะไร" สคริปต์นี้เปิดดูได้ทีละภาพ

วิธีใช้ (รันจาก root ของโปรเจ็ค):
    python shirt_classifier/find_mistakes.py shoes          # ดูชุด test (ค่าเริ่มต้น)
    python shirt_classifier/find_mistakes.py shoes val      # ดูชุด val
    python shirt_classifier/find_mistakes.py lower          # โซนอื่นก็ใช้ได้ (head, upper, lower, shoes)

ผลลัพธ์:
    1) ถูกกี่ภาพ แยกตามคลาสจริง
    2) รายการภาพที่ทายผิด (เรียงจาก "มั่นใจแต่ผิด" มากสุดก่อน) เปิดไฟล์นั้นดูด้วยตาได้
    3) ภาพที่ทายถูกแต่มั่นใจต่ำกว่า MIN_CONF (ในระบบจริงจะถูกนับว่า "ไม่ผ่าน")
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MIN_CONF = 0.60                     # ให้ตรงกับ MIN_CONF ใน uniform_pipeline/config.py
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_image(path):
    """อ่านภาพ (ใช้ได้แม้ path มีภาษาไทย)"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    if len(sys.argv) < 2:
        sys.exit("วิธีใช้: python shirt_classifier/find_mistakes.py <โซน> [test|val]\n"
                 "ตัวอย่าง: python shirt_classifier/find_mistakes.py shoes")
    zone = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "test"

    weights = Path(f"runs/classify/{zone}_cls/weights/best.pt")
    data_dir = Path(f"data/{zone}_cls/{split}")
    for path in (weights, data_dir):
        if not path.exists():
            sys.exit(f"ไม่พบ {path}  (ต้องรันจาก root ของโปรเจ็ค และเทรนโซนนี้ก่อน)")

    model = YOLO(str(weights))
    print(f"โมเดล: {weights}  |  ชุดข้อมูล: {data_dir}")

    per_class = {}          # {คลาสจริง: [ถูก, ทั้งหมด]}
    wrong, low_conf = [], []

    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        truth = class_dir.name
        per_class[truth] = [0, 0]
        for file in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in EXTS):
            image = read_image(file)
            if image is None:
                continue
            result = model(image, verbose=False)[0]
            predicted = result.names[result.probs.top1]
            confidence = float(result.probs.top1conf)

            per_class[truth][1] += 1
            if predicted == truth:
                per_class[truth][0] += 1
                if confidence < MIN_CONF:
                    low_conf.append((file, truth, confidence))
            else:
                wrong.append((file, truth, predicted, confidence))

    total = sum(n for _, n in per_class.values())
    correct = sum(c for c, _ in per_class.values())
    if total == 0:
        sys.exit("ไม่พบภาพในชุดข้อมูลนี้เลย")

    print(f"\nทั้งหมด {total} ภาพ ถูก {correct} ({correct / total:.0%})\n")
    print("แยกตามคลาสจริง:")
    for name, (c, n) in per_class.items():
        print(f"  {name:14s} ถูก {c}/{n}")

    print(f"\nภาพที่ทายผิด {len(wrong)} ภาพ (เรียงจากมั่นใจผิดมากสุดก่อน):")
    for file, truth, predicted, confidence in sorted(wrong, key=lambda w: -w[3]):
        print(f"  {file}\n      จริง = {truth}   ทาย = {predicted} ({confidence:.0%})")
    if not wrong:
        print("  (ไม่มี)")

    print(f"\nภาพที่ทายถูกแต่มั่นใจต่ำกว่า {MIN_CONF:.0%} "
          f"(ในระบบจริงจะนับว่าไม่ผ่าน) {len(low_conf)} ภาพ:")
    for file, truth, confidence in sorted(low_conf, key=lambda w: w[2]):
        print(f"  {file}   {truth} ({confidence:.0%})")
    if not low_conf:
        print("  (ไม่มี)")


if __name__ == "__main__":
    main()
