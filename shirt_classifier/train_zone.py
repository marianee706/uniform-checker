"""
ส่วนที่ไฟล์ train_cls_*.py ทั้ง 4 โซนใช้ร่วมกัน
เทรนแล้วเก็บเป็นโฟลเดอร์ใหม่เสมอ ไม่ทับโมเดลที่ใช้อยู่ จากนั้นเทียบกับตัวเดิมด้วยรูป test ชุดเดียวกัน
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "uniform_pipeline"))
from config import CLASSIFIER_WEIGHTS   # โมเดลที่ระบบใช้อยู่ตอนนี้

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_correct(weights, test_dir):
    """คืน {คลาส: (ทายถูก, ทั้งหมด)}"""
    model = YOLO(str(weights))
    result = {}
    for folder in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        images = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        correct = 0
        for image in images:
            pred = model.predict(str(image), verbose=False)[0]
            correct += pred.names[pred.probs.top1] == folder.name
        result[folder.name] = (correct, len(images))
    return result


def train_zone(zone, data_dir, epochs=50):
    data_dir = ROOT / data_dir
    model = YOLO("yolov8n-cls.pt")    # ตัวเล็ก เทรนเร็ว
    model.train(
        data=str(data_dir),
        epochs=epochs,
        patience=15,      # หยุดเองถ้า val ไม่ดีขึ้น 15 รอบติด
        imgsz=224,
        batch=16,
        workers=0,
        project=str(ROOT / "runs" / "classify"),
        name=f"{zone}_cls_new",
        exist_ok=False,   # ถ้ามีชื่อนี้แล้วจะเติมเลขต่อท้ายให้เอง
        fliplr=0.5,       # augment: กลับซ้าย-ขวา
        hsv_v=0.4,        # augment: ความสว่าง (ช่วยเรื่องแสงต่างกัน)
    )
    new_weights = Path(model.trainer.best)

    print("\nเทียบกับรูป test (ทายถูก/ทั้งหมด)")
    test_dir = data_dir / "test"
    new = count_correct(new_weights, test_dir)
    old_weights = ROOT / CLASSIFIER_WEIGHTS[zone]
    old = count_correct(old_weights, test_dir) if old_weights.exists() else {}
    for label, (correct, total) in new.items():
        before = f"{old[label][0]}/{total}" if old else "-"
        print(f"  {label:<12} เดิม {before:<8} ใหม่ {correct}/{total}")
    before = f"{sum(c for c, _ in old.values())}" if old else "-"
    print(f"  {'รวม':<12} เดิม {before:<8} ใหม่ {sum(c for c, _ in new.values())}"
          f"  จาก {sum(t for _, t in new.values())} รูป")

    print("\nถ้าตัวใหม่ดีกว่า แก้ CLASSIFIER_WEIGHTS ใน uniform_pipeline/config.py เป็น")
    print(f'  "{zone}": "{new_weights.relative_to(ROOT).as_posix()}",')
    return new_weights
