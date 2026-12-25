"""
ทดสอบโมเดล
  python predict.py path/to/image.jpg      -> ทำนายภาพเดียว
  python predict.py path/to/folder         -> ทำนายทุกภาพในโฟลเดอร์
  python predict.py                        -> เปิด webcam (กด q เพื่อออก)

กติกาตัดสิน
  YES  : เป็นเสื้อ 1 ใน 4 แบบ และความมั่นใจ >= MIN_CONF
  FAIL : ทายว่าเป็น "other" หรือความมั่นใจต่ำกว่า MIN_CONF
         (ถือว่าไม่ตรงกับตัวอย่างใดเลย)
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

WEIGHTS = "runs/classify/shirt_cls/weights/best.pt"
UNIFORM_CLASSES = {
    "white_long": "เสื้อขาวแขนยาว",
    "white_short": "เสื้อขาวแขนสั้น",
    "shop_long": "เสื้อช็อปแขนยาว",
    "shop_short": "เสื้อช็อปแขนสั้น",
    "pants": "กางเกง",
    "skirt": "กระโปรง",
    "shoes": "รองเท้า"
}
MIN_CONF = 0.50   # ปรับได้หลังดูผลจริง

model = YOLO(WEIGHTS)


def classify(img):
    """คืนค่า (verdict, class_name, conf, all_probs)"""
    r = model(img, verbose=False)[0]
    probs = r.probs.data.tolist()
    all_probs = {r.names[i]: p for i, p in enumerate(probs)}  # ใช้ชื่อ class ไม่ใช้ ID

    name = r.names[r.probs.top1]
    conf = float(r.probs.top1conf)

    if name in UNIFORM_CLASSES and conf >= MIN_CONF:
        verdict = "YES"
    else:
        verdict = "FAIL"
    return verdict, name, conf, all_probs


def run_images(target: Path):
    files = [target] if target.is_file() else sorted(target.glob("*.*"))
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        verdict, name, conf, all_probs = classify(img)

        print(f"\n=== {f.name} ===")
        for cls, p in sorted(all_probs.items(), key=lambda x: -x[1]):
            th = UNIFORM_CLASSES.get(cls, "ไม่ใช่ชุดที่กำหนด")
            print(f"  {th:20s} {p * 100:6.2f}%")

        if verdict == "YES":
            print(f"  ผลลัพธ์: YES -> {UNIFORM_CLASSES[name]} ({conf * 100:.2f}%)")
        else:
            print(f"  ผลลัพธ์: FAIL -> ไม่พบในตัวอย่าง (สูงสุด {conf * 100:.2f}%)")


def run_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.resize(frame, (640, 640))
        frame = cv2.flip(frame, 1)   # กล้อง webcam จะกลับซ้าย-ขวา ให้แก้กลับ
        verdict, name, conf, all_probs = classify(frame)

        if verdict == "YES":
            head, color = f"YES:  {name}{conf * 100:.1f}%", (0, 200, 0)
        else:
            head, color = f"FAIL {name} (max {conf * 100:.1f}%)", (0, 0, 255)
        cv2.putText(frame, head, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # แสดงเปอร์เซ็นต์ทุก class
        y = 80
        for cls, p in sorted(all_probs.items(), key=lambda x: -x[1]):
            cv2.putText(frame, f"{cls:12s} {p * 100:5.1f}%", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            y += 25

        cv2.imshow("Shirt classifier", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_images(Path(sys.argv[1]))
    else:
        run_webcam()
