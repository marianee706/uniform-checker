"""
เทรน YOLOv8 classification แยกเสื้อ 4 ประเภท
ผลลัพธ์อยู่ที่ runs/classify/shirt_cls/  (weights/best.pt, confusion_matrix.png, results.csv)
"""
from ultralytics import YOLO

DATA_DIR = "data/shoes_cls"   # โฟลเดอร์ที่มี train/ val/ test/

if __name__ == "__main__":        # จำเป็นบน Windows เพราะ dataloader ใช้ multiprocessing
    model = YOLO("yolov8n-cls.pt")    # ตัวเล็ก เทรนเร็ว เหมาะกับการลองระบบ

    model.train(
        data=DATA_DIR,
        epochs=50,
        patience=10,      # หยุดเองถ้า val ไม่ดีขึ้น 10 รอบติด
        imgsz=224,
        batch=16,
        name="shoes_cls",
        exist_ok=True,
        fliplr=0.5,       # augment: กลับซ้าย-ขวา
        hsv_v=0.4,        # augment: ความสว่าง (ช่วยเรื่องแสงต่างกัน)
    )

    # ประเมินบน test set ที่โมเดลไม่เคยเห็น
    best = YOLO("runs/classify/shoes_cls/weights/best.pt")
    metrics = best.val(data=DATA_DIR, split="test")
    print(f"Test top-1 accuracy: {metrics.top1:.3f}")
