"""
list_cameras.py  —  ดูว่าเครื่องมีกล้องกี่ตัว และแต่ละหมายเลขคือกล้องตัวไหน
=========================================================================

ใช้ตอนตั้งค่าโหมด 2 กล้อง: บน Windows หมายเลขกล้อง USB อาจสลับกันได้
ไม่รู้ว่าหมายเลข 0, 1, 2 คือตัวไหน

วิธีใช้ (รันจาก root ของโปรเจ็ค):
    python uniform_pipeline/list_cameras.py

โปรแกรมจะลองเปิดกล้องหมายเลข 0-5 บันทึกภาพจากแต่ละตัวไว้ที่ camera_check/camera_<เลข>.jpg
เปิดดูภาพ แล้วเอาหมายเลขไปใส่ CAMERA_INDEX / SHOES_CAMERA_INDEX ใน config.py
"""

import cv2

from zone_cropper import write_image

try:        # ซ่อนข้อความสีแดงของ OpenCV ตอนลองหมายเลขที่ไม่มีกล้อง (ไม่ได้เป็นปัญหาอะไร)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

MAX_INDEX = 6          # ลองหมายเลข 0 ถึง 5
OUTPUT_FOLDER = "camera_check"


def probe(index):
    """ลองเปิดกล้องหมายเลขนี้ คืน (ขนาดภาพ, ภาพ) หรือ None ถ้าไม่มี/เปิดไม่ได้"""
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return None
        for _ in range(5):               # อ่านทิ้งสองสามภาพ ให้กล้องปรับแสงก่อน
            ok, frame = cap.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        return (width, height), frame
    finally:
        cap.release()


def main():
    found = []
    for index in range(MAX_INDEX):
        result = probe(index)
        if result is None:
            continue
        (width, height), frame = result
        write_image(f"{OUTPUT_FOLDER}/camera_{index}.jpg", frame)
        print(f"  กล้องหมายเลข {index}: เปิดได้ ขนาด {width}x{height}  -> {OUTPUT_FOLDER}/camera_{index}.jpg")
        found.append(index)

    if not found:
        print("ไม่พบกล้องเลย ตรวจสอบสาย USB และว่ามีโปรแกรมอื่นใช้กล้องอยู่หรือไม่ (เช่น Zoom, Teams)")
    else:
        print(f"\nพบกล้อง {len(found)} ตัว: หมายเลข {found}")
        print("เปิดภาพใน camera_check/ ดูว่าตัวไหนคือกล้องไหน แล้วแก้ config.py")


if __name__ == "__main__":
    main()