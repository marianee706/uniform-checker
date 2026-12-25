"""
make_training_crops.py  —  เตรียมข้อมูลเทรนจาก "รูปเต็มตัว"
===========================================================

ทำไมต้องมี:
    โมเดลจำแนกชุดจะแม่นก็ต่อเมื่อ "ภาพที่ใช้เทรน" หน้าตาเหมือน "ภาพที่ระบบตัดให้ตอนใช้งานจริง"
    ถ้าเทรนด้วยภาพที่ตัดมือคนละสัดส่วนกับที่ระบบตัดเอง ผลจะเพี้ยน
    เครื่องมือนี้ใช้ ZoneCropper ตัวเดียวกับตอนรันจริง จึงรับประกันว่าตรงกัน

วิธีใช้:
    1) ถ่ายรูปนักศึกษา "เต็มตัว หัวจรดเท้า" เก็บไว้ในโฟลเดอร์เดียว เช่น data/fullbody_photos/
    2) รัน (จาก root ของโปรเจ็ค):
           python uniform_pipeline/make_training_crops.py data/fullbody_photos
    3) ได้ภาพตัดแล้วอยู่ที่ data/<โซน>_raw/_unsorted/ เช่น
           data/upper_raw/_unsorted/IMG_001_upper.jpg
    4) ย้ายภาพแต่ละใบด้วยมือ ไปใส่โฟลเดอร์คลาสที่ถูกต้อง เช่น
           data/upper_raw/_unsorted/IMG_001_upper.jpg  ->  data/upper_raw/white_long/
       (โฟลเดอร์ _unsorted จะถูกข้ามตอนรัน split_dataset_*.py)
    5) รัน split_dataset_*.py และ train_cls_*.py ตามปกติ

หมายเหตุ: โซนที่มองไม่เห็นในรูปนั้น (เช่น ขาไม่อยู่ในรูป) จะไม่ถูกบันทึก

โหมด 2 กล้อง:
    - รูปจากกล้อง 1 (ศีรษะ-กางเกง):  python uniform_pipeline/make_training_crops.py <โฟลเดอร์>
      (ได้ศีรษะ / เสื้อ / กางเกง ตามปกติ)
    - รูปจากกล้อง 2 (รองเท้า):       python uniform_pipeline/make_training_crops.py <โฟลเดอร์> --shoes-camera
      (ตัดตามพื้นที่ SHOES_ROI ใน config.py แล้วบันทึกเป็นภาพรองเท้า ไม่ใช้ Pose)
"""

import sys
from pathlib import Path

from zone_cropper import ZoneCropper, read_image, save_crops

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OUTPUT_TEMPLATE = "data/{zone}_raw/_unsorted"     # ตรงกับ RAW_DIR ใน split_dataset_*.py


def process_image(path, cropper, shoes_camera=False):
    """ตัดภาพ 1 รูป คืนค่าจำนวนโซนที่บันทึกได้ (0 = ไม่เจอคน หรือไม่เห็นโซนไหนเลย)
    shoes_camera=True: รูปนี้มาจากกล้องรองเท้า -> ตัดตาม SHOES_ROI (ไม่ต้องมีคนในรูป)"""
    frame = read_image(path)
    if frame is None:
        print(f"  [ข้าม] อ่านไม่ได้: {path.name}")
        return 0

    if shoes_camera:
        crop = cropper.crop_shoes(frame)
        saved = save_crops({"shoes": crop}, path.stem, OUTPUT_TEMPLATE)
        print(f"  {path.name}: บันทึก {saved} โซน (รองเท้า)")
        return saved

    person_found, crops = cropper.crop(frame)
    if not person_found:
        print(f"  [ข้าม] ไม่เจอคนในรูป: {path.name}")
        return 0

    saved = save_crops(crops, path.stem, OUTPUT_TEMPLATE)
    missing = [zone for zone, crop in crops.items() if not crop.visible]
    note = f" (มองไม่เห็น: {', '.join(missing)})" if missing else ""
    print(f"  {path.name}: บันทึก {saved} โซน{note}")
    return saved


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    shoes_camera = "--shoes-camera" in sys.argv[1:]
    if len(args) != 1:
        sys.exit("วิธีใช้: python uniform_pipeline/make_training_crops.py <โฟลเดอร์รูป> [--shoes-camera]")

    folder = Path(args[0])
    if not folder.is_dir():
        sys.exit(f"ไม่พบโฟลเดอร์: {folder}")

    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f"ไม่พบไฟล์ภาพในโฟลเดอร์: {folder}")

    print(f"พบ {len(images)} รูป กำลังโหลดโมเดล Pose ...")
    cropper = ZoneCropper()

    total = sum(process_image(path, cropper, shoes_camera) for path in images)
    print(f"\nเสร็จแล้ว: บันทึกภาพที่ตัดทั้งหมด {total} ภาพ")
    print("ขั้นต่อไป: ย้ายภาพใน data/<โซน>_raw/_unsorted/ ไปใส่โฟลเดอร์คลาสที่ถูกต้อง")


if __name__ == "__main__":
    main()