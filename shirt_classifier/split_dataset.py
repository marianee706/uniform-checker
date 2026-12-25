"""
แบ่งภาพจาก data/shirt_raw/<class>/ ไปเป็น data/shirt_cls/{train,val,test}/<class>/
แบ่งแบบ "ตามลำดับชื่อไฟล์" (ไม่สุ่ม) เพราะภาพที่ถ่ายต่อกันมักเกือบเหมือนกัน
ถ้าสุ่ม ภาพซ้ำจะหลุดไปอยู่ทั้ง train และ test ทำให้ผลดูดีเกินจริง

รันจาก root ของโปรเจ็ค:  python shirt_classifier/split_dataset.py
"""
import os
import shutil
import stat
import sys
import time
from pathlib import Path

RAW_DIR = Path("data/shirt_raw")   # แยกจาก data เดิมของโปรเจ็ค
OUT_DIR = Path("data/shirt_cls")
CLASSES = ["white_long", "white_short", "shop_long", "shop_short","skirt","shoes","pants",
           "other"]   # other = เสื้อที่ไม่ใช่ 4 แบบข้างต้น + ภาพที่ไม่มีเสื้อ
RATIO = {"train": 0.5, "val": 0.25, "test": 0.25}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}   # ไม่รับ .heic เพราะ OpenCV อ่านไม่ได้


def _on_rm_error(func, path, err):
    """ถ้าลบไม่ได้เพราะไฟล์เป็น read-only ให้ปลดสถานะแล้วลองใหม่"""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def clean_output_dir():
    """ลบโฟลเดอร์ผลลัพธ์เดิม ลองซ้ำได้ 3 ครั้ง เผื่อ Windows ยังล็อกไฟล์ค้างอยู่"""
    if not OUT_DIR.exists():
        return

    for attempt in range(3):
        try:
            # Python 3.12 ขึ้นไปเปลี่ยนชื่อพารามิเตอร์จาก onerror เป็น onexc
            if sys.version_info >= (3, 12):
                shutil.rmtree(OUT_DIR, onexc=_on_rm_error)
            else:
                shutil.rmtree(OUT_DIR, onerror=_on_rm_error)
        except OSError:
            pass
        if not OUT_DIR.exists():
            return
        print(f"ลบ {OUT_DIR} ไม่สำเร็จ กำลังลองใหม่ ({attempt + 1}/3) ...")
        time.sleep(1.5)

    sys.exit(
        f"\n[ผิดพลาด] ลบโฟลเดอร์ {OUT_DIR} ไม่ได้\n"
        "สาเหตุที่พบบ่อย: เปิดรูปในโฟลเดอร์นี้ค้างไว้ใน VS Code หรือ File Explorer\n"
        "วิธีแก้: ปิดไฟล์/หน้าต่างที่เปิดค้าง แล้วรันใหม่\n"
        f"หรือลบด้วยมือ:  rmdir /s /q {OUT_DIR}\n"
    )


def split_class(cls: str) -> bool:
    src = RAW_DIR / cls
    if not src.exists():
        print(f"[ข้าม] ไม่พบโฟลเดอร์ {src}")
        return False

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    skipped = [p.name for p in src.iterdir()
               if p.is_file() and p.suffix.lower() not in EXTS]
    n = len(files)

    if n == 0:
        print(f"[ข้าม] {cls} ไม่มีไฟล์ภาพที่ใช้ได้")
        if skipped:
            print(f"        มีไฟล์ที่ไม่รองรับ {len(skipped)} ไฟล์ เช่น {skipped[0]}")
        return False
    if n < 10:
        print(f"[เตือน] {cls} มีแค่ {n} ภาพ น้อยเกินไปสำหรับการเทรน")

    n_train = int(n * RATIO["train"])
    n_val = int(n * RATIO["val"])
    splits = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }

    for split, items in splits.items():
        dst = OUT_DIR / split / cls
        dst.mkdir(parents=True, exist_ok=True)
        for f in items:
            shutil.copy2(f, dst / f.name)

    print(f"{cls:12s} total={n:4d}  train={len(splits['train']):3d}  "
          f"val={len(splits['val']):3d}  test={len(splits['test']):3d}")
    if skipped:
        print(f"{'':12s} ข้ามไฟล์ที่ไม่ใช่ภาพ/เป็น .heic จำนวน {len(skipped)} ไฟล์")
    return True


def main():
    if not RAW_DIR.exists():
        sys.exit(
            f"[ผิดพลาด] ไม่พบ {RAW_DIR}\n"
            "ต้องรันคำสั่งนี้จาก root ของโปรเจ็ค เช่น\n"
            "    python shirt_classifier\\split_dataset.py\n"
        )

    clean_output_dir()

    ok = sum(split_class(cls) for cls in CLASSES)
    print(f"\nเสร็จแล้ว: แบ่งข้อมูลสำเร็จ {ok}/{len(CLASSES)} class -> {OUT_DIR}")
    if ok < 2:
        print("ต้องมีอย่างน้อย 2 class ถึงจะเทรนได้")


if __name__ == "__main__":
    main()