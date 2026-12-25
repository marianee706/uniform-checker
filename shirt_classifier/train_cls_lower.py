"""
เทรนโมเดลส่วนล่าง ผลอยู่ที่ runs/classify/lower_cls_new/ (ไม่ทับโมเดลที่ใช้อยู่)
รัน: python shirt_classifier/train_cls_lower.py
"""
from train_zone import train_zone

DATA_DIR = "data/lower_cls_v5"   # โฟลเดอร์ที่มี train/ val/ test/

if __name__ == "__main__":
    train_zone("lower", DATA_DIR)
