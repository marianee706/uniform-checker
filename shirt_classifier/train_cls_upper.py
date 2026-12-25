"""
เทรนโมเดลเสื้อ ผลอยู่ที่ runs/classify/upper_cls_new/ (ไม่ทับโมเดลที่ใช้อยู่)
รัน: python shirt_classifier/train_cls_upper.py
"""
from train_zone import train_zone

DATA_DIR = "data/upper_cls_v2"   # โฟลเดอร์ที่มี train/ val/ test/

if __name__ == "__main__":
    train_zone("upper", DATA_DIR)
