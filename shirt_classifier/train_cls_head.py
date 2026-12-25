"""
เทรนโมเดลศีรษะ ผลอยู่ที่ runs/classify/head_cls_new/ (ไม่ทับโมเดลที่ใช้อยู่)
รัน: python shirt_classifier/train_cls_head.py
"""
from train_zone import train_zone

DATA_DIR = "data/head_cls_v3"   # โฟลเดอร์ที่มี train/ val/ test/

if __name__ == "__main__":
    train_zone("head", DATA_DIR)
