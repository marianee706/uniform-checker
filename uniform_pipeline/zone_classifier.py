"""
zone_classifier.py  —  ขั้นที่ 2: ให้โมเดล 4 ตัวทายว่าแต่ละโซน "ใส่อะไรอยู่"
=========================================================================

รับภาพที่ตัดแล้วจาก zone_cropper.py ส่งเข้าโมเดลของโซนนั้น ๆ
(โมเดลศีรษะดูเฉพาะภาพศีรษะ โมเดลเสื้อดูเฉพาะภาพเสื้อ ...)
แล้วตัดสินด้วยกติกาง่าย ๆ ใน config.py:

    ผ่าน  =  โมเดลทายเป็นคลาสที่ยอมรับ (ACCEPTED)  และ  มั่นใจพอ (MIN_CONF)
    ไม่ผ่าน = ทายเป็น other_*  หรือ  มั่นใจไม่พอ  หรือ  มองไม่เห็นโซนนั้น
"""

import os
from dataclasses import dataclass

import config
from zone_cropper import ZoneCrop


@dataclass
class ZoneVerdict:
    """คำตัดสินของ 1 โซน"""
    zone: str
    passed: bool
    label: str = "-"          # ชื่อคลาสที่โมเดลทาย เช่น "white_long"
    confidence: float = 0.0   # ความมั่นใจ 0-1
    reason: str = ""          # ถ้าไม่ผ่าน: เหตุผลภาษาไทย
    box: tuple = None         # ตำแหน่งบนภาพเต็ม (ไว้วาดกรอบ)

    @property
    def label_thai(self):
        """ชื่อภาษาไทยของคลาสที่ทายได้ (ถ้าไม่อยู่ในรายการที่ยอมรับ คืน '-')"""
        return config.ACCEPTED[self.zone].get(self.label, "-")


def decide(zone, label, confidence):
    """
    กติกาตัดสินผ่าน/ไม่ผ่านของ 1 โซน (แยกเป็นฟังก์ชันเล็ก ๆ ให้อ่านและทดสอบง่าย)
    คืนค่า (ผ่านไหม, เหตุผลถ้าไม่ผ่าน)
    """
    if label not in config.ACCEPTED[zone]:
        return False, "ไม่ตรงกับชุดที่กำหนด"
    if confidence < config.MIN_CONF[zone]:
        return False, f"ไม่แน่ใจ (มั่นใจเพียง {confidence:.0%})"
    return True, ""


def _make_yolo_cls_fn(zone, weights):
    """
    สร้าง "ฟังก์ชันทาย" จากโมเดล YOLOv8-cls ที่เทรนไว้
    ฟังก์ชันที่ได้: รับภาพ -> คืน (ชื่อคลาส, ความมั่นใจ)
    """
    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"ไม่พบโมเดลโซน '{zone}' ที่ {weights}\n"
            f"ต้องเทรนก่อน:  python train_cls_{zone}.py\n"
            f"หรือแก้ path ใน config.py (CLASSIFIER_WEIGHTS)"
        )
    from ultralytics import YOLO
    model = YOLO(weights)

    def predict(image):
        result = model(image, verbose=False)[0]
        # ใช้ "ชื่อคลาส" จากโมเดลโดยตรง ไม่เดาจากเลขลำดับ (กันลำดับคลาสไม่ตรง)
        return result.names[result.probs.top1], float(result.probs.top1conf)

    return predict


class ZoneClassifiers:
    """โมเดลทายชุดของทั้ง 4 โซน"""

    def __init__(self, predictors=None):
        # predictors: dict {ชื่อโซน: ฟังก์ชันทาย}
        # ปกติไม่ต้องใส่ (โหลดโมเดลจริงตาม config) ใส่เองได้ตอนเขียนเทสต์
        # โหลดเฉพาะโมเดลของโซนที่ต้องตรวจรอบนี้ (config.ZONES)
        if predictors is None:
            predictors = {zone: _make_yolo_cls_fn(zone, config.CLASSIFIER_WEIGHTS[zone])
                          for zone in config.ZONES}
        self.predictors = predictors

    def judge(self, crop: ZoneCrop) -> ZoneVerdict:
        """รับภาพที่ตัดแล้วของ 1 โซน -> คืนคำตัดสิน"""
        # มองไม่เห็นโซนนี้ -> ไม่ผ่านทันที (ไม่เสียเวลาเรียกโมเดล ไม่เดาเอา)
        if not crop.visible:
            return ZoneVerdict(zone=crop.zone, passed=False, reason=crop.reason)

        label, confidence = self.predictors[crop.zone](crop.image)
        passed, reason = decide(crop.zone, label, confidence)
        return ZoneVerdict(zone=crop.zone, passed=passed, label=label,
                           confidence=confidence, reason=reason, box=crop.box)
