"""
pipeline.py  —  ประกอบทุกขั้นตอนเข้าด้วยกัน
===========================================

    ภาพจากกล้อง
        │
        ▼
    [ขั้น 1] ZoneCropper      หาตำแหน่งคน -> ตัดภาพ 4 โซน        (zone_cropper.py)
        │
        ▼
    [ขั้น 2] ZoneClassifiers  โมเดล 4 ตัวทายว่าแต่ละโซนใส่อะไร    (zone_classifier.py)
        │
        ▼
    [ตัวนิ่ง] Smoother        โหวตเสียงข้างมากจากหลายเฟรม         (ในไฟล์นี้)
        │
        ▼
    [ขั้น 3] make_report      สรุป PASS / FAIL                    (rule_engine.py)
        │
        ▼
    Report  ->  ส่งต่อให้ display.py วาดบนจอ

ใช้งาน:   pipeline = UniformPipeline()
           report = pipeline.check(frame, shoes_frame)   # shoes_frame ใส่เฉพาะโหมด 2 กล้อง
           print(report.status)                  # "PASS" / "FAIL" / "NO_PERSON"
"""

from collections import Counter, deque

import config
from rule_engine import make_report
from zone_classifier import ZoneClassifiers
from zone_cropper import ZoneCropper


class Smoother:
    """
    ทำให้ผลนิ่ง: ผลของแต่ละโซนใช้ "เสียงข้างมาก" จาก n เฟรมล่าสุด

    กล้องส่งภาพมาวินาทีละ 15-30 ภาพ แต่ละภาพมีแสง/ท่าทางต่างกันเล็กน้อย
    ถ้าตัดสินทีละภาพ ผลอาจสลับ ผ่าน/ไม่ผ่าน ไปมาจนจอกะพริบ
    ตัวอย่าง (n=5): เฟรมล่าสุดผ่าน, ไม่ผ่าน, ผ่าน, ผ่าน, ไม่ผ่าน -> ผ่าน 3 ใน 5 = ผ่าน

    กติกาเสมอกัน: ต้องผ่าน "เกินครึ่ง" ถึงนับว่าผ่าน (ถ้าเสมอ ถือว่าไม่ผ่าน = ปลอดภัยไว้ก่อน)
    """

    def __init__(self, n):
        self.history = {zone: deque(maxlen=n) for zone in config.ZONES}

    def reset(self):
        """ล้างความจำ (เรียกตอนไม่มีคนในภาพ เพื่อให้คนต่อไปเริ่มนับใหม่)"""
        for zone_history in self.history.values():
            zone_history.clear()

    def update(self, verdicts):
        """รับคำตัดสินของเฟรมนี้ -> คืนคำตัดสินที่ผ่านการโหวตแล้ว"""
        smoothed = {}
        for zone, verdict in verdicts.items():
            zone_history = self.history[zone]
            zone_history.append(verdict)

            passed_count = sum(1 for v in zone_history if v.passed)
            majority_passed = passed_count * 2 > len(zone_history)

            # ในกลุ่มที่ตรงกับผลโหวต ใช้คลาสที่เจอบ่อยสุด แล้วหยิบอันล่าสุดของคลาสนั้น
            # (กฎคู่กันดูชื่อคลาสด้วย ถ้าทายพลาดเฟรมเดียวผลจะได้ไม่แกว่ง)
            matched = [v for v in reversed(zone_history) if v.passed == majority_passed]
            top_label = Counter(v.label for v in matched).most_common(1)[0][0]
            smoothed[zone] = next(v for v in matched if v.label == top_label)
        return smoothed


class UniformPipeline:
    """ตรวจเครื่องแต่งกาย: รับภาพ -> คืนผลรวม (Report)"""

    def __init__(self, cropper=None, classifiers=None, smooth_frames=None):
        # ปกติไม่ต้องใส่อะไรเลย (ใช้โมเดลจริงตาม config.py)
        # ใส่เองได้ตอนเขียนเทสต์ เพื่อใช้ของจำลองแทนโมเดลจริง
        self.cropper = cropper or ZoneCropper()
        self.classifiers = classifiers or ZoneClassifiers()

        n = config.SMOOTH_FRAMES if smooth_frames is None else smooth_frames
        self.smoother = Smoother(n) if n > 1 else None

        self.last_crops = {}      # เก็บภาพที่ตัดล่าสุด ไว้ให้ main.py บันทึกดูตอน debug

    def check(self, frame, shoes_frame=None):
        """
        frame       : ภาพจากกล้องหลัก
        shoes_frame : ภาพจากกล้องรองเท้า (ใช้เฉพาะโหมด 2 กล้อง; โหมดกล้องเดียวจะไม่สนใจ)
        """
        # ขั้น 1: ตัดภาพโซน (โหมดกล้องเดียว = 4 โซน / โหมด 2 กล้อง = ศีรษะ เสื้อ กางเกง)
        person_found, crops = self.cropper.crop(frame)

        # โหมด 2 กล้อง: โซนรองเท้าตัดจากภาพกล้องตัวที่ 2
        # (ไม่มีภาพ -> ได้โซนที่ "มองไม่เห็น" -> FAIL โดยไม่เรียกโมเดล)
        if person_found and config.TWO_CAMERA_MODE and "shoes" in config.ZONES:
            crops["shoes"] = self.cropper.crop_shoes(shoes_frame)
        self.last_crops = crops

        if not person_found:
            if self.smoother:
                self.smoother.reset()
            return make_report(person_found=False, verdicts={})

        # ขั้น 2: ให้โมเดลแต่ละโซนตัดสิน
        verdicts = {zone: self.classifiers.judge(crops[zone])
                    for zone in config.ZONES}

        # ทำให้นิ่ง (โหวตจากหลายเฟรม)
        if self.smoother:
            verdicts = self.smoother.update(verdicts)

        # ขั้น 3: สรุปผลรวม
        return make_report(person_found=True, verdicts=verdicts)
