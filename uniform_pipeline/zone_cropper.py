"""
zone_cropper.py  —  ขั้นที่ 1: หา "4 โซน" บนร่างกาย แล้วตัดภาพ
================================================================

ปัญหา: โมเดลจำแนกชุด (classifier) ของเราดูได้ทีละ "ภาพเล็ก ๆ ของชิ้นเดียว"
        ไม่ใช่ภาพเต็มตัว เช่น โมเดลเสื้อต้องเห็นเฉพาะช่วงเสื้อ
        ดังนั้นต้องมีขั้นตอน "ตัดภาพ" ก่อน

วิธีทำ:  ใช้โมเดล Pose (YOLOv8-pose) หาจุดสำคัญบนร่างกาย 17 จุด
         (ไหล่ สะโพก เข่า ข้อเท้า ...) แล้วคำนวณว่าแต่ละโซนอยู่ตรงไหน

              ● ← จุดไหล่ 2 จุด   → โซน ศีรษะ  (เหนือไหล่ขึ้นไป)
             /|\\                  → โซน เสื้อ   (ไหล่ ถึง สะโพก)
              ● ← จุดสะโพก 2 จุด  → โซน กางเกง (สะโพก ถึง ข้อเท้า)
             / \\
              ● ← จุดข้อเท้า 2 จุด → โซน รองเท้า (รอบข้อเท้า ถึง ปลายเท้า)

ข้อดีที่ซื่อสัตย์: ถ้าจุดไหนมองไม่เห็น (เช่น ขาไม่อยู่ในภาพ)
         ระบบจะบอกว่า "มองไม่เห็นโซนนี้" แทนที่จะเดาเอา
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config

# หมายเลขจุดสำคัญของโมเดล Pose (มาตรฐาน COCO มีทั้งหมด 17 จุด)
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# ข้อความเมื่อโซนนั้นมองไม่เห็น (จะแสดงบนจอให้ผู้ใช้รู้ว่าต้องแก้อะไร)
NOT_SEEN = {
    "head":  "มองไม่เห็นไหล่",
    "upper": "มองไม่เห็นไหล่หรือสะโพก",
    "lower": "มองไม่เห็นสะโพกหรือข้อเท้า",
    "shoes": "มองไม่เห็นข้อเท้า",
}
NOT_SEEN_LOWER_KNEES = "มองไม่เห็นสะโพกหรือเข่า"          # โหมดที่ไม่ต้องเห็นข้อเท้า
NO_SHOES_FRAME = "ไม่ได้รับภาพจากกล้องรองเท้า"
SHOES_ROI_TOO_SMALL = "พื้นที่ตรวจรองเท้าเล็กเกินไป (เช็ค SHOES_ROI ใน config.py)"


def not_seen_reason(zone):
    """ข้อความ 'มองไม่เห็น' ของโซนนั้น (อ่านค่า config ตอนเรียก จึงเปลี่ยนโหมดได้)"""
    if zone == "lower" and config.LOWER_FROM_KNEES:
        return NOT_SEEN_LOWER_KNEES
    return NOT_SEEN[zone]


def body_zones():
    """โซนที่ 'กล้องตัวหลัก' ต้องตัดด้วย Pose
    โหมดกล้องตัวเดียว = ทั้ง 4 โซน / โหมด 2 กล้อง = ไม่รวมรองเท้า (กล้อง 2 ดูแล)"""
    return [zone for zone in config.ZONES if config.camera_of(zone) == 0]


@dataclass
class ZoneCrop:
    """ผลการตัดภาพของ 1 โซน"""
    zone: str               # "head" | "upper" | "lower" | "shoes"
    visible: bool           # มองเห็นโซนนี้ไหม
    box: tuple = None       # (x1, y1, x2, y2) ตำแหน่งบนภาพเต็ม (ถ้ามองเห็น)
    image: object = None    # ภาพที่ตัดแล้ว (ถ้ามองเห็น)
    reason: str = ""        # ถ้ามองไม่เห็น: เหตุผลภาษาไทย


# ════════════════════════════════════════════════════════════
#  ส่วนคำนวณ: จากจุดบนร่างกาย -> กรอบของแต่ละโซน
#  (ฟังก์ชันนี้ไม่เรียกโมเดลเลย ทดสอบได้ง่าย อ่านตรง ๆ ได้)
# ════════════════════════════════════════════════════════════

def clip_box(box, img_w, img_h):
    """ตัดกรอบไม่ให้ล้นขอบภาพ และเช็คว่าไม่เล็กเกินไป (เล็กเกิน = คืน None)"""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))
    if (x2 - x1) < config.MIN_ZONE_SIZE or (y2 - y1) < config.MIN_ZONE_SIZE:
        return None
    return (x1, y1, x2, y2)


def compute_zone_boxes(person_box, kpts, img_w, img_h, zones=None):
    """
    person_box : (x1, y1, x2, y2) กรอบรอบตัวคนทั้งคน
    kpts       : ตาราง 17 แถว แต่ละแถวคือ (x, y, ความมั่นใจ)
    zones      : รายชื่อโซนที่ต้องการ (ไม่ใส่ = ทั้ง 4 โซน)
    คืนค่า     : {"head": (กรอบ หรือ None, เหตุผล), "upper": ..., ...}
    """
    zones = list(config.ZONES) if zones is None else zones
    px1, py1, px2, py2 = person_box
    person_h = py2 - py1

    def point(index):
        """คืน (x, y) ของจุดนั้น ถ้า 'เห็นชัด' ไม่งั้นคืน None"""
        x, y, conf = kpts[index]
        if conf >= config.KEYPOINT_CONF:
            return (float(x), float(y))
        return None

    def seen(*points):
        """จุดที่ต้องการ 'เห็นครบทุกจุด' หรือเปล่า"""
        return all(p is not None for p in points)

    l_sh, r_sh = point(L_SHOULDER), point(R_SHOULDER)
    l_hip, r_hip = point(L_HIP), point(R_HIP)
    l_knee, r_knee = point(L_KNEE), point(R_KNEE)
    l_ank, r_ank = point(L_ANKLE), point(R_ANKLE)

    raw = {zone: None for zone in config.ZONES}   # กรอบดิบ (ยังไม่ตัดขอบภาพ)

    # ── ศีรษะ: อยู่เหนือไหล่ ──────────────────────────────────
    # กว้าง ~ 0.9 เท่าของความกว้างไหล่ (เผื่อฮิญาบ), สูงจากหัวคน ลงมาถึงใต้ไหล่นิดหน่อย
    # ใช้ไหล่อย่างเดียว ไม่ใช้จมูก/ตา เพื่อให้ใช้ได้ทั้งตอนหันหน้าและหันหลัง
    if seen(l_sh, r_sh):
        shoulder_w = abs(l_sh[0] - r_sh[0])
        center_x = (l_sh[0] + r_sh[0]) / 2
        shoulder_y = (l_sh[1] + r_sh[1]) / 2
        raw["head"] = (center_x - 0.45 * shoulder_w, py1,
                       center_x + 0.45 * shoulder_w, shoulder_y + 0.15 * shoulder_w)

    # ── เสื้อ: จากไหล่ ลงมาถึงสะโพก ───────────────────────────
    # ความกว้างรวมข้อศอก/ข้อมือด้วย (ถ้าเห็น) เพื่อให้เห็น "ความยาวแขนเสื้อ"
    if seen(l_sh, r_sh, l_hip, r_hip):
        shoulder_w = abs(l_sh[0] - r_sh[0])
        shoulder_y = (l_sh[1] + r_sh[1]) / 2
        hip_y = (l_hip[1] + r_hip[1]) / 2
        xs = [l_sh[0], r_sh[0], l_hip[0], r_hip[0]]
        for arm_point in (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST):
            p = point(arm_point)
            if p is not None:
                xs.append(p[0])
        margin = 0.15 * shoulder_w
        raw["upper"] = (min(xs) - margin, shoulder_y - 0.10 * shoulder_w,
                        max(xs) + margin, hip_y)

    # ── กางเกง/กระโปรง: จากสะโพก ลงมาถึงข้อเท้า ────────────────
    # ถ้ากล้องไม่เห็นข้อเท้า (เช่น โหมด 2 กล้อง) และเปิด LOWER_FROM_KNEES ไว้
    # จะตัดแค่ถึงเข่า (เลยเข่าลงมานิดหน่อย เผื่อชายกระโปรง/ขากางเกง)
    if seen(l_hip, r_hip):
        hip_y = (l_hip[1] + r_hip[1]) / 2
        bottom_y, end_points = None, []
        if seen(l_ank, r_ank):
            bottom_y = (l_ank[1] + r_ank[1]) / 2
            end_points = [l_ank, r_ank]
        elif config.LOWER_FROM_KNEES and seen(l_knee, r_knee):
            knee_y = (l_knee[1] + r_knee[1]) / 2
            bottom_y = knee_y + 0.25 * (knee_y - hip_y)
            end_points = [l_knee, r_knee]

        if bottom_y is not None and bottom_y > hip_y:
            leg_len = bottom_y - hip_y              # ความยาวช่วงขาที่เห็น (พิกเซล)
            xs = [l_hip[0], r_hip[0]] + [p[0] for p in end_points]
            for knee in (l_knee, r_knee):
                if knee is not None:
                    xs.append(knee[0])
            margin = 0.15 * leg_len                 # เผื่อความกว้างของกระโปรง/ขากางเกง
            raw["lower"] = (min(xs) - margin, hip_y - 0.08 * leg_len,
                            max(xs) + margin, bottom_y)

    # ── รองเท้า: รอบข้อเท้า ลงไปถึงปลายเท้า ───────────────────
    # ใช้ "ขอบล่างของกรอบตัวคน" เป็นปลายเท้า เพราะกรอบคนครอบถึงเท้าอยู่แล้ว
    if seen(l_ank, r_ank):
        margin = 0.06 * person_h
        top = min(l_ank[1], r_ank[1]) - margin
        bottom = max(py2, max(l_ank[1], r_ank[1]) + margin)
        raw["shoes"] = (min(l_ank[0], r_ank[0]) - margin, top,
                        max(l_ank[0], r_ank[0]) + margin, bottom)

    # ── ตัดขอบภาพ และสรุปผลทุกโซน ─────────────────────────────
    result = {}
    for zone in zones:
        box = clip_box(raw[zone], img_w, img_h) if raw[zone] is not None else None
        result[zone] = (box, "") if box is not None else (None, not_seen_reason(zone))
    return result


# ════════════════════════════════════════════════════════════
#  ส่วนเรียกโมเดล Pose จริง
# ════════════════════════════════════════════════════════════

def _make_yolo_pose_fn(weights):
    """
    สร้าง "ฟังก์ชันหาคน" จากโมเดล YOLOv8-pose
    ฟังก์ชันที่ได้: รับภาพ -> คืน (กรอบคน, จุดบนร่างกาย 17 จุด) หรือ None ถ้าไม่เจอคน
    ถ้ามีหลายคน จะเลือกคนที่ตัวใหญ่ที่สุด (คือคนที่ยืนใกล้กล้องที่สุด)
    """
    from ultralytics import YOLO      # import ตรงนี้ เพื่อให้ไฟล์อื่นทดสอบได้โดยไม่ต้องมี ultralytics
    model = YOLO(weights)

    def pose_fn(frame):
        result = model(frame, conf=config.POSE_CONF, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        biggest = int(areas.argmax())
        kpts = result.keypoints.data[biggest].cpu().numpy()    # รูปร่าง (17, 3)
        return tuple(boxes[biggest].tolist()), kpts

    return pose_fn


class ZoneCropper:
    """รับภาพเต็ม -> คืนภาพที่ตัดแล้วของแต่ละโซน"""

    def __init__(self, pose_fn=None):
        # pose_fn ปกติไม่ต้องใส่ (ใช้โมเดลจริง) ใส่เองได้ตอนเขียนเทสต์
        self.pose_fn = pose_fn or _make_yolo_pose_fn(config.POSE_WEIGHTS)

    def crop(self, frame):
        """
        ตัดภาพโซนของ "กล้องหลัก" ด้วย Pose
        คืนค่า (เจอคนไหม, {ชื่อโซน: ZoneCrop})  ถ้าไม่เจอคนเลย จะคืน (False, {})
        (โหมดกล้องตัวเดียว = ครบ 4 โซน / โหมด 2 กล้อง = ศีรษะ เสื้อ กางเกง เท่านั้น)
        """
        found = self.pose_fn(frame)
        if found is None:
            return False, {}

        person_box, kpts = found
        img_h, img_w = frame.shape[:2]
        zones = body_zones()
        boxes = compute_zone_boxes(person_box, kpts, img_w, img_h, zones)

        crops = {}
        for zone in zones:
            box, reason = boxes[zone]
            if box is None:
                crops[zone] = ZoneCrop(zone=zone, visible=False, reason=reason)
            else:
                x1, y1, x2, y2 = box
                crops[zone] = ZoneCrop(zone=zone, visible=True, box=box,
                                       image=frame[y1:y2, x1:x2])
        return True, crops

    def crop_shoes(self, shoes_frame):
        """
        โหมด 2 กล้อง: ตัดภาพรองเท้าจาก "กล้องตัวที่ 2" ตามพื้นที่ SHOES_ROI ใน config.py
        ไม่ใช้ Pose (กล้องนี้เห็นแค่เท้า หาไหล่/สะโพกไม่ได้) จึงต้องตั้งกล้องให้เล็งที่
        จุดยืนเท้าเสมอ แล้วใช้พื้นที่คงที่ในภาพแทน
        """
        if shoes_frame is None:
            return ZoneCrop(zone="shoes", visible=False, reason=NO_SHOES_FRAME)

        img_h, img_w = shoes_frame.shape[:2]
        left, top, right, bottom = config.SHOES_ROI
        box = clip_box((left * img_w, top * img_h, right * img_w, bottom * img_h),
                       img_w, img_h)
        if box is None:
            return ZoneCrop(zone="shoes", visible=False, reason=SHOES_ROI_TOO_SMALL)

        x1, y1, x2, y2 = box
        return ZoneCrop(zone="shoes", visible=True, box=box,
                        image=shoes_frame[y1:y2, x1:x2])


# ════════════════════════════════════════════════════════════
#  เครื่องมืออ่าน/เขียนภาพ + บันทึกภาพที่ตัดแล้ว
# ════════════════════════════════════════════════════════════

def read_image(path):
    """อ่านภาพ (ใช้ได้แม้ path มีภาษาไทย ซึ่ง cv2.imread ตรง ๆ บน Windows อ่านไม่ได้)"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)     # อ่านไม่ได้ -> None


def write_image(path, image):
    """เขียนภาพ (ใช้ได้แม้ path มีภาษาไทย)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".jpg", image)
    if ok:
        buffer.tofile(str(path))
    return ok


def save_crops(crops, name, folder_template):
    """
    บันทึกภาพที่ตัดแล้วของทุกโซนที่มองเห็น เช่น
      save_crops(crops, "student01", "debug_crops/{zone}")
      -> debug_crops/head/student01.jpg, debug_crops/upper/student01.jpg, ...
    คืนค่าจำนวนไฟล์ที่บันทึก
    """
    saved = 0
    for zone, crop in crops.items():
        if crop.visible:
            folder = Path(folder_template.format(zone=zone))
            if write_image(folder / f"{name}.jpg", crop.image):
                saved += 1
    return saved