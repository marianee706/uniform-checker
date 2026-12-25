"""
test_pipeline.py  —  ทดสอบระบบโดยไม่ต้องมีกล้อง และไม่ต้องมีโมเดลจริง
=====================================================================

วิธีรัน:   python uniform_pipeline/test_pipeline.py

ใช้ของจำลองแทนโมเดลจริง (โมเดลจริงช้าและต้องมีไฟล์) ให้ตอบตามที่กำหนดไว้
        เช่น ทำเป็นว่า Pose เจอคนยืนอยู่, ทำเป็นว่าโมเดลเสื้อทายว่า white_long
        แล้วดูว่าส่วนอื่น ๆ ของระบบ (ตัดภาพ, ตัดสินผล, วาดจอ) ตอบสนองถูกต้องไหม

ถ้าผ่านทุกข้อ แปลว่า "ตรรกะของระบบถูกต้อง" ส่วนความแม่นยำของโมเดลจริง
ต้องทดสอบกับกล้องจริง/ภาพจริงอีกที (python uniform_pipeline/main.py)
"""

import contextlib
import copy
import glob
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

import config
from display import ReportDrawer, find_thai_font
from make_training_crops import process_image
from pipeline import Smoother, UniformPipeline
from rule_engine import Report, make_report
from zone_classifier import ZoneClassifiers, ZoneVerdict, decide
# เทสต์ทุกข้อเริ่มจาก "โหมดกล้องเดียว" เสมอ ไม่ว่าจะตั้ง config.py ไว้แบบไหน
# (เทสต์โหมด 2 กล้องจะเปิดเองชั่วคราวด้วย two_camera_mode())
config.SHOES_CAMERA_INDEX = None
config.TWO_CAMERA_MODE = False
config.LOWER_FROM_KNEES = False

from zone_cropper import (ZoneCropper, compute_zone_boxes, read_image, save_crops,
                          write_image)


# ════════════════════════════════════════════════════════════
#  ของจำลองที่ใช้ในการทดสอบ
# ════════════════════════════════════════════════════════════

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)       # ภาพดำขนาด 640x480


def standing_person(hidden=()):
    """
    จำลอง "คนยืนเต็มตัว" ในภาพ 640x480
    hidden = หมายเลขจุดที่อยากให้ 'มองไม่เห็น' (เช่น (15, 16) = ข้อเท้าทั้งสองข้าง)
    คืนค่า (กรอบคน, จุดบนร่างกาย 17 จุด) เหมือนที่โมเดล Pose จริงจะคืน
    """
    points = {
        5: (270, 130), 6: (370, 130),       # ไหล่ซ้าย-ขวา
        7: (255, 200), 8: (385, 200),       # ข้อศอก
        9: (250, 260), 10: (390, 260),      # ข้อมือ
        11: (290, 270), 12: (350, 270),     # สะโพก
        13: (290, 360), 14: (350, 360),     # เข่า
        15: (290, 440), 16: (350, 440),     # ข้อเท้า
    }
    keypoints = np.zeros((17, 3), dtype=float)
    for index, (x, y) in points.items():
        keypoints[index] = (x, y, 0.1 if index in hidden else 0.9)
    return (230, 20, 410, 470), keypoints


def fake_pose(hidden=()):
    """ทำฟังก์ชัน Pose ปลอมที่เจอคนยืนอยู่เสมอ"""
    return lambda frame: standing_person(hidden)


def no_person_pose(frame):
    """Pose ปลอมที่ไม่เจอใครเลย"""
    return None


def good_predictors(**overrides):
    """โมเดลจำลองที่ทายว่า 'แต่งถูกระเบียบทุกโซน' (เปลี่ยนบางโซนได้ผ่าน overrides)"""
    answers = {
        "head": ("hair", 0.95),
        "upper": ("white_long", 0.92),
        "lower": ("pants", 0.90),
        "shoes": ("shoes", 0.88),
    }
    answers.update(overrides)
    return {zone: (lambda image, a=answer: a) for zone, answer in answers.items()}


def make_pipeline(pose_fn, predictors, smooth_frames=1):
    return UniformPipeline(
        cropper=ZoneCropper(pose_fn=pose_fn),
        classifiers=ZoneClassifiers(predictors=predictors),
        smooth_frames=smooth_frames,
    )


class Skip(Exception):
    """ใช้ข้ามการทดสอบที่ทำไม่ได้ในเครื่องนี้"""


@contextlib.contextmanager
def two_camera_mode(roi=(0.0, 0.0, 1.0, 1.0)):
    """
    เปิดโหมด 2 กล้องชั่วคราวระหว่างบล็อก with แล้วคืนค่า config เดิมให้เสมอ
    (เทสต์แต่ละข้อจึงไม่กวนกัน)
    """
    saved = (config.SHOES_CAMERA_INDEX, config.TWO_CAMERA_MODE,
             config.LOWER_FROM_KNEES, config.SHOES_ROI)
    config.SHOES_CAMERA_INDEX = 1
    config.TWO_CAMERA_MODE = True
    config.LOWER_FROM_KNEES = True
    config.SHOES_ROI = roi
    try:
        yield
    finally:
        (config.SHOES_CAMERA_INDEX, config.TWO_CAMERA_MODE,
         config.LOWER_FROM_KNEES, config.SHOES_ROI) = saved


SHOES_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)      # ภาพจำลองจากกล้องรองเท้า


# ════════════════════════════════════════════════════════════
#  ขั้นที่ 1: ตัดภาพโซน
# ════════════════════════════════════════════════════════════

def test_ตัดภาพครบ_4_โซนเมื่อยืนเต็มตัว():
    person_box, kpts = standing_person()
    boxes = compute_zone_boxes(person_box, kpts, 640, 480)

    for zone in config.ZONES:
        box, reason = boxes[zone]
        assert box is not None, f"โซน {zone} ควรมองเห็น แต่ได้: {reason}"
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480, f"กรอบโซน {zone} ล้นภาพ"

    # โซนต้องเรียงจากบนลงล่าง: ศีรษะ -> เสื้อ -> กางเกง -> รองเท้า
    tops = [boxes[zone][0][1] for zone in config.ZONES]
    assert tops == sorted(tops), f"ลำดับโซนจากบนลงล่างผิด: {tops}"


def test_ขาไม่อยู่ในภาพ_กางเกงกับรองเท้ามองไม่เห็น():
    # ซ่อนเข่า(13,14) และข้อเท้า(15,16)
    person_box, kpts = standing_person(hidden=(13, 14, 15, 16))
    boxes = compute_zone_boxes(person_box, kpts, 640, 480)

    assert boxes["head"][0] is not None
    assert boxes["upper"][0] is not None
    assert boxes["lower"][0] is None and "ข้อเท้า" in boxes["lower"][1]
    assert boxes["shoes"][0] is None and "ข้อเท้า" in boxes["shoes"][1]


def test_ไม่เห็นสะโพก_เสื้อกับกางเกงมองไม่เห็น():
    person_box, kpts = standing_person(hidden=(11, 12))
    boxes = compute_zone_boxes(person_box, kpts, 640, 480)

    assert boxes["upper"][0] is None
    assert boxes["lower"][0] is None
    assert boxes["head"][0] is not None       # ศีรษะใช้แค่ไหล่ ยังเห็นอยู่


def test_ไม่เจอคนเลย():
    found, crops = ZoneCropper(pose_fn=no_person_pose).crop(FRAME)
    assert found is False and crops == {}


# ════════════════════════════════════════════════════════════
#  ขั้นที่ 2: กติกาตัดสิน
# ════════════════════════════════════════════════════════════

def test_กติกา_คลาสที่ยอมรับและมั่นใจพอ_ผ่าน():
    passed, reason = decide("upper", "white_long", 0.95)
    assert passed is True and reason == ""


def test_กติกา_มั่นใจไม่พอ_ไม่ผ่าน():
    passed, reason = decide("upper", "white_long", 0.40)
    assert passed is False and "ไม่แน่ใจ" in reason


def test_กติกา_คลาส_other_ไม่ผ่านแม้มั่นใจสูง():
    for zone, label in [("upper", "other_upper"), ("shoes", "other_shoes"),
                        ("head", "other_head"), ("lower", "other_lower")]:
        passed, reason = decide(zone, label, 0.99)
        assert passed is False and "ไม่ตรง" in reason, f"{label} ควรไม่ผ่าน"


# ════════════════════════════════════════════════════════════
#  ทั้งสายงาน (ตัดภาพ -> ทายชุด -> สรุปผล)
# ════════════════════════════════════════════════════════════

def test_แต่งถูกระเบียบทุกโซน_PASS():
    report = make_pipeline(fake_pose(), good_predictors()).check(FRAME)
    assert report.status == "PASS", f"ได้ {report.status} เหตุผล: {report.reasons}"
    assert report.reasons == []


def test_รองเท้าผิดระเบียบ_FAIL_และบอกเหตุผล():
    predictors = good_predictors(shoes=("other_shoes", 0.93))
    report = make_pipeline(fake_pose(), predictors).check(FRAME)

    assert report.status == "FAIL"
    assert report.verdicts["shoes"].passed is False
    assert report.verdicts["upper"].passed is True          # โซนอื่นยังผ่านตามปกติ
    assert any("รองเท้า" in line for line in report.reasons)


def check_outfit(upper, lower):
    predictors = good_predictors(upper=(upper, 0.9), lower=(lower, 0.9))
    return make_pipeline(fake_pose(), predictors).check(FRAME)


def test_จับคู่เสื้อกับส่วนล่าง_ครบทุกคู่():
    allowed = {"shop_long": {"pants", "jeans"}, "shop_short": {"pants", "jeans"},
               "white_long": {"pants", "skirt"}, "white_short": {"pants", "skirt"}}
    for upper, lowers in allowed.items():
        for lower in ("pants", "jeans", "skirt"):
            report = check_outfit(upper, lower)
            expected = "PASS" if lower in lowers else "FAIL"
            assert report.status == expected, f"{upper}+{lower}: {report.status} {report.reasons}"


def test_จับคู่ผิด_บอกเหตุผลตรงเรื่องและไม่ซ้ำ():
    for upper, lower, text in (("shop_long", "skirt", "เสื้อช็อปต้องใส่คู่กับกางเกงดำหรือยีนส์"),
                               ("white_short", "jeans", "ชุดนักศึกษาห้ามใส่กับกางเกงยีนส์")):
        reasons = check_outfit(upper, lower).reasons
        assert len(reasons) == 1 and text in reasons[0], reasons


def test_ยีนส์แต่เสื้อไม่ผ่าน_FAIL():
    for shirt in (("other_upper", 0.9), ("shop_long", 0.4)):
        predictors = good_predictors(lower=("jeans", 0.9), upper=shirt)
        report = make_pipeline(fake_pose(), predictors).check(FRAME)
        assert report.verdicts["lower"].passed is False, shirt


def test_ยีนส์แต่ไม่ได้เลือกตรวจเสื้อ_FAIL():
    with keep_config():
        profiles.apply_profile("student", ["lower"])
        report = make_pipeline(fake_pose(), good_predictors(lower=("jeans", 0.9))).check(FRAME)
        assert report.status == "FAIL"


def test_ตัวทำให้นิ่ง_ทายกางเกงพลาดเฟรมเดียว_ยังนับเป็นยีนส์():
    def verdict(label):
        return ZoneVerdict(zone="lower", passed=True, label=label, confidence=0.9)
    smoother = Smoother(5)
    for label in ("jeans", "jeans", "jeans", "pants"):
        result = smoother.update({"lower": verdict(label)})
    assert result["lower"].label == "jeans"


def test_มองไม่เห็นโซน_FAIL_และไม่เรียกโมเดลของโซนนั้น():
    calls = []

    def spy(zone):
        def predictor(image):
            calls.append(zone)
            return good_predictors()[zone](image)
        return predictor

    predictors = {zone: spy(zone) for zone in config.ZONES}
    pipeline = make_pipeline(fake_pose(hidden=(15, 16)), predictors)
    report = pipeline.check(FRAME)

    assert report.status == "FAIL"
    assert "shoes" not in calls, "โซนที่มองไม่เห็นไม่ควรถูกส่งเข้าโมเดล (ไม่เดา)"
    assert any("รองเท้า" in line for line in report.reasons)


def test_ไม่มีคนในภาพ_NO_PERSON():
    report = make_pipeline(no_person_pose, good_predictors()).check(FRAME)
    assert report.status == "NO_PERSON"
    assert report.verdicts == {} and report.reasons == []


# ════════════════════════════════════════════════════════════
#  ตัวทำให้ผลนิ่ง (โหวตเสียงข้างมาก)
# ════════════════════════════════════════════════════════════

def _verdict(passed):
    return ZoneVerdict(zone="upper", passed=passed, label="x", confidence=0.9,
                       reason="" if passed else "ไม่ตรงกับชุดที่กำหนด")


def _vote(sequence, n=5):
    """ป้อนผลทีละเฟรม คืนผลโหวตหลังเฟรมสุดท้าย"""
    smoother = Smoother(n)
    result = None
    for passed in sequence:
        result = smoother.update({"upper": _verdict(passed)})["upper"].passed
    return result


def test_ตัวนิ่ง_ผ่านเกินครึ่ง_ผ่าน():
    assert _vote([True, True, False]) is True


def test_ตัวนิ่ง_ไม่ผ่านเกินครึ่ง_ไม่ผ่าน():
    assert _vote([False, False, True]) is False


def test_ตัวนิ่ง_เสมอกัน_ถือว่าไม่ผ่าน():
    assert _vote([True, False]) is False


def test_ตัวนิ่ง_ล้างความจำเมื่อไม่มีคน():
    pipeline = make_pipeline(fake_pose(), good_predictors(), smooth_frames=5)
    for _ in range(3):
        assert pipeline.check(FRAME).status == "PASS"

    pipeline.cropper.pose_fn = no_person_pose            # คนเดินออกไป
    assert pipeline.check(FRAME).status == "NO_PERSON"
    assert all(len(h) == 0 for h in pipeline.smoother.history.values())


# ════════════════════════════════════════════════════════════
#  ไฟล์ภาพ และเครื่องมือเตรียมข้อมูล
# ════════════════════════════════════════════════════════════

def test_อ่านเขียนภาพได้แม้ชื่อโฟลเดอร์เป็นภาษาไทย():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "โฟลเดอร์ทดสอบ" / "รูป.jpg"
        image = np.full((50, 60, 3), 200, dtype=np.uint8)
        assert write_image(path, image) is True
        loaded = read_image(path)
        assert loaded is not None and loaded.shape == (50, 60, 3)


def test_บันทึกภาพที่ตัดแล้วเฉพาะโซนที่มองเห็น():
    crops = ZoneCropper(pose_fn=fake_pose(hidden=(13, 14, 15, 16))).crop(FRAME)[1]
    with tempfile.TemporaryDirectory() as tmp:
        saved = save_crops(crops, "p1", tmp + "/{zone}")
        assert saved == 2, f"ควรบันทึกได้ 2 โซน (ศีรษะ, เสื้อ) แต่ได้ {saved}"
        assert (Path(tmp) / "head" / "p1.jpg").exists()
        assert not (Path(tmp) / "shoes" / "p1.jpg").exists()   # มองไม่เห็น -> ไม่บันทึก


def test_เครื่องมือเตรียมข้อมูล_สร้างโฟลเดอร์ตามที่_split_dataset_รออยู่():
    original_dir = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            photo = Path(tmp) / "student01.jpg"
            write_image(photo, np.full((480, 640, 3), 120, dtype=np.uint8))

            saved = process_image(photo, ZoneCropper(pose_fn=fake_pose()))
            assert saved == 4
            for zone in config.ZONES:
                assert (Path(tmp) / "data" / f"{zone}_raw" / "_unsorted"
                        / "student01.jpg").exists()
        finally:
            os.chdir(original_dir)


# ════════════════════════════════════════════════════════════
#  โหมด 2 กล้อง (กล้อง 1: ศีรษะ-กางเกง / กล้อง 2: รองเท้า)
# ════════════════════════════════════════════════════════════

def test_โหมดกล้องเดียว_ยังต้องเห็นข้อเท้าถึงจะตรวจกางเกงได้():
    boxes = compute_zone_boxes(*standing_person(hidden=(15, 16)), 640, 480)
    assert boxes["lower"][0] is None and "ข้อเท้า" in boxes["lower"][1]


def test_2กล้อง_กล้อง1_ตัดแค่ศีรษะเสื้อกางเกง_และกางเกงตัดจากเข่าได้():
    with two_camera_mode():
        # กล้อง 1 ไม่เห็นข้อเท้า (ซ่อน 15, 16) แต่เห็นเข่า
        found, crops = ZoneCropper(pose_fn=fake_pose(hidden=(15, 16))).crop(FRAME)
        assert found is True
        assert sorted(crops) == ["head", "lower", "upper"], "กล้อง 1 ไม่ควรตัดโซนรองเท้า"
        assert all(c.visible for c in crops.values()), \
            {z: c.reason for z, c in crops.items() if not c.visible}

        # กางเกงตัดถึงแค่เลยเข่านิดหน่อย ไม่ลงไปถึงข้อเท้า (y=440)
        _, y1, _, y2 = crops["lower"].box
        assert y2 < 440, f"กรอบกางเกงลงต่ำเกิน: y2={y2}"


def test_2กล้อง_ไม่เห็นเข่า_กางเกงมองไม่เห็น_และข้อความบอกเข่า():
    with two_camera_mode():
        _, crops = ZoneCropper(pose_fn=fake_pose(hidden=(13, 14, 15, 16))).crop(FRAME)
        assert crops["lower"].visible is False and "เข่า" in crops["lower"].reason


def test_2กล้อง_ตัดรองเท้าตามพื้นที่_SHOES_ROI():
    with two_camera_mode(roi=(0.25, 0.50, 0.75, 1.0)):
        crop = ZoneCropper(pose_fn=no_person_pose).crop_shoes(SHOES_FRAME)   # ไม่ต้องใช้ Pose
        assert crop.visible and crop.image.shape[:2] == (240, 320)
        assert crop.box == (160, 240, 480, 480)


def test_2กล้อง_ไม่มีภาพจากกล้องรองเท้า_ไม่เดา():
    with two_camera_mode():
        crop = ZoneCropper(pose_fn=no_person_pose).crop_shoes(None)
        assert crop.visible is False and "กล้องรองเท้า" in crop.reason


def test_2กล้อง_ROI_เล็กเกินไป_แจ้งให้เช็คค่า():
    with two_camera_mode(roi=(0.5, 0.5, 0.51, 0.51)):
        crop = ZoneCropper(pose_fn=no_person_pose).crop_shoes(SHOES_FRAME)
        assert crop.visible is False and "SHOES_ROI" in crop.reason


def test_2กล้อง_ทั้งสายงาน_PASS_และ_FAIL_ตามผลของแต่ละกล้อง():
    with two_camera_mode():
        # ใช้โมเดลรองเท้าจำลองตอบตามภาพที่ได้รับ เพื่อเช็คว่ารองเท้ามาจาก "ภาพกล้อง 2"
        pipeline = make_pipeline(fake_pose(hidden=(15, 16)), good_predictors())
        report = pipeline.check(FRAME, SHOES_FRAME)
        assert report.status == "PASS", report.reasons
        assert set(report.verdicts) == set(config.ZONES)

        bad = make_pipeline(fake_pose(hidden=(15, 16)),
                            good_predictors(shoes=("other_shoes", 0.9)))
        report = bad.check(FRAME, SHOES_FRAME)
        assert report.status == "FAIL"
        assert report.verdicts["head"].passed and report.verdicts["upper"].passed
        assert any("รองเท้า" in line for line in report.reasons)


def test_2กล้อง_กล้องรองเท้ายังไม่พร้อม_FAIL_และไม่เรียกโมเดลรองเท้า():
    calls = []
    predictors = good_predictors()
    predictors["shoes"] = lambda image: calls.append("shoes") or ("shoes", 0.9)
    with two_camera_mode():
        report = make_pipeline(fake_pose(hidden=(15, 16)), predictors).check(FRAME, None)
    assert report.status == "FAIL" and calls == []
    assert any("กล้องรองเท้า" in line for line in report.reasons)


def test_2กล้อง_กล้องหลักไม่เจอคน_NO_PERSON_แม้กล้องรองเท้ามีภาพ():
    with two_camera_mode():
        report = make_pipeline(no_person_pose, good_predictors()).check(FRAME, SHOES_FRAME)
        assert report.status == "NO_PERSON"


def test_กล้องเดียว_ไม่สนใจภาพกล้องรองเท้าที่ส่งมา():
    # โหมดกล้องเดียว (ค่าเริ่มต้น): โซนรองเท้ามาจาก Pose ของกล้องหลัก ไม่ใช่ shoes_frame
    report = make_pipeline(fake_pose(), good_predictors()).check(FRAME, SHOES_FRAME)
    assert report.status == "PASS"
    assert report.verdicts["shoes"].box is not None


def test_เครื่องมือเตรียมข้อมูล_โหมดกล้องรองเท้า_บันทึกเฉพาะรองเท้า():
    original_dir = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            photo = Path(tmp) / "shoe01.jpg"
            write_image(photo, np.full((480, 640, 3), 90, dtype=np.uint8))
            with two_camera_mode():
                # กล้องรองเท้าไม่ต้องมีคนในรูป -> ใช้ Pose ที่ไม่เจอใครก็ต้องบันทึกได้
                saved = process_image(photo, ZoneCropper(pose_fn=no_person_pose),
                                      shoes_camera=True)
            assert saved == 1
            assert (Path(tmp) / "data" / "shoes_raw" / "_unsorted" / "shoe01.jpg").exists()
            assert not (Path(tmp) / "data" / "upper_raw").exists()
        finally:
            os.chdir(original_dir)


# ════════════════════════════════════════════════════════════
#  การวาดผลบนจอ
# ════════════════════════════════════════════════════════════

def _find_any_font():
    """หาฟอนต์ไทย ถ้าไม่มีก็หาฟอนต์อะไรก็ได้ (พอให้ทดสอบว่าโค้ดวาดไม่ error)"""
    font = find_thai_font()
    if font:
        return font
    patterns = ["C:/Windows/Fonts/*.ttf", "/usr/share/fonts/**/*.ttf",
                "/mnt/skills/examples/canvas-design/canvas-fonts/*.ttf"]
    for pattern in patterns:
        found = sorted(glob.glob(pattern, recursive=True))
        if found:
            return found[0]
    return None


def _draw_all_statuses():
    font = _find_any_font()
    if font is None:
        raise Skip("ไม่พบไฟล์ฟอนต์ในเครื่องนี้เลย")
    drawer = ReportDrawer(font_path=font)
    when = datetime(2026, 6, 14, 12, 55)

    pass_report = make_pipeline(fake_pose(), good_predictors()).check(FRAME)
    fail_report = make_pipeline(
        fake_pose(), good_predictors(shoes=("other_shoes", 0.9))).check(FRAME)
    waiting_report = make_report(person_found=False, verdicts={})
    for report in (pass_report, fail_report, waiting_report):
        report.timestamp = when
    return drawer, pass_report, fail_report, waiting_report


def test_วาดผลได้ทั้ง_PASS_FAIL_และรอผู้เข้าตรวจ():
    drawer, *reports = _draw_all_statuses()
    drawn = []
    for report in reports:
        out = drawer.draw(FRAME, report)
        assert out.shape == FRAME.shape and out.dtype == np.uint8
        assert not np.array_equal(out, FRAME), f"{report.status}: ไม่มีอะไรถูกวาดเลย"
        drawn.append(out)
    # สามสถานะต้องหน้าตาต่างกัน (สีกรอบต่างกัน)
    assert not np.array_equal(drawn[0], drawn[1])
    assert not np.array_equal(drawn[1], drawn[2])


def test_ข้อความยาวไม่ล้นขอบขวาของภาพ():
    font = _find_any_font()
    if font is None:
        raise Skip("ไม่พบไฟล์ฟอนต์ในเครื่องนี้เลย")
    drawer = ReportDrawer(font_path=font)
    image = np.zeros((100, 300, 3), dtype=np.uint8)
    item = {"text": "ข้อความยาวมากๆๆๆๆๆๆๆๆๆๆ", "xy": (290, 40), "size": 18,
            "fg": (255, 255, 255), "bg": (0, 255, 0)}       # พื้นหลังเขียวสด (BGR)
    out = drawer._draw_thai_texts(image, [item])

    green = (out[:, :, 0] == 0) & (out[:, :, 1] == 255) & (out[:, :, 2] == 0)
    columns = np.where(green)[1]
    assert columns.size > 0, "ไม่พบข้อความที่วาด"
    # ถ้าไม่ดันเข้ามา กล่องพื้นหลังจะเริ่มที่ x≈287 (ชิดขอบขวา) แต่ต้องขยับมาทางซ้ายมาก
    assert columns.min() < 200, f"ข้อความยังล้นขอบ (เริ่มที่ x={columns.min()})"


def test_มองไม่เห็นโซน_มีคำแนะนำให้ยืนห่างกล้อง():
    drawer, _, _, _ = _draw_all_statuses()
    pipeline = make_pipeline(fake_pose(hidden=(15, 16)), good_predictors())
    report = pipeline.check(FRAME)
    with_hint = drawer.draw(FRAME, report)

    # เทียบกับกรณีโซนเดียวกันแต่ไม่ผ่านเพราะเหตุอื่น (เห็นครบ) -> ภาพต้องต่างกัน
    other = make_pipeline(fake_pose(), good_predictors(shoes=("other_shoes", 0.9))).check(FRAME)
    assert not np.array_equal(with_hint, drawer.draw(FRAME, other))
    assert any("ข้อเท้า" in line for line in report.reasons)


def test_กรอบใหญ่เป็นสีตามผล_เขียวผ่าน_แดงไม่ผ่าน():
    drawer, pass_report, fail_report, _ = _draw_all_statuses()
    pass_img = drawer.draw(FRAME, pass_report)
    fail_img = drawer.draw(FRAME, fail_report)
    # พิกเซลที่ขอบซ้ายกลางภาพ คือกรอบใหญ่ (BGR)
    assert tuple(pass_img[240, 3]) == (0, 170, 0), "กรอบ PASS ควรเป็นสีเขียว"
    assert tuple(fail_img[240, 3]) == (0, 0, 220), "กรอบ FAIL ควรเป็นสีแดง"


def test_2กล้อง_วาดภาพรองเท้าย่อมุมขวาล่าง_และไม่วาดกรอบรองเท้าทับภาพกล้อง1():
    font = _find_any_font()
    if font is None:
        raise Skip("ไม่พบไฟล์ฟอนต์ในเครื่องนี้เลย")
    drawer = ReportDrawer(font_path=font)
    shoes_frame = np.full((480, 640, 3), 255, dtype=np.uint8)       # ภาพกล้อง 2 สีขาวล้วน

    with two_camera_mode(roi=(0.30, 0.50, 0.70, 0.90)):
        report = make_pipeline(fake_pose(hidden=(15, 16)), good_predictors()).check(FRAME, shoes_frame)
        assert report.status == "PASS"
        out = drawer.draw(FRAME, report, shoes_frame)
        without_inset = drawer.draw(FRAME, report, None)

    # 1) มีภาพย่อ: มุมขวาล่างต้องมีพิกเซลสีขาวจากภาพกล้อง 2 (ภาพหลักเป็นสีดำ)
    corner = out[300:460, 460:620]
    assert (corner == 255).all(axis=2).any(), "ไม่พบภาพกล้องรองเท้าย่อที่มุมขวาล่าง"
    assert not (without_inset[300:460, 460:620] == 255).all(axis=2).any()

    # 2) ขอบซ้ายของ ROI รองเท้า (พิกัดกล้อง 2) ต้องไม่ถูกวาดทับบนภาพกล้อง 1
    #    ROI ซ้าย = 0.30*640 = 192 ; จุด (y=300, x=192) บนภาพกล้อง 1 ต้องยังเป็นสีดำเดิม
    assert tuple(out[300, 192]) == (0, 0, 0), "กรอบรองเท้าไม่ควรถูกวาดบนภาพกล้อง 1"


# ════════════════════════════════════════════════════════════
#  ตัวรันเทสต์ (ไม่ต้องติดตั้ง pytest)
# ════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════
#  หมวดชุด (profiles.py)
# ════════════════════════════════════════════════════════════

import profiles  # noqa: E402

_PROFILE_KEYS = ("ZONES", "ZONE_THAI", "ACCEPTED", "MIN_CONF", "CLASSIFIER_WEIGHTS")


@contextlib.contextmanager
def keep_config():
    """apply_profile แก้ค่าใน config -> คืนค่าเดิมให้เสมอหลังจบเทสต์"""
    saved = {k: copy.deepcopy(getattr(config, k)) for k in _PROFILE_KEYS}
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def test_หมวด_ชุดนักศึกษา_ใช้ค่าเดิมของ_config():
    student = profiles.PROFILES["student"]["zones"]
    assert student["upper"]["accepted"] == config.ACCEPTED["upper"]
    assert student["shoes"]["weights"] == config.CLASSIFIER_WEIGHTS["shoes"]


def test_หมวด_เลือกบางโซน_ตรวจเฉพาะโซนนั้น_โซนอื่นไม่มีผล():
    with keep_config():
        profiles.apply_profile("student", ["shoes", "head"])
        assert config.ZONES == ["head", "shoes"]                 # เรียงบนลงล่างให้เอง
        # เสื้อผิดระเบียบ แต่ไม่ได้เลือกตรวจเสื้อ -> ยัง PASS
        report = make_pipeline(fake_pose(), good_predictors(upper=("other_upper", 0.99))).check(FRAME)
        assert report.status == "PASS", report.reasons
        assert set(report.verdicts) == {"head", "shoes"}


def test_หมวด_ไซต์งาน_ใช้คลาสของหมวดนั้น():
    with keep_config():
        profiles.apply_profile("construction")
        predictors = {"head": lambda im: ("hard_hat", 0.9),
                      "upper": lambda im: ("reflective_vest", 0.9),
                      "lower": lambda im: ("long_pants", 0.9),
                      "shoes": lambda im: ("other_shoes", 0.9)}
        report = make_pipeline(fake_pose(), predictors).check(FRAME)
        assert report.status == "FAIL"
        assert report.verdicts["head"].label_thai == "หมวกนิรภัย"
        assert any(line.startswith("รองเท้า") for line in report.reasons)


def test_หมวด_ชื่อหมวดหรือโซนผิด_แจ้งเตือน():
    with keep_config():
        for args in (("ไม่มีหมวดนี้",), ("student", ["tail"]), ("student", [])):
            try:
                profiles.apply_profile(*args)
            except ValueError:
                continue
            raise AssertionError(f"ควรแจ้งเตือน: {args}")


def test_หมวด_เช็คว่าโซนไหนมีโมเดลแล้ว():
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / "best.pt"
        zone = profiles.PROFILES["surgical"]["zones"]["head"]
        saved = zone["weights"]
        try:
            zone["weights"] = str(weights)
            assert profiles.model_ready("surgical")["head"] is False
            weights.write_bytes(b"x")
            assert profiles.model_ready("surgical")["head"] is True
        finally:
            zone["weights"] = saved


def run_all():
    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_") and callable(fn)]
    passed = failed = skipped = 0

    for name, fn in tests:
        label = name[len("test_"):]
        try:
            fn()
            print(f"  ✅ {label}")
            passed += 1
        except Skip as why:
            print(f"  ⏭️  {label}  (ข้าม: {why})")
            skipped += 1
        except Exception as error:
            print(f"  ❌ {label}\n       -> {type(error).__name__}: {error}")
            failed += 1

    print(f"\nผล: ผ่าน {passed} | ไม่ผ่าน {failed} | ข้าม {skipped}  (ทั้งหมด {len(tests)})")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)