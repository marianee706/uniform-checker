"""
display.py  —  ขั้นที่ 4: วาดผลลัพธ์บนจอ
==========================================

วาดตามภาพร่างที่ออกแบบไว้:

    ┌──────────────────────────────────────────┐   กรอบใหญ่รอบภาพ
    │ [ PASS / FAIL ]                  12:55   │   เขียว = ผ่าน, แดง = ไม่ผ่าน
    │                                  14/6/69 │   เทา = รอผู้เข้าตรวจ
    │            ┌──────────┐                  │
    │            │ ศีรษะ    │   กรอบ 4 โซนบนร่างกาย
    │            └──────────┘   แต่ละกรอบเขียว/แดงตามผลของโซนนั้น
    │            ┌──────────┐                  │
    │            │ เสื้อ    │                  │
    │            └──────────┘                  │
    │                ...                       │
    │ - รองเท้า: ไม่ตรงกับชุดที่กำหนด            │   เหตุผลที่ไม่ผ่าน (มุมล่างซ้าย)
    └──────────────────────────────────────────┘

ข้อควรรู้: cv2.putText วาดภาษาไทยไม่ได้ (รองรับแค่ภาษาอังกฤษ)
           จึงใช้ Pillow (PIL) วาดข้อความไทย โดยแปลงภาพ OpenCV <-> PIL "ครั้งเดียวต่อเฟรม"
           (แปลงทีละบรรทัดจะช้า)
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# สี (รูปแบบ BGR ของ OpenCV: น้ำเงิน, เขียว, แดง)
GREEN = (0, 170, 0)
RED = (0, 0, 220)
GRAY = (140, 140, 140)
WHITE = (255, 255, 255)
DARK = (35, 35, 35)

STATUS_COLOR = {"PASS": GREEN, "FAIL": RED, "NO_PERSON": GRAY}
STATUS_TEXT = {"PASS": "PASS", "FAIL": "FAIL", "NO_PERSON": "WAITING"}
STATUS_FILL = {                       # สีพื้นอ่อนของกล่องข้อความ PASS/FAIL
    "PASS": (225, 250, 225),
    "FAIL": (225, 225, 250),
    "NO_PERSON": (235, 235, 235),
}

# ฟอนต์ที่รองรับภาษาไทย (เรียงตามระบบปฏิบัติการที่มักพบ)
THAI_FONT_CANDIDATES = [
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/leelawui.ttf",
    "C:/Windows/Fonts/leelawad.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/truetype/thai/Garuda.ttf",
    "/System/Library/Fonts/Supplemental/Ayuthaya.ttf",
]


def find_thai_font():
    """หาไฟล์ฟอนต์ไทยที่มีอยู่ในเครื่อง (ไม่เจอคืน None)"""
    for path in THAI_FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def _rgb(bgr):
    """OpenCV ใช้สีเรียง BGR แต่ PIL ใช้ RGB ต้องกลับลำดับ"""
    return (bgr[2], bgr[1], bgr[0])


class ReportDrawer:
    """วาด Report ลงบนภาพจากกล้อง"""

    def __init__(self, font_path=None):
        path = font_path or config.THAI_FONT_PATH or find_thai_font()
        if not path or not os.path.exists(path):
            raise RuntimeError(
                "ไม่พบฟอนต์ภาษาไทยในเครื่อง\n"
                "วิธีแก้: โหลดฟอนต์ไทย (เช่น Sarabun หรือ Noto Sans Thai จาก Google Fonts)\n"
                "แล้วใส่ path ของไฟล์ .ttf ที่ THAI_FONT_PATH ใน config.py"
            )
        self.font_path = path
        self._fonts = {}          # เก็บฟอนต์ที่โหลดแล้วตามขนาด (ไม่ต้องโหลดซ้ำทุกเฟรม)

    def _font(self, size):
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self.font_path, size)
        return self._fonts[size]

    # ───────────────────── ฟังก์ชันหลัก ─────────────────────

    def draw(self, frame, report, shoes_frame=None):
        """
        frame       : ภาพจากกล้องหลัก
        shoes_frame : ภาพจากกล้องรองเท้า (โหมด 2 กล้อง) จะแสดงย่อมุมขวาล่าง
        """
        out = frame.copy()
        h, w = out.shape[:2]
        color = STATUS_COLOR[report.status]

        # 1) กรอบโซนบนร่างกาย (พื้นโปร่งแสง + เส้นขอบ)
        #    วาดเฉพาะโซนของ "กล้องหลัก" เพราะกรอบรองเท้าเป็นพิกัดของกล้องตัวที่ 2
        #    ถ้าวาดทับภาพกล้องหลักจะไปอยู่ผิดที่
        zone_items = [(zone, report.verdicts[zone]) for zone in config.ZONES
                      if config.camera_of(zone) == 0
                      and zone in report.verdicts and report.verdicts[zone].box is not None]

        overlay = out.copy()
        for _, verdict in zone_items:
            x1, y1, x2, y2 = verdict.box
            cv2.rectangle(overlay, (x1, y1), (x2, y2),
                          GREEN if verdict.passed else RED, -1)
        out = cv2.addWeighted(overlay, 0.20, out, 0.80, 0)      # ผสมให้พื้นโปร่งแสง 20%

        for _, verdict in zone_items:
            x1, y1, x2, y2 = verdict.box
            cv2.rectangle(out, (x1, y1), (x2, y2),
                          GREEN if verdict.passed else RED, 3)

        # 2) กรอบใหญ่รอบภาพ (บอกผลรวมแบบมองเห็นชัดจากระยะไกล)
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 12)

        # 3) กล่อง PASS / FAIL มุมซ้ายบน
        self._draw_banner(out, report.status)

        # 3.1) โหมด 2 กล้อง: ภาพกล้องรองเท้าย่อมุมขวาล่าง พร้อมกรอบพื้นที่ที่ใช้ตรวจ
        shoes_verdict = report.verdicts.get("shoes")
        inset_top = None
        if (config.TWO_CAMERA_MODE and "shoes" in config.ZONES
                and shoes_frame is not None and report.status != "NO_PERSON"):
            inset_top = self._draw_shoes_inset(out, shoes_frame, shoes_verdict)

        # 4) เวลา และวันที่ มุมขวาบน (ปี พ.ศ. 2 หลัก เช่น 69)
        self._draw_clock(out, report.timestamp)

        # 5) ข้อความภาษาไทยทั้งหมด วาดรวดเดียวทีเดียว
        texts = []

        for zone, verdict in zone_items:                      # ป้ายบนกรอบแต่ละโซน
            x1, y1, _, _ = verdict.box
            if verdict.passed:
                line = f"{config.ZONE_THAI[zone]}: {verdict.label_thai} {verdict.confidence:.0%}"
                bg = GREEN
            else:
                line = f"{config.ZONE_THAI[zone]}: ไม่ผ่าน"
                bg = RED
            texts.append({"text": line, "xy": (x1 + 4, y1 + 4), "size": 16,
                          "fg": WHITE, "bg": bg})

        reasons = report.reasons                              # เหตุผลที่ไม่ผ่าน มุมล่างซ้าย
        line_h = 28
        top = h - 20 - line_h * len(reasons)
        for i, reason in enumerate(reasons):
            texts.append({"text": f"- {reason}", "xy": (20, top + i * line_h),
                          "size": 18, "fg": WHITE, "bg": RED})

        # ป้ายผลรองเท้าเหนือภาพย่อของกล้อง 2
        if inset_top is not None and shoes_verdict is not None:
            if shoes_verdict.passed:
                label = (f"{config.ZONE_THAI['shoes']}: {shoes_verdict.label_thai} "
                         f"{shoes_verdict.confidence:.0%}")
            else:
                label = f"{config.ZONE_THAI['shoes']}: ไม่ผ่าน"
            texts.append({"text": label, "xy": (inset_top[0], inset_top[1] - 26), "size": 16,
                          "fg": WHITE, "bg": GREEN if shoes_verdict.passed else RED})

        # ถ้ามีโซนของกล้องหลักที่ "มองไม่เห็น" (ไม่ผ่านและไม่มีกรอบ) เพิ่มคำแนะนำบรรทัดเดียว
        has_unseen = any(not v.passed and v.box is None and config.camera_of(zone) == 0
                         for zone, v in report.verdicts.items())
        if has_unseen:
            if config.TWO_CAMERA_MODE:
                hint = "กรุณายืนให้กล้องเห็นตั้งแต่ศีรษะถึงเข่า"
            else:
                hint = "กรุณายืนห่างกล้องอีกนิด ให้เห็นเต็มตัวตั้งแต่ศีรษะถึงรองเท้า"
            texts.append({"text": hint, "xy": (20, top - line_h), "size": 18,
                          "fg": WHITE, "bg": DARK})

        if report.status == "NO_PERSON":                      # ยังไม่มีคนในภาพ
            texts.append({"text": "กรุณายืนในพื้นที่ที่กำหนด", "xy": (w // 2, h // 2),
                          "size": 28, "fg": WHITE, "bg": DARK, "anchor": "mm"})

        return self._draw_thai_texts(out, texts)

    # ───────────────────── ฟังก์ชันย่อย ─────────────────────

    @staticmethod
    def _draw_banner(image, status):
        """กล่อง PASS / FAIL / WAITING มุมซ้ายบน"""
        text = STATUS_TEXT[status]
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, 1.4, 3)
        x1, y1 = 24, 24
        x2, y2 = x1 + tw + 36, y1 + th + baseline + 24
        cv2.rectangle(image, (x1, y1), (x2, y2), STATUS_FILL[status], -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), STATUS_COLOR[status], 3)
        cv2.putText(image, text, (x1 + 18, y2 - baseline - 12), font, 1.4,
                    STATUS_COLOR[status], 3)

    @staticmethod
    def _draw_shoes_inset(image, shoes_frame, verdict):
        """
        วางภาพจากกล้องรองเท้า (ย่อเหลือ 1 ใน 4 ของความกว้างจอ) มุมขวาล่าง
        ขอบเขียว/แดงตามผล และมีกรอบเล็กแสดง "พื้นที่ที่โมเดลใช้ตรวจ" (SHOES_ROI)
        ไว้ใช้ตอนตั้งกล้องว่าเล็งตรงจุดยืนเท้าหรือยัง
        คืนค่า (x, y) มุมบนซ้ายของภาพย่อ ไว้วางป้ายข้อความ
        """
        h, w = image.shape[:2]
        inset_w = w // 4
        scale = inset_w / shoes_frame.shape[1]
        inset_h = max(1, int(shoes_frame.shape[0] * scale))
        small = cv2.resize(shoes_frame, (inset_w, inset_h), interpolation=cv2.INTER_AREA)

        color = GRAY
        if verdict is not None:
            color = GREEN if verdict.passed else RED
            if verdict.box is not None:                       # กรอบพื้นที่ตรวจ (ย่อตามภาพ)
                x1, y1, x2, y2 = (int(v * scale) for v in verdict.box)
                cv2.rectangle(small, (x1, y1), (x2 - 1, y2 - 1), color, 2)

        margin = 24
        x0, y0 = w - inset_w - margin, h - inset_h - margin
        image[y0:y0 + inset_h, x0:x0 + inset_w] = small
        cv2.rectangle(image, (x0, y0), (x0 + inset_w, y0 + inset_h), color, 4)
        return (x0, y0)

    @staticmethod
    def _draw_clock(image, timestamp):
        """เวลา + วันที่ มุมขวาบน (วาดขอบดำก่อนแล้วทับด้วยสีขาว ให้อ่านง่ายทุกพื้นหลัง)"""
        h, w = image.shape[:2]
        time_text = timestamp.strftime("%H:%M")
        date_text = f"{timestamp.day}/{timestamp.month}/{(timestamp.year + 543) % 100:02d}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, text in enumerate((time_text, date_text)):
            (tw, _), _ = cv2.getTextSize(text, font, 0.9, 2)
            pos = (w - tw - 30, 52 + i * 34)
            cv2.putText(image, text, pos, font, 0.9, (0, 0, 0), 5)      # ขอบดำ
            cv2.putText(image, text, pos, font, 0.9, WHITE, 2)          # ตัวอักษรขาว

    def _draw_thai_texts(self, image, items):
        """
        วาดข้อความไทยหลายบรรทัดลงภาพ ด้วย PIL (แปลงภาพไป-กลับแค่ครั้งเดียว)
        items: รายการของ {"text", "xy", "size", "fg", "bg", "anchor"(ไม่ใส่ก็ได้)}
        แต่ละข้อความจะมีพื้นหลังสีรองอยู่ด้านหลัง เพื่อให้อ่านออกบนทุกภาพ
        """
        if not items:
            return image

        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)

        image_w = image.shape[1]
        pad = 3

        for item in items:
            font = self._font(item["size"])
            anchor = item.get("anchor", "la")      # "la" = มุมบนซ้าย, "mm" = กึ่งกลาง
            x, y = item["xy"]
            left, top, right, bottom = draw.textbbox((x, y), item["text"],
                                                     font=font, anchor=anchor)

            # ถ้าข้อความล้นขอบขวาของภาพ (เช่น คนยืนชิดขวา) ให้ขยับเข้ามาให้พอดี
            overflow = (right + pad) - image_w
            if overflow > 0:
                x = max(pad, x - overflow)
                left, top, right, bottom = draw.textbbox((x, y), item["text"],
                                                         font=font, anchor=anchor)

            draw.rectangle((left - pad, top - pad, right + pad, bottom + pad),
                           fill=_rgb(item["bg"]))
            draw.text((x, y), item["text"], font=font,
                      fill=_rgb(item["fg"]), anchor=anchor)

        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


# ════════════════════════════════════════════════════════════
#  ปรับภาพให้พอดีจอ
# ════════════════════════════════════════════════════════════

def get_screen_size():
    """หาความละเอียดจอจริง (กว้าง, สูง) ถ้าหาไม่ได้ใช้ 1920x1080"""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return (1920, 1080)


def fit_to_screen(image, screen_w, screen_h):
    """
    ขยายภาพให้เต็มจอโดย "คงสัดส่วนเดิม" (ไม่ยืดจนบิดเบี้ยว)
    ด้านที่เหลือเติมแถบดำ (เรียกว่า letterbox)
    """
    h, w = image.shape[:2]
    scale = min(screen_w / w, screen_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    x_offset = (screen_w - new_w) // 2
    y_offset = (screen_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas