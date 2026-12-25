"""
main.py  —  รันระบบตรวจเครื่องแต่งกายกับกล้องจริง
=================================================

วิธีรัน (รันจาก root ของโปรเจ็ค เพื่อให้ path โมเดลใน config.py ถูกต้อง):
    python uniform_pipeline/main.py

ปุ่มลัด:
    q  =  ออกจากโปรแกรม
    c  =  บันทึก "ภาพที่ระบบตัดของแต่ละโซน" ลงโฟลเดอร์ debug_crops/
          (ใช้ดูว่าโมเดลแต่ละตัวเห็นภาพหน้าตาเป็นอย่างไร ช่วยหาสาเหตุเวลาผลผิด)
    a  =  เปิด/ปิด "บันทึกอัตโนมัติ" ทุก ๆ AUTO_CAPTURE_SECONDS วินาที (ตั้งใน config.py)
          เหมาะกับเก็บภาพเทรนคนเดียว: กด a แล้วเดินไปยืนหน้ากล้อง ขยับท่าไปเรื่อย ๆ
          บันทึกเฉพาะตอนเจอคน มุมซ้ายบนจะขึ้น AUTO พร้อมนับถอยหลัง
"""

import threading
import time
from datetime import datetime

import cv2

import config
from display import ReportDrawer, fit_to_screen, get_screen_size
from pipeline import UniformPipeline
from zone_cropper import save_crops


class CameraThread:
    """
    อ่านกล้องใน thread แยก และเก็บ "เฟรมล่าสุด" ไว้เสมอ

    ทำไมไม่อ่านกล้องตรง ๆ ในลูปหลัก: การตรวจด้วยโมเดลใช้เวลานานกว่าที่กล้องส่งภาพมา
    ภาพจะไปค้างสะสมในคิวของกล้อง ทำให้ภาพที่เห็นช้ากว่าความจริงเรื่อย ๆ
    วิธีนี้ thread กล้องอ่านภาพใหม่ตลอดเวลา ลูปหลักแค่หยิบภาพล่าสุดไปใช้
    ถ้าตรวจไม่ทันก็ข้ามบางภาพไป ภาพที่เห็นจึงทันเวลาจริงเสมอ
    """

    def __init__(self, index, size=None):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"เปิดกล้องหมายเลข {index} ไม่ได้\n"
                "ลองรัน  python uniform_pipeline/list_cameras.py  เพื่อดูว่าแต่ละหมายเลขคือกล้องตัวไหน")
        if size is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame

    def read(self):
        """คืนภาพล่าสุด (ยังไม่มีภาพแรกคืน None)"""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def main():
    print("กำลังโหลดโมเดล ...")
    pipeline = UniformPipeline()
    drawer = ReportDrawer()
    screen_w, screen_h = get_screen_size()
    camera = CameraThread(config.CAMERA_INDEX, config.CAMERA_SIZE)
    # โหมด 2 กล้อง: เปิดกล้องตัวที่ 2 (สำหรับรองเท้า) เพิ่ม
    shoes_camera = None
    if config.TWO_CAMERA_MODE:
        shoes_camera = CameraThread(config.SHOES_CAMERA_INDEX, config.CAMERA_SIZE)
        print(f"โหมด 2 กล้อง: กล้อง {config.CAMERA_INDEX} = ศีรษะ-เสื้อ-กางเกง, "
              f"กล้อง {config.SHOES_CAMERA_INDEX} = รองเท้า")

    # เปิดหน้าต่างแบบเต็มจอ
    cv2.namedWindow(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)
    print("พร้อมใช้งาน | กด q = ออก, c = บันทึกภาพที่ตัด, a = เปิด/ปิดบันทึกอัตโนมัติ")

    auto_capture = config.AUTO_CAPTURE_ON_START
    next_capture = time.time() + config.AUTO_CAPTURE_SECONDS
    auto_count = 0

    try:
        while True:
            frame = camera.read()
            if frame is None:               # ยังไม่ได้ภาพแรกจากกล้อง รอแป๊บ
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)       # กลับซ้าย-ขวาให้เหมือนส่องกระจก
            # ภาพจากกล้องรองเท้า (ไม่พลิก; ถ้ายังไม่พร้อมจะได้ None -> ระบบจะ FAIL ไม่เดา)
            shoes_frame = shoes_camera.read() if shoes_camera else None

            report = pipeline.check(frame, shoes_frame)   # ← หัวใจของระบบ: ภาพเข้า ผลตรวจออก
            shown = drawer.draw(frame, report, shoes_frame)

            # บันทึกอัตโนมัติ: ครบเวลาและเจอคน -> บันทึกภาพที่ตัดทุกโซน
            if auto_capture:
                now = time.time()
                if now >= next_capture:
                    if report.status != "NO_PERSON":
                        auto_count += 1
                        name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_auto"
                        count = save_crops(pipeline.last_crops, name, "debug_crops/{zone}")
                        print(f"[AUTO #{auto_count}] บันทึก {count} ภาพ -> debug_crops/")
                    next_capture = now + config.AUTO_CAPTURE_SECONDS
                left = max(0.0, next_capture - now)
                cv2.putText(shown, f"AUTO {left:.0f}s  saved {auto_count}", (20, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
                cv2.putText(shown, f"AUTO {left:.0f}s  saved {auto_count}", (20, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            cv2.imshow(config.WINDOW_NAME, fit_to_screen(shown, screen_w, screen_h))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                name = datetime.now().strftime("%Y%m%d_%H%M%S")
                count = save_crops(pipeline.last_crops, name, "debug_crops/{zone}")
                print(f"บันทึกภาพที่ตัดแล้ว {count} ภาพ -> debug_crops/")
            if key == ord("a"):
                auto_capture = not auto_capture
                next_capture = time.time() + config.AUTO_CAPTURE_SECONDS
                print("บันทึกอัตโนมัติ: " + ("เปิด" if auto_capture else "ปิด"))
    finally:
        camera.release()
        if shoes_camera:
            shoes_camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()