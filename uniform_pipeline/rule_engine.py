"""
rule_engine.py  —  ขั้นที่ 3: สรุปผลรวม
========================================

รวมคำตัดสินของทั้ง 4 โซนให้เป็นผลเดียว:

    ไม่เจอคนในภาพ          ->  NO_PERSON  (รอผู้เข้าตรวจ ยังไม่ตัดสิน)
    ทั้ง 4 โซนผ่านหมด      ->  PASS
    มีโซนใดโซนหนึ่งไม่ผ่าน  ->  FAIL  (พร้อมบอกว่าโซนไหน เพราะอะไร)

หลักคิดสำคัญ: ถ้าระบบ "ไม่แน่ใจ" หรือ "มองไม่เห็น" ให้ถือว่า FAIL เสมอ
              ไม่เดาว่าผ่าน เพราะระบบตรวจเครื่องแต่งกายที่ผ่านมั่ว ๆ ใช้งานไม่ได้
"""

from dataclasses import dataclass, field
from datetime import datetime

import config


@dataclass
class Report:
    """ผลการตรวจ 1 ครั้ง"""
    status: str                                   # "NO_PERSON" | "PASS" | "FAIL"
    verdicts: dict = field(default_factory=dict)  # {ชื่อโซน: ZoneVerdict}
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def reasons(self):
        """รายการเหตุผลที่ไม่ผ่าน (ข้อความภาษาไทย) เช่น 'รองเท้า: ไม่ตรงกับชุดที่กำหนด'"""
        lines = []
        for zone in config.ZONES:
            verdict = self.verdicts.get(zone)
            if verdict is not None and not verdict.passed:
                lines.append(f"{config.ZONE_THAI[zone]}: {verdict.reason}")
        return lines


def make_report(person_found, verdicts):
    """รับคำตัดสินของแต่ละโซน -> คืนผลรวม (Report)"""
    if not person_found:
        return Report(status="NO_PERSON")

    # ต้องมีคำตัดสินครบทุกโซน และผ่านทุกโซน ถึงจะ PASS
    all_passed = all(zone in verdicts and verdicts[zone].passed
                     for zone in config.ZONES)
    return Report(status="PASS" if all_passed else "FAIL", verdicts=verdicts)
