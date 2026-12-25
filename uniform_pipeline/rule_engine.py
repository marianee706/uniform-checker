"""
rule_engine.py  —  ขั้นที่ 3: สรุปผลรวม
========================================

รวมคำตัดสินของทั้ง 4 โซนให้เป็นผลเดียว:

    ไม่เจอคนในภาพ          ->  NO_PERSON  (รอผู้เข้าตรวจ ยังไม่ตัดสิน)
    ทั้ง 4 โซนผ่านหมด      ->  PASS
    มีโซนใดโซนหนึ่งไม่ผ่าน  ->  FAIL  (พร้อมบอกว่าโซนไหน เพราะอะไร)

ก่อนสรุปจะเช็กกติกาคู่กัน (PAIR_RULES ใน config.py) เช่น ชุดนักศึกษาห้ามใส่กับยีนส์

ถ้าไม่แน่ใจหรือมองไม่เห็น ให้ FAIL ไว้ก่อน ไม่เดาว่าผ่าน
"""

from dataclasses import dataclass, field, replace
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


def apply_pair_rules(verdicts):
    """
    เช็กกติกาที่ต้องดู 2 โซนคู่กัน ถ้าผิดกติกา เปลี่ยนโซนนั้นเป็นไม่ผ่าน

    needs   : อีกโซนต้องผ่านและเป็นชุดในรายการ (มองไม่เห็น / ไม่มั่นใจ / ไม่ได้เลือกตรวจ = ไม่ผ่าน)
    forbids : ไม่ผ่านเมื่อเห็นชัดว่าอีกโซนเป็นชุดในรายการ
    """
    result = dict(verdicts)
    for rule in config.PAIR_RULES:
        verdict = result.get(rule["zone"])
        if verdict is None or not verdict.passed or verdict.label != rule["label"]:
            continue
        other = verdicts.get(rule["with_zone"])
        other_label = other.label if other is not None and other.passed else None
        if "needs" in rule:
            broken = other_label not in rule["needs"]
        else:
            broken = other_label in rule["forbids"]
        if broken:
            result[rule["zone"]] = replace(verdict, passed=False, reason=rule["reason"])
    return result


def make_report(person_found, verdicts):
    """รับคำตัดสินของแต่ละโซน -> คืนผลรวม (Report)"""
    if not person_found:
        return Report(status="NO_PERSON")

    verdicts = apply_pair_rules(verdicts)

    # ต้องมีคำตัดสินครบทุกโซน และผ่านทุกโซน ถึงจะ PASS
    all_passed = all(zone in verdicts and verdicts[zone].passed
                     for zone in config.ZONES)
    return Report(status="PASS" if all_passed else "FAIL", verdicts=verdicts)
