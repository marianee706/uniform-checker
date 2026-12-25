"""
profiles.py  —  "หมวดชุด" ที่ระบบตรวจได้
=========================================

ตอนแรกตรวจได้แค่ชุดนักศึกษา เลยแยกเป็นหมวดเพื่อให้เพิ่มชุดแบบอื่นได้
ทุกหมวดใช้ "โซนบนร่างกาย" ชุดเดียวกัน (ศีรษะ / ส่วนบน / ส่วนล่าง / รองเท้า)
ต่างกันแค่ว่าแต่ละโซน "ต้องใส่อะไรถึงผ่าน" และใช้โมเดลตัวไหน

    หมวด              ศีรษะ               ส่วนบน               ส่วนล่าง           รองเท้า
    ชุดนักศึกษา        ผม / ฮิญาบ          เสื้อนักศึกษา/ช็อป     กางเกง / กระโปรง    รองเท้า
    ชุดเข้าไซต์งาน      หมวกนิรภัย          เสื้อกั๊กสะท้อนแสง      กางเกงขายาว        รองเท้าเซฟตี้
    ชุดห้องผ่าตัด       หมวกคลุมผม+หน้ากาก   เสื้อสครับ/กาวน์       กางเกงสครับ        ถุงคลุม/รองเท้าห้องผ่าตัด

เพิ่มหมวดใหม่: คัดลอกหมวดใดหมวดหนึ่งใน PROFILES แล้วแก้ชื่อคลาส
โมเดลของแต่ละโซนต้องเทรนเองก่อน (ดู data_folder / weights ของโซนนั้น)
ถ้ายังไม่มีไฟล์โมเดล แดชบอร์ดจะขึ้นว่า "ยังไม่มีโมเดล" และไม่ให้เลือกโซนนั้น

ชื่อคลาสใน accepted ต้องตรงกับ "ชื่อโฟลเดอร์" ตอนเทรน
คลาสที่ไม่อยู่ใน accepted (เช่น other_head) = ไม่ผ่านทันที
"""

import copy
import os

import config

# ลำดับโซนจากบนลงล่าง (โซนต้องเป็นชื่อที่ zone_cropper.py ตัดภาพให้ได้)
BODY_ZONES = ["head", "upper", "lower", "shoes"]


def _student_profile():
    """หมวดชุดนักศึกษา: ใช้ค่าเดิมใน config.py ทั้งหมด (โมเดลที่เทรนไว้แล้ว)"""
    return {
        "name": "ชุดนักศึกษา",
        "description": "ตรวจเครื่องแต่งกายนักศึกษาตามระเบียบมหาวิทยาลัย",
        "zones": {
            zone: {
                "thai": config.ZONE_THAI[zone],
                "accepted": dict(config.ACCEPTED[zone]),
                "min_conf": config.MIN_CONF[zone],
                "weights": config.CLASSIFIER_WEIGHTS[zone],
                "data_folder": f"data/{zone}_raw",
            }
            for zone in BODY_ZONES
        },
    }


def _new_profile(key, name, description, zones):
    """หมวดใหม่: โมเดลอยู่ที่ runs/classify/<หมวด>_<โซน>_cls/ ข้อมูลอยู่ที่ data/<หมวด>_<โซน>_raw/"""
    return {
        "name": name,
        "description": description,
        "zones": {
            zone: {
                "thai": thai,
                "accepted": accepted,
                "min_conf": 0.60,
                "weights": f"runs/classify/{key}_{zone}_cls/weights/best.pt",
                "data_folder": f"data/{key}_{zone}_raw",
            }
            for zone, (thai, accepted) in zones.items()
        },
    }


PROFILES = {
    "student": _student_profile(),

    "construction": _new_profile(
        "construction", "ชุดเข้าไซต์งาน",
        "ตรวจอุปกรณ์ป้องกันส่วนบุคคล (PPE) ก่อนเข้าพื้นที่ก่อสร้าง",
        {
            "head":  ("หมวกนิรภัย",   {"hard_hat": "หมวกนิรภัย"}),
            "upper": ("เสื้อ",        {"reflective_vest": "เสื้อกั๊กสะท้อนแสง"}),
            "lower": ("กางเกง",       {"long_pants": "กางเกงขายาว"}),
            "shoes": ("รองเท้า",      {"safety_boots": "รองเท้าเซฟตี้"}),
        }),

    "surgical": _new_profile(
        "surgical", "ชุดห้องผ่าตัด",
        "ตรวจชุดก่อนเข้าห้องผ่าตัด / พื้นที่ปลอดเชื้อ",
        {
            "head":  ("ศีรษะ/ใบหน้า", {"cap_and_mask": "หมวกคลุมผม + หน้ากาก"}),
            "upper": ("เสื้อ",        {"scrub_top": "เสื้อสครับ",
                                       "surgical_gown": "ชุดกาวน์ผ่าตัด"}),
            "lower": ("กางเกง",       {"scrub_pants": "กางเกงสครับ"}),
            "shoes": ("รองเท้า",      {"shoe_cover": "ถุงคลุมรองเท้า",
                                       "or_clogs": "รองเท้าห้องผ่าตัด"}),
        }),
}

DEFAULT_PROFILE = "student"


def model_ready(profile_key):
    """โซนไหนของหมวดนี้มีไฟล์โมเดลแล้วบ้าง -> {โซน: True/False}"""
    zones = PROFILES[profile_key]["zones"]
    return {zone: os.path.exists(info["weights"]) for zone, info in zones.items()}


def apply_profile(profile_key, zones=None):
    """
    ตั้งค่า config ให้ระบบตรวจตามหมวดนี้ (เรียกก่อนสร้าง UniformPipeline)

    profile_key : ชื่อหมวด เช่น "student"
    zones       : โซนที่จะตรวจรอบนี้ เช่น ["head", "upper"] (ไม่ใส่ = ทุกโซนของหมวด)
                  โซนที่ไม่ได้เลือก จะไม่ถูกตรวจและไม่มีผลต่อ PASS/FAIL
    """
    if profile_key not in PROFILES:
        raise ValueError(f"ไม่รู้จักหมวด '{profile_key}' (มี: {', '.join(PROFILES)})")
    profile = PROFILES[profile_key]
    chosen = list(profile["zones"]) if zones is None else list(zones)
    unknown = [z for z in chosen if z not in profile["zones"]]
    if unknown:
        raise ValueError(f"หมวด '{profile['name']}' ไม่มีโซน {unknown}")
    if not chosen:
        raise ValueError("ต้องเลือกอย่างน้อย 1 โซน")

    chosen = [z for z in BODY_ZONES if z in chosen]          # เรียงบนลงล่างเสมอ
    zone_info = profile["zones"]
    config.ZONES = chosen
    config.ZONE_THAI = {z: zone_info[z]["thai"] for z in chosen}
    config.ACCEPTED = {z: copy.deepcopy(zone_info[z]["accepted"]) for z in chosen}
    config.MIN_CONF = {z: zone_info[z]["min_conf"] for z in chosen}
    config.CLASSIFIER_WEIGHTS = {z: zone_info[z]["weights"] for z in chosen}
    return chosen
