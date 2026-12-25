"""
dashboard.py  —  แดชบอร์ดเว็บ: เลือกหมวดชุด + เลือกโซน + ดูผลตรวจสด
=====================================================================

วิธีรัน (จาก root ของโปรเจ็ค):
    .venv\\Scripts\\python.exe -m streamlit run uniform_pipeline/dashboard.py

เบราว์เซอร์จะเปิดหน้า http://localhost:8501 เอง

    แถบซ้าย  : เลือกหมวดชุด (นักศึกษา / ไซต์งาน / ห้องผ่าตัด) และติ๊กโซนที่จะตรวจรอบนี้
    กลางจอ   : ภาพกล้องสด + ผลตรวจแต่ละโซน
    ด้านล่าง  : ประวัติการตรวจ (บันทึกลง logs/checks.csv ด้วย)

หมายเหตุ: อย่าเปิด main.py พร้อมกัน เพราะกล้องตัวเดียวกันเปิดได้ทีละโปรแกรม
"""

import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

import config
import profiles
from display import ReportDrawer
from main import CameraThread
from pipeline import UniformPipeline
from zone_classifier import ZoneClassifiers
from zone_cropper import ZoneCropper

LOG_FILE = Path("logs/checks.csv")
HISTORY_SHOWN = 15
STABLE_FRAMES = 10      # ผลต้องเหมือนเดิมกี่เฟรมติดกันถึงจะบันทึกประวัติ
STATUS_THAI = {"PASS": "ผ่าน", "FAIL": "ไม่ผ่าน", "NO_PERSON": "รอผู้เข้าตรวจ"}
STATUS_EMOJI = {"PASS": "🟢", "FAIL": "🔴", "NO_PERSON": "⚪"}

st.set_page_config(page_title="ระบบตรวจการแต่งกาย", page_icon="🦺", layout="wide")


# ───────────────── ของที่โหลดครั้งเดียว (ใช้ร่วมกันทุกครั้งที่หน้าเว็บรีเฟรช) ─────────────────

@st.cache_resource(show_spinner="กำลังโหลดโมเดลหาท่าทางคน ...")
def load_cropper():
    return ZoneCropper()


@st.cache_resource(show_spinner="กำลังเปิดกล้อง ...")
def open_camera(index, size):
    return CameraThread(index, size)


def get_pipeline(profile_key, zones):
    """สร้าง pipeline ใหม่เมื่อเปลี่ยนหมวด/โซน (ไม่งั้นใช้ตัวเดิม เพื่อเก็บความจำของตัวนิ่ง)"""
    profiles.apply_profile(profile_key, zones)
    key = (profile_key, tuple(zones))
    if st.session_state.get("pipeline_key") != key:
        with st.spinner("กำลังโหลดโมเดลของหมวดนี้ ..."):
            st.session_state.pipeline = UniformPipeline(
                cropper=load_cropper(), classifiers=ZoneClassifiers())
        st.session_state.pipeline_key = key
        st.session_state.last_status = None
    return st.session_state.pipeline


def log_check(profile_key, report):
    """บันทึกผลตรวจ 1 ครั้ง (เรียกเมื่อผลเปลี่ยนเป็น PASS/FAIL)"""
    reasons = " | ".join(report.reasons)
    row = {
        "เวลา": report.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "หมวด": profiles.PROFILES[profile_key]["name"],
        "ผล": STATUS_THAI[report.status],
        "เหตุผล": reasons or "-",
    }
    st.session_state.history.insert(0, row)
    del st.session_state.history[200:]

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as f:      # utf-8-sig = เปิดใน Excel แล้วไทยไม่เพี้ยน
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    st.session_state.counts[report.status] += 1


def zone_rows(report):
    """ตารางผลแต่ละโซน"""
    rows = []
    for zone in config.ZONES:
        v = report.verdicts.get(zone)
        if v is None:
            rows.append({"โซน": config.ZONE_THAI[zone], "ผล": "-", "ที่เห็น": "-",
                         "มั่นใจ": "-", "หมายเหตุ": "รอผู้เข้าตรวจ"})
            continue
        seen = v.label_thai if v.label_thai != "-" else v.label
        rows.append({
            "โซน": config.ZONE_THAI[zone],
            "ผล": "✅ ผ่าน" if v.passed else "❌ ไม่ผ่าน",
            "ที่เห็น": seen,
            "มั่นใจ": f"{v.confidence:.0%}" if v.label != "-" else "-",
            "หมายเหตุ": v.reason or "-",
        })
    return rows


# ───────────────── สถานะของหน้าเว็บ ─────────────────

st.session_state.setdefault("history", [])
st.session_state.setdefault("counts", {"PASS": 0, "FAIL": 0, "NO_PERSON": 0})


# ───────────────── แถบซ้าย: เลือกหมวดและโซน ─────────────────

with st.sidebar:
    st.header("ตั้งค่าการตรวจ")
    profile_key = st.radio(
        "หมวดชุด", list(profiles.PROFILES),
        format_func=lambda k: profiles.PROFILES[k]["name"],
        index=list(profiles.PROFILES).index(profiles.DEFAULT_PROFILE))
    profile = profiles.PROFILES[profile_key]
    st.caption(profile["description"])

    ready = profiles.model_ready(profile_key)
    st.subheader("โซนที่ตรวจรอบนี้")
    chosen = []
    for zone in profiles.BODY_ZONES:
        info = profile["zones"][zone]
        if ready[zone]:
            if st.checkbox(info["thai"], value=True, key=f"{profile_key}_{zone}"):
                chosen.append(zone)
        else:
            st.checkbox(f"{info['thai']} — ยังไม่มีโมเดล", value=False, disabled=True,
                        key=f"{profile_key}_{zone}_missing",
                        help=f"เทรนก่อน แล้ววางโมเดลไว้ที่ {info['weights']}")

    st.divider()
    two_cam = config.SHOES_CAMERA_INDEX is not None
    st.caption(f"กล้องหลัก: หมายเลข {config.CAMERA_INDEX}"
               + (f"  •  กล้องรองเท้า: หมายเลข {config.SHOES_CAMERA_INDEX}" if two_cam else
                  "  •  โหมดกล้องเดียว"))
    running = st.toggle("▶️ เริ่มตรวจ", value=False, disabled=not chosen)
    if st.button("ล้างประวัติบนหน้าจอ"):
        st.session_state.history = []
        st.session_state.counts = {"PASS": 0, "FAIL": 0, "NO_PERSON": 0}


# ───────────────── ส่วนหัว: รอบนี้ตรวจอะไรบ้าง ─────────────────

st.title(f"ระบบตรวจการแต่งกาย — {profile['name']}")

if not chosen:
    missing = [profile["zones"][z]["thai"] for z in profiles.BODY_ZONES if not ready[z]]
    st.warning("หมวดนี้ยังไม่มีโมเดลที่พร้อมใช้เลย"
               + (f" (ยังไม่มี: {', '.join(missing)})" if missing else "")
               + "  \nต้องเก็บรูปและเทรนโมเดลก่อน ดูวิธีในกล่อง \"วิธีเพิ่มโมเดลให้หมวดนี้\" ด้านล่าง")
else:
    cols = st.columns(len(chosen))
    for col, zone in zip(cols, chosen):
        info = profile["zones"][zone]
        with col.container(border=True):
            st.markdown(f"**{info['thai']}**")
            st.caption("ผ่านถ้าเป็น: " + " / ".join(info["accepted"].values()))
            for rule in config.PAIR_RULES:
                if rule["zone"] == zone and rule["label"] in info["accepted"]:
                    st.caption("⚠️ " + rule["reason"]
                               + (" (ต้องติ๊กตรวจเสื้อด้วย)"
                                  if "needs" in rule and rule["with_zone"] not in chosen else ""))
            st.caption(f"มั่นใจขั้นต่ำ {info['min_conf']:.0%}")

with st.expander("วิธีเพิ่มโมเดลให้หมวดนี้"):
    for zone in profiles.BODY_ZONES:
        info = profile["zones"][zone]
        classes = ", ".join(f"`{c}`" for c in info["accepted"])
        status = "✅ มีโมเดลแล้ว" if ready[zone] else "⚠️ ยังไม่มีโมเดล"
        st.markdown(f"- **{info['thai']}** {status}  \n"
                    f"  รูปเทรน: `{info['data_folder']}/<คลาส>/` คลาสที่ผ่าน: {classes} "
                    f"+ `other_{zone}` (แบบที่ไม่ผ่าน)  \n"
                    f"  โมเดล: `{info['weights']}`")


# ───────────────── กลางจอ: ภาพสด + ผลตรวจ ─────────────────

left, right = st.columns([3, 2])
frame_box = left.empty()
status_box = right.empty()
table_box = right.empty()
metric_cols = right.columns(2)
pass_box, fail_box = metric_cols[0].empty(), metric_cols[1].empty()

st.subheader("ประวัติการตรวจ")
history_box = st.empty()


def show_counts_and_history():
    pass_box.metric("ผ่าน", st.session_state.counts["PASS"])
    fail_box.metric("ไม่ผ่าน", st.session_state.counts["FAIL"])
    if st.session_state.history:
        history_box.dataframe(st.session_state.history[:HISTORY_SHOWN],
                              width="stretch", hide_index=True)
    else:
        history_box.caption("ยังไม่มีประวัติ (บันทึกทุกครั้งที่ผลเปลี่ยนเป็น ผ่าน/ไม่ผ่าน)")


show_counts_and_history()

if not running:
    frame_box.info("กด ▶️ เริ่มตรวจ ที่แถบซ้ายเพื่อเปิดกล้อง")
    st.stop()

pipeline = get_pipeline(profile_key, chosen)
drawer = ReportDrawer()
try:
    camera = open_camera(config.CAMERA_INDEX, config.CAMERA_SIZE)
    shoes_camera = (open_camera(config.SHOES_CAMERA_INDEX, config.CAMERA_SIZE)
                    if config.TWO_CAMERA_MODE and "shoes" in chosen else None)
except RuntimeError as error:
    st.error(str(error))
    st.stop()

# ลูปตรวจสด: หยุดเองเมื่อผู้ใช้กดปุ่มใด ๆ บนหน้าเว็บ (Streamlit จะรันหน้าใหม่)
candidate_status, candidate_count = None, 0
while True:
    frame = camera.read()
    if frame is None:
        time.sleep(0.02)
        continue
    frame = cv2.flip(frame, 1)
    shoes_frame = shoes_camera.read() if shoes_camera else None

    report = pipeline.check(frame, shoes_frame)
    shown = drawer.draw(frame, report, shoes_frame)
    frame_box.image(shown, channels="BGR", width="stretch")

    status_box.markdown(
        f"## {STATUS_EMOJI[report.status]} {STATUS_THAI[report.status]}  \n"
        f"<span style='color:gray'>{datetime.now():%H:%M:%S}</span>",
        unsafe_allow_html=True)
    table_box.dataframe(zone_rows(report), width="stretch", hide_index=True)

    # บันทึกประวัติเมื่อผล "เปลี่ยนและนิ่งแล้ว" (ผลเดิมติดกัน STABLE_FRAMES เฟรม)
    # กันบันทึกซ้ำหลายแถวตอนคนกำลังเดินเข้ามา/ขยับตัว
    if report.status == candidate_status:
        candidate_count += 1
    else:
        candidate_status, candidate_count = report.status, 1
    if (candidate_count == STABLE_FRAMES
            and candidate_status != st.session_state.last_status):
        if candidate_status in ("PASS", "FAIL"):
            log_check(profile_key, report)
            show_counts_and_history()
        st.session_state.last_status = candidate_status
