# ระบบตรวจการแต่งกายนักศึกษา

โปรเจ็ควิชา Computer Vision ใช้กล้องดูว่าคนที่ยืนอยู่แต่งกายถูกระเบียบไหม
โดยแยกดูทีละส่วน คือ ศีรษะ เสื้อ กางเกง/กระโปรง และรองเท้า แล้วบอกว่าผ่านหรือไม่ผ่าน พร้อมเหตุผล

## ทำงานยังไง

1. ใช้ YOLOv8-pose หาตัวคน แล้วตัดภาพออกเป็น 4 ส่วน
2. ส่งแต่ละส่วนเข้าโมเดล YOLOv8-cls ของตัวเอง ว่าใส่อะไรอยู่
3. โหวตจาก 7 เฟรมล่าสุด ผลจะได้ไม่กะพริบ
4. ผ่านครบทุกส่วนถึงจะผ่าน ถ้ามองไม่เห็นหรือไม่มั่นใจ ให้ไม่ผ่านไว้ก่อน

ใช้กล้องตัวเดียวก็ได้ หรือใช้ 2 ตัว โดยให้อีกตัวดูรองเท้าอย่างเดียว

## ติดตั้ง

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

ลองรันเทสต์ก่อนได้ ไม่ต้องมีกล้องหรือโมเดล

```
python uniform_pipeline/test_pipeline.py
```

## เตรียมโมเดล

ในนี้ไม่มีรูปเทรนและไฟล์โมเดล เพราะรูปบางส่วนเป็นรูปคนจริง ถ้าจะใช้ต้องเทรนเอง

1. ใส่รูปใน `data/<ส่วน>_raw/<คลาส>/` เช่น `data/upper_raw/white_long/`
2. แบ่งข้อมูลแล้วเทรนทีละส่วน (`head`, `upper`, `lower`, `shoes`)

```
python shirt_classifier/split_dataset_upper.py
python shirt_classifier/train_cls_upper.py
```

ก่อนเทรนให้แก้ `DATA_DIR` ใน `train_cls_*.py` ให้ตรงกับโฟลเดอร์ที่แบ่งไว้ เช่น `data/upper_cls`
เทรนเสร็จจะได้โมเดลใหม่ที่ `runs/classify/<ส่วน>_cls_new/` ถ้าจะใช้ให้แก้ `CLASSIFIER_WEIGHTS` ใน `uniform_pipeline/config.py`

ชื่อคลาสที่ใช้ดูได้ใน `uniform_pipeline/config.py`

## เปิดใช้งาน

ตั้งหมายเลขกล้องใน `uniform_pipeline/config.py` ก่อน ถ้ามีกล้องตัวเดียวให้ตั้ง `SHOES_CAMERA_INDEX = None`
ถ้าไม่รู้ว่ากล้องไหนหมายเลขอะไร รัน `python uniform_pipeline/list_cameras.py`

แบบแดชบอร์ด:

```
python -m streamlit run uniform_pipeline/dashboard.py
```

แบบเต็มจอ:

```
python uniform_pipeline/main.py
```

กด `q` ออก, `c` บันทึกภาพที่ตัด, `a` บันทึกเองทุก 5 วินาที

## ที่ยังทำไม่เสร็จ

- เสื้อแขนสั้นกับแขนยาวยังสลับกันอยู่ และฮิญาบจากกล้องจริงยังทายไม่ค่อยถูก
- ถ้ามีเสื้อแขวนอยู่ในฉาก บางทีระบบมองเป็นคน ควรเก็บออกก่อน
- เท้าเปล่ายังถูกทายเป็นรองเท้าได้
- หมวดชุดไซต์งานกับชุดห้องผ่าตัดมีแค่โครง ยังไม่มีโมเดล

## ข้อมูลที่ใช้

รูปเทรนส่วนหนึ่งมาจาก [Fashionpedia](https://huggingface.co/datasets/detection-datasets/fashionpedia) (CC BY 4.0)
ที่เหลือเก็บเอง

รายละเอียดของโค้ดแต่ละไฟล์อยู่ใน [uniform_pipeline/README.md](uniform_pipeline/README.md)
