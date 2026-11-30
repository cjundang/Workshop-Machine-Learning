# บทที่ 5 การพัฒนาและทดสอบแอปพลิเคชันการเรียนรู้ของเครื่อง

**กลุ่มผู้อ่าน** นักศึกษาเทคโนโลยีสารสนเทศชั้นปีที่ 2 ที่เขียนโปรแกรมได้และเริ่มเรียนการเรียนรู้ของเครื่อง

## บทนำ

แบบจำลองที่ประเมินแล้วใน Notebook สามารถนำมาสร้างแอปพลิเคชันได้เมื่อกำหนดวิธีรับข้อมูล เรียกทำนาย และสื่อสารผลอย่างชัดเจน ตัวอย่างเช่น ระบบประมาณราคาบ้านต้องทราบว่าความกว้างและความยาวมีหน่วยเป็นเมตร ส่วนระบบจำแนกข้อมูลเครือข่ายต้องรับคุณลักษณะที่มีชื่อและลำดับตรงกับข้อมูลฝึก หากผู้ใช้ป้อนความกว้างเป็นศูนย์ แอปควรตอบว่าค่าใดต้องแก้ หากค่าที่ป้อนถูกต้องตามรูปแบบแต่ไกลจากช่วงฝึก แอปควรสื่อสารข้อจำกัดของผลทำนาย

บทนี้ใช้สองกรณีศึกษาจากชุดปฏิบัติการที่แนบ ได้แก่ การประมาณราคาบ้านจำลองจากบทที่ 3 และการจำแนกรายการเครือข่ายจำลองจากบทที่ 4 ทั้งสองกรณีใช้หลักการรับข้อมูลดิบผ่าน Pipeline ตรวจความสอดคล้องก่อนและหลังบันทึก และทดสอบฟังก์ชันทำนายก่อนเปิดส่วนติดต่อผู้ใช้ Gradio ส่วนตัวอย่าง Iris ใน `adv_ml(1).md` สามารถใช้เป็นทางเลือกสำหรับโครงงานจำแนกหลายคลาสได้

### ผลลัพธ์การเรียนรู้

เมื่อศึกษาบทนี้แล้ว นักศึกษาสามารถ

1. อธิบายการแยกการฝึกแบบจำลองออกจากการทำนาย และกำหนดรูปแบบข้อมูลระหว่าง UI กับ Pipeline ได้
2. บันทึกและโหลด Pipeline พร้อมข้อมูลกำกับเกี่ยวกับคอลัมน์ รุ่นไลบรารี และเกณฑ์ตัดสินได้
3. สร้างฟังก์ชันทำนายที่ตรวจสอบชนิด จำนวน ค่า และหน่วยของอินพุตได้
4. เชื่อมฟังก์ชันทำนายกับ Gradio และแสดงผลให้ผู้ใช้ตีความได้
5. ทดสอบกรณีปกติ ค่าขอบเขต ข้อมูลผิดรูปแบบ และความสอดคล้องกับผลของ Pipeline โดยตรงได้

## 5.1 สถาปัตยกรรมระบบฝึกและระบบทำนาย

### 5.1.1 การฝึกแบบออฟไลน์และการทำนายออนไลน์

**การฝึกแบบออฟไลน์ (Offline Training)** เป็นกระบวนการเตรียมข้อมูล เลือกการตั้งค่า ประเมินผล และสร้าง Pipeline ที่ฝึกแล้ว การฝึกเกิดก่อนผู้ใช้ส่งคำขอ ส่วน **การทำนายออนไลน์ (Online Inference)** คือการคำนวณคำตอบเมื่อได้รับอินพุตจากผู้ใช้ คำว่าออนไลน์ในที่นี้หมายถึงทำนายเมื่อมีคำขอ แอปสามารถทำงานในเครื่องของนักศึกษาได้

| ขั้น | อินพุต | เอาต์พุตหรือหน้าที่ |
|---|---|---|
| ฝึกและประเมิน | ข้อมูลฝึก การตั้งค่าที่เลือก และแผนประเมินจากบทก่อน | Pipeline ที่ฝึกแล้ว |
| บันทึกและเริ่มแอป | Pipeline และข้อมูลกำกับรุ่น | แบบจำลองที่โหลดพร้อมทำนาย |
| รับและตรวจข้อมูล | ค่าจากแบบฟอร์ม เช่น ความกว้างและทำเล | DataFrame ตามรูปแบบที่กำหนด หรือข้อความแสดงข้อผิดพลาด |
| แปลงข้อมูลและทำนาย | DataFrame ที่ตรวจแล้ว | ราคาโดยประมาณ หรือคะแนนและป้ายคลาส |
| แสดงผล | ผลทำนายและข้อมูลประกอบ | ตัวเลขพร้อมหน่วย ป้ายคลาส และคำเตือนตามกรณี |

การแยกสองช่วงช่วยให้เวอร์ชันที่ประเมินแล้วคงที่ตลอดการใช้งาน การเปลี่ยนชนิดตัวเข้ารหัส คอลัมน์ หรือตัวตัดสินคลาสควรเกิดในกระบวนการพัฒนาและทดสอบรอบใหม่

### 5.1.2 รูปแบบข้อมูลที่ระบบตกลงใช้ร่วมกัน

รูปแบบข้อมูลหรือ **Schema** ระบุชื่อคอลัมน์ ชนิด หน่วย ขอบเขต และความหมายของค่า บ้านหนึ่งรายการใช้ `width`, `length`, `bedrooms`, `year_built` และ `location` โดยขนาดใช้เมตร จำนวนห้องนอนเป็นจำนวนเต็มบวก และทำเลเลือกจาก `urban`, `suburban` หรือ `rural` แอปเครือข่ายใช้ `feature_1` ถึง `feature_10` เป็นตัวเลขจำลองตามลำดับที่กำหนด

การระบุชื่อคอลัมน์ลดความผิดพลาดจากการสลับตำแหน่ง ตัวอย่างเช่น `width=8` และ `length=12` ให้พื้นที่ 96 ตารางเมตร แม้ผลคูณจะเท่าเดิมเมื่อสลับค่า แต่ตัวแบบยังใช้ความกว้างและความยาวเป็นคนละคุณลักษณะ และค่าทำนายอาจเปลี่ยนได้ UI จึงควรใส่ชื่อ หน่วย และคำอธิบายที่ตรงกับ Schema ส่วน `price` และ `target` เป็นคำตอบสำหรับการฝึกและประเมิน ในการทำนายจึงรับเฉพาะคอลัมน์คุณลักษณะ

## 5.2 Pipeline การทำนายและการบันทึกแบบจำลอง

### 5.2.1 ใช้การแปลงข้อมูลที่เรียนรู้จากชุดฝึก

ให้ $T_{\hat\phi}$ เป็นขั้นเตรียมข้อมูลที่เรียนรู้พารามิเตอร์ $\hat\phi$ จากข้อมูลฝึก และ $f_{\hat\theta}$ เป็นแบบจำลองที่ฝึกแล้ว การทำนายข้อมูลดิบ $\mathbf{x}$ เขียนได้เป็น

$$
\hat y=f_{\hat\theta}\bigl(T_{\hat\phi}(\mathbf{x})\bigr).
$$

หากตัวปรับสเกลเรียนรู้ค่าเฉลี่ย $\mu=10$ และส่วนเบี่ยงเบนมาตรฐาน $\sigma=2$ จากข้อมูลฝึก ค่าใหม่ $x=14$ จะถูกแปลงเป็น $z=(14-10)/2=2$ การเรียก `fit()` กับคำขอใหม่จะทำให้ค่าที่ใช้แปลงเปลี่ยนและผลของแบบจำลองไม่สอดคล้องกับที่ประเมินไว้ ดังนั้นในขั้นทำนายให้เรียก `predict()` หรือ `predict_proba()` ของ Pipeline ที่ฝึกแล้ว ตัวเติมค่าสูญหาย ตัวสร้างพื้นที่ ตัวปรับสเกล และตัวเข้ารหัสจะใช้ค่าหรือกฎเดิมโดยอัตโนมัติ

หากแบบจำลองใช้ SMOTE ให้เก็บขั้นตอนนั้นไว้ใน Pipeline สำหรับการฝึก เมื่อทำนายหนึ่งรายการ ขั้นสุ่มตัวอย่างต้องถูกข้าม จำนวนผลทำนายจึงเท่ากับจำนวนรายการที่รับเข้า สำหรับ Pipeline ของ imbalanced-learn ตัวสุ่มตัวอย่างทำงานระหว่างฝึกตามที่ศึกษาในบทที่ 4

### 5.2.2 การสร้างแบบจำลองสำหรับปฏิบัติการ

รันบล็อก Python ตามลำดับใน Notebook เดียวกันหรือรวมเป็นสคริปต์ วาง `house_data(4).csv`, `network_anomaly(4).csv`, `house_examples(1).csv` และ `network_examples(1).csv` ไว้ในไดเรกทอรีทำงาน ใช้ Python ที่มี `numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib` และ `gradio` รุ่นที่รองรับ `Blocks` ติดตั้งแพ็กเกจที่ขาดด้วย `python -m pip install numpy pandas scikit-learn xgboost joblib gradio` ในเทอร์มินัล หรือใช้คำสั่ง `%pip install` ในเซลล์ Colab แยก

ตัวอย่างสร้างโมเดลบ้านแบบเพิ่มพื้นที่จากบทที่ 3 และโมเดลเครือข่ายแบบถ่วงน้ำหนักด้วยค่าคงที่จากโน้ตบุ๊กบทที่ 5 ค่าของตัวจำแนกมาจากชุดการตั้งค่าเดิมที่แนบกับบทที่ 4 ผลการค้นหาใหม่ในบทที่ 4 อาจเลือกคนละการตั้งค่า ปฏิบัติการนี้ใช้ค่าที่ระบุเพื่อทำตามกรณีศึกษาของโน้ตบุ๊กบทที่ 5 โดยใช้เฉพาะ Development สำหรับฝึกและสร้างช่วงอ้างอิง

```python
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from xgboost import XGBClassifier

SEED = 42
THRESHOLD = 0.50
HOUSE_COLUMNS = ["width", "length", "bedrooms", "year_built", "location"]
NETWORK_COLUMNS = [f"feature_{i}" for i in range(1, 11)]
LOCATIONS = ["urban", "suburban", "rural"]

house = pd.read_csv("house_data(4).csv").drop_duplicates().reset_index(drop=True)
network = pd.read_csv("network_anomaly(4).csv")
house_dev, _, price_dev, _ = train_test_split(
    house[HOUSE_COLUMNS], house["price"], test_size=0.20, random_state=SEED,
)
network_dev, _, target_dev, _ = train_test_split(
    network[NETWORK_COLUMNS], network["target"], test_size=0.20,
    stratify=network["target"], random_state=SEED,
)

size = make_pipeline(
    SimpleImputer(strategy="median"),
    PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
    StandardScaler(),
)
numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
location = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)
house_preprocess = ColumnTransformer([
    ("size", size, ["width", "length"]),
    ("numeric", numeric, ["bedrooms", "year_built"]),
    ("location", location, ["location"]),
])
regressor = make_pipeline(house_preprocess, LinearRegression())
regressor.fit(house_dev, price_dev)

classifier = make_pipeline(
    StandardScaler(),
    XGBClassifier(
        n_estimators=132, max_depth=3, learning_rate=0.270517,
        scale_pos_weight=19, random_state=SEED, n_jobs=2, eval_metric="logloss",
    ),
)
classifier.fit(network_dev, target_dev)
```

1. ใช้รายชื่อคอลัมน์ที่กำหนดไว้สร้าง $X$ และแยกคำตอบออกเป็น $y$ การแบ่งรอบนี้กัน 20% ตามวิธีในบทก่อน ส่วน Development ที่ใช้ฝึกมีบ้าน 480 แถวหลังตัดสำเนาซ้ำ และเครือข่าย 2,400 แถว
2. สาย `size` คำนวณพื้นที่จากความกว้างและความยาวหลังเติมค่าสูญหาย ตัวเข้ารหัสทำเลทำงานอีกสายหนึ่ง `ColumnTransformer` รวมผลก่อนถดถอยเชิงเส้น ดังนั้น UI ส่งขนาดดิบเข้าไปได้
3. แบบจำลองเครือข่ายใช้การถ่วงน้ำหนักใน XGBoost การตั้งค่านี้ใช้ Pipeline ของ scikit-learn ได้เพราะไม่มี Sampler ในโมเดลที่เลือก

### 5.2.3 บันทึก โหลด และตรวจผลหลังโหลด

ควรบันทึกทั้ง Pipeline ด้วย `joblib` และเก็บข้อมูลกำกับ เช่น ลำดับคอลัมน์ หน่วย รุ่นไลบรารี เกณฑ์ตัดสิน และช่วงอ้างอิง ให้โหลดเฉพาะไฟล์ที่สร้างเองหรือมาจากแหล่งที่เชื่อถือได้ เนื่องจากการถอดข้อมูลของ Joblib สามารถเรียกโค้ดระหว่างโหลด การใช้รุ่นไลบรารีตรงกับสภาพแวดล้อมที่สร้างไฟล์ช่วยลดปัญหาความเข้ากันได้ การบันทึกรุ่นไว้ใน JSON ช่วยตรวจสอบสภาพแวดล้อม แต่ไม่ได้ยืนยันความน่าเชื่อถือของไฟล์

```python
import json
from importlib.metadata import version

import joblib


def numeric_ranges(frame):
    return {
        column: [float(frame[column].min()), float(frame[column].max())]
        for column in frame.select_dtypes(include="number").columns
    }


metadata = {
    "house_columns": HOUSE_COLUMNS,
    "network_columns": NETWORK_COLUMNS,
    "house_units": {"width": "m", "length": "m", "price": "THB"},
    "locations": LOCATIONS,
    "network_threshold": THRESHOLD,
    "threshold_rule": ">",
    "network_labels": {"0": "Normal", "1": "Anomaly"},
    "house_ranges": numeric_ranges(house_dev),
    "network_ranges": numeric_ranges(network_dev),
    "versions": {
        package: version(package)
        for package in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")
    },
}
artifact_dir = Path("chapter05_models")
artifact_dir.mkdir(exist_ok=True)
joblib.dump(regressor, artifact_dir / "house_pipeline.joblib")
joblib.dump(classifier, artifact_dir / "network_pipeline.joblib")
metadata_path = artifact_dir / "metadata.json"
metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

# โหลดไฟล์ที่เพิ่งสร้างจากการรันครั้งนี้เท่านั้น
loaded_regressor = joblib.load(artifact_dir / "house_pipeline.joblib")
loaded_classifier = joblib.load(artifact_dir / "network_pipeline.joblib")
config = json.loads(metadata_path.read_text(encoding="utf-8"))

house_probe = house_dev.head(3)
network_probe = network_dev.head(3)
np.testing.assert_allclose(
    regressor.predict(house_probe), loaded_regressor.predict(house_probe),
)
np.testing.assert_allclose(
    classifier.predict_proba(network_probe),
    loaded_classifier.predict_proba(network_probe),
)
print("Pipeline reload checks passed")
```

1. `numeric_ranges()` คำนวณค่าต่ำสุดและสูงสุดรายคอลัมน์จาก Development เพื่อใช้เป็นข้อมูลประกอบการแจ้งเตือน การบันทึกช่วงแยกช่วยให้แอปที่โหลดแล้วตรวจช่วงได้โดยไม่ต้องเปิดข้อมูลฝึก
2. `joblib.dump()` เก็บตัวแปลงและตัวประมาณร่วมกัน ส่วน JSON อ่านตรวจได้โดยตรง `network_labels` ใช้คีย์ข้อความเพราะคีย์วัตถุใน JSON เป็นข้อความ
3. `assert_allclose()` ตรวจความสอดคล้องของผลก่อนและหลังโหลดด้วยค่าคลาดเคลื่อนเชิงตัวเลขที่ยอมรับได้ ใช้ตัวอย่าง Development เพื่อตรวจการบันทึก ตัวเลขนี้จึงเป็นการทดสอบความสอดคล้องของซอฟต์แวร์และไม่ใช่คะแนนประสิทธิภาพของแบบจำลอง

## 5.3 ฟังก์ชันทำนายและการตรวจสอบอินพุต

### 5.3.1 เงื่อนไขที่ปฏิเสธและเงื่อนไขที่แจ้งเตือน

แยก **กฎความถูกต้องของอินพุต** ออกจาก **ช่วงอ้างอิงข้อมูลฝึก** เช่น ความกว้างต้องมากกว่าศูนย์และเป็นจำนวนจริงจำกัด ขนาด 20 เมตรอาจเป็นอินพุตที่มีความหมายแม้เกินช่วงของบ้านฝึก ระบบสามารถคำนวณผลพร้อมคำเตือนว่าคำตอบมีข้อจำกัดด้านการนำไปใช้กับข้อมูลนอกช่วงฝึก

ถ้าชุดฝึกมีค่าต่ำสุด $a_j$ และสูงสุด $b_j$ สำหรับคอลัมน์ $j$ รายการของคอลัมน์ที่เกินช่วงคือ

$$
W(\mathbf{x})=\{j:x_j<a_j\ \text{หรือ}\ x_j>b_j\}.
$$

การตรวจนี้พิจารณาทีละคอลัมน์ หากอินพุตผ่านทุกช่วง ก็ยังอาจมีการจับคู่ค่าที่ไม่เคยพบ เช่น บ้านที่กว้างใกล้ค่าสูงสุดและยาวใกล้ค่าสูงสุดพร้อมกัน จึงใช้คำเตือนนี้เป็นตัวช่วยอ่านผล และประเมินความครอบคลุมของข้อมูลจากหลักฐานอื่นร่วมด้วย

### 5.3.2 แปลงคะแนนเป็นป้ายกำกับ

แอปเครือข่ายคืนคะแนนคลาสบวก $s$ และใช้กฎ $\hat y=\mathbf{1}\{s>0.50\}$ ซึ่งกำหนดค่าเท่ากับ 0.50 ให้เป็นคลาสปกติตามกฎที่ใช้ในบทที่ 4 หากโมเดลให้คะแนน 0.73 จะได้ป้าย `Anomaly` คะแนนดังกล่าวควรแสดงเป็นคะแนนจากโมเดล การตีความเป็นความน่าจะเป็นต่อเหตุการณ์จริงต้องมีการสอบเทียบและตรวจจากข้อมูลที่เหมาะสม โดยเฉพาะเมื่อโมเดลใช้การถ่วงน้ำหนักคลาส

```python
def finite_number(value, label):
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label}: กรุณาระบุตัวเลข")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label}: กรุณาระบุตัวเลข") from error
    if not np.isfinite(number):
        raise ValueError(f"{label}: ค่าต้องเป็นจำนวนจำกัด")
    return number


def range_message(row, ranges):
    outside = [
        column for column, (low, high) in ranges.items()
        if not low <= row[column].iat[0] <= high
    ]
    if outside:
        return "นอกช่วงข้อมูลฝึก: " + ", ".join(outside)
    return "อยู่ในช่วงรายคอลัมน์ของข้อมูลฝึก"


def predict_house(width, length, bedrooms, year_built, location):
    w = finite_number(width, "ความกว้าง (เมตร)")
    length_m = finite_number(length, "ความยาว (เมตร)")
    b = finite_number(bedrooms, "จำนวนห้องนอน")
    year = finite_number(year_built, "ปีที่สร้าง")
    if w <= 0 or length_m <= 0:
        raise ValueError("ความกว้างและความยาวต้องมากกว่า 0 เมตร")
    if not b.is_integer() or b < 1:
        raise ValueError("จำนวนห้องนอนต้องเป็นจำนวนเต็มบวก")
    if not year.is_integer() or not 1800 <= year <= 2026:
        raise ValueError("ปีที่สร้างต้องเป็น ค.ศ. ระหว่าง 1800 ถึง 2026")
    if location not in config["locations"]:
        raise ValueError("กรุณาเลือกทำเลจากรายการ")
    row = pd.DataFrame(
        [[w, length_m, int(b), int(year), location]],
        columns=config["house_columns"],
    )
    return float(loaded_regressor.predict(row)[0]), range_message(
        row, config["house_ranges"],
    )


def network_label(score):
    label_id = int(score > config["network_threshold"])
    return config["network_labels"][str(label_id)]


def predict_network(*values):
    columns = config["network_columns"]
    if len(values) != len(columns):
        raise ValueError(f"ต้องระบุคุณลักษณะ {len(columns)} ค่า")
    numbers = [finite_number(value, name) for name, value in zip(columns, values)]
    row = pd.DataFrame([numbers], columns=columns)
    positive_index = list(loaded_classifier.classes_).index(1)
    score = float(loaded_classifier.predict_proba(row)[0, positive_index])
    return network_label(score), score, range_message(row, config["network_ranges"])
```

1. `finite_number()` ตรวจค่าขาดหาย ค่าตรรกะ ข้อความที่แปลงไม่ได้ NaN และอนันต์ การตรวจที่ฟังก์ชันทำให้กฎเดียวกันทำงานทั้งเมื่อเรียกจาก UI และเมื่อเรียกจากการทดสอบ
2. `predict_house()` ตรวจความหมายของขนาด จำนวนห้อง และปี ขอบเขต 1800–2026 เป็นขอบเขตของกิจกรรมจำลองนี้ ส่วนค่าที่เกินช่วงจริงของ Development จะแสดงคำเตือนแยกต่างหาก
3. ตัวเข้ารหัสใน Pipeline รองรับหมวดหมู่ใหม่ แต่แอปจำกัดทำเลให้ตรงกับตัวเลือกที่อธิบายแก่ผู้ใช้ การกำหนดรายการที่ยอมรับจึงเป็นการตัดสินใจระดับแอปพลิเคชัน
4. `predict_network()` ตรวจจำนวนอินพุตก่อนจับคู่กับชื่อคอลัมน์ และหาตำแหน่งคอลัมน์คะแนนคลาส 1 จาก `classes_` จากนั้นแปลงคะแนนด้วยฟังก์ชันกฎตัดสินแยก เพื่อทดสอบกรณีเท่ากับเกณฑ์ได้โดยไม่ต้องสร้างโมเดลจำลองเพิ่ม

## 5.4 การพัฒนาส่วนติดต่อผู้ใช้ด้วย Gradio

Gradio เชื่อมองค์ประกอบรับค่ากับฟังก์ชัน Python เมื่อผู้ใช้กดปุ่ม `click()` ส่งค่าเข้าฟังก์ชันตามลำดับรายการ `inputs` และนำผลลัพธ์กลับไปแสดงตามลำดับ `outputs` ดังนั้นทั้งจำนวนและลำดับต้องตรงกับฟังก์ชัน เช่น ผลของ `predict_network()` เป็นป้ายคลาส คะแนน และคำอธิบายช่วง ตามลำดับ

```python
import gradio as gr


def house_ui(*values):
    try:
        return predict_house(*values)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def network_ui(*values):
    try:
        return predict_network(*values)
    except ValueError as error:
        raise gr.Error(str(error)) from error


with gr.Blocks(title="ปฏิบัติการ Machine Learning") as demo:
    gr.Markdown("# แอปทำนายจากข้อมูลจำลอง")
    with gr.Tab("ราคาบ้าน"):
        house_inputs = [
            gr.Number(value=8, label="ความกว้าง (เมตร)"),
            gr.Number(value=12, label="ความยาว (เมตร)"),
            gr.Number(value=3, label="จำนวนห้องนอน"),
            gr.Number(value=2016, label="ปีที่สร้าง (ค.ศ.)"),
            gr.Dropdown(config["locations"], value="urban", label="ทำเล"),
        ]
        estimate = gr.Number(label="ราคาจำลองโดยประมาณ (บาท)")
        house_range = gr.Textbox(label="ช่วงอ้างอิง")
        gr.Button("ทำนายราคา").click(
            house_ui, inputs=house_inputs, outputs=[estimate, house_range],
        )
    with gr.Tab("จำแนกข้อมูลเครือข่าย"):
        network_inputs = [
            gr.Number(value=float(network_dev[column].median()), label=column)
            for column in config["network_columns"]
        ]
        predicted_class = gr.Textbox(label="คลาสที่ทำนาย")
        model_score = gr.Number(label="คะแนนคลาสผิดปกติ")
        network_range = gr.Textbox(label="ช่วงอ้างอิง")
        gr.Button("จำแนก").click(
            network_ui, inputs=network_inputs,
            outputs=[predicted_class, model_score, network_range],
        )
```

1. `gr.Number` ทำให้ผู้ใช้ทราบว่าช่องรับค่าตัวเลข ส่วน `gr.Dropdown` สอดคล้องกับหมวดทำเลที่แอปยอมรับ กฎฝั่งฟังก์ชันยังตรวจค่าทุกครั้งก่อนเรียกแบบจำลอง
2. ฟังก์ชัน `house_ui()` และ `network_ui()` เปลี่ยน `ValueError` จากอินพุตเป็นข้อความที่ UI แสดงได้ การแยกส่วนนี้ทำให้ทดสอบตรรกะทำนายโดยตรงได้โดยไม่ต้องเปิดเว็บ
3. `Blocks` นิยามหน้าและการเชื่อมปุ่ม บล็อกนี้ยังไม่เริ่มให้บริการ ให้รันการทดสอบในหัวข้อต่อไปก่อน เมื่อรันบนเครื่องของตนเองให้ใช้ `demo.launch(share=False)` แล้วเปิดที่อยู่ในเครื่องที่ Gradio แสดง สำหรับ Colab ให้ทดสอบฟังก์ชันโดยตรงได้ใน Notebook หากต้องใช้ลิงก์ชั่วคราวของ Gradio ให้ตระหนักว่าผู้ที่มีลิงก์สามารถเข้าถึงแอปได้ และใช้เฉพาะข้อมูลจำลองในกิจกรรมนี้ ปิดเซิร์ฟเวอร์ด้วย `demo.close()` เมื่อเสร็จ

## 5.5 การทดสอบแอปพลิเคชันและข้อจำกัด

### 5.5.1 ระบุผลที่คาดหวังก่อนรัน

การเปิดหน้าเว็บได้ตรวจเพียงการเริ่มต้น UI การทดสอบที่มีประโยชน์ควรตรวจให้ครบทั้งอินพุตที่รับได้ การปฏิเสธอินพุตผิด และความสอดคล้องของฟังก์ชันกับ Pipeline โดยตรง ตัวอย่างไฟล์ `house_examples(1).csv` และ `network_examples(1).csv` มีอินพุตแต่ไม่มีคำตอบจริง จึงใช้ตรวจการเดินทางของข้อมูลผ่านฟังก์ชันและแบบจำลองได้ ผลผ่านไม่ได้บอกว่าโมเดลมี Accuracy หรือ MAE เท่าใด

| กรณี | ผลที่คาดหวัง |
|---|---|
| ข้อมูลบ้านและเครือข่ายจาก CSV ตัวอย่าง | จำนวนผลตรงกับจำนวนแถว และคะแนนหรือราคาตรงกับ Pipeline โดยตรง |
| ขนาดบ้านเป็นศูนย์หรือติดลบ | ปฏิเสธก่อนทำนาย |
| จำนวนห้องนอน 2.5 หรือปีนอกขอบเขต | ปฏิเสธพร้อมข้อความที่ระบุปัญหา |
| ค่า NaN, อนันต์ หรือจำนวนคุณลักษณะไม่ครบ | ปฏิเสธก่อนทำนาย |
| คะแนนเท่ากับ 0.50 หรือสูงกว่าเล็กน้อย | ได้ Normal หรือ Anomaly ตามกฎ |
| ขนาดบ้านที่ถูกต้องแต่เกินช่วงฝึก | คืนผลและระบุคอลัมน์ที่เกินช่วง |

```python
def expect_invalid(function, *values):
    try:
        function(*values)
    except ValueError:
        return
    raise AssertionError("คาดว่าแอปจะปฏิเสธอินพุตนี้")


house_examples = pd.read_csv("house_examples(1).csv")[config["house_columns"]]
network_examples = pd.read_csv("network_examples(1).csv")[config["network_columns"]]

house_results = [
    predict_house(*row) for row in house_examples.itertuples(index=False, name=None)
]
network_results = [
    predict_network(*row) for row in network_examples.itertuples(index=False, name=None)
]
np.testing.assert_allclose(
    [result[0] for result in house_results],
    loaded_regressor.predict(house_examples),
)
positive_index = list(loaded_classifier.classes_).index(1)
direct_scores = loaded_classifier.predict_proba(network_examples)[:, positive_index]
np.testing.assert_allclose([result[1] for result in network_results], direct_scores)
assert [result[0] for result in network_results] == [
    "Anomaly" if score > 0.50 else "Normal" for score in direct_scores
]

for invalid_house in [
    (0, 12, 3, 2020, "urban"),
    (-8, 12, 3, 2020, "urban"),
    (8, 12, 2.5, 2020, "urban"),
    (8, 12, 3, 2027, "urban"),
    (np.nan, 12, 3, 2020, "urban"),
    (8, 12, 3, 2020, "other"),
]:
    expect_invalid(predict_house, *invalid_house)

expect_invalid(predict_network, *([0.0] * 9))
expect_invalid(predict_network, *([None] + [0.0] * 9))
expect_invalid(predict_network, *([np.inf] + [0.0] * 9))
expect_invalid(predict_network, *(["abc"] + [0.0] * 9))
assert network_label(0.50) == "Normal"
assert network_label(0.5001) == "Anomaly"
assert np.isfinite(predict_house(8, 12, 1, 1800, "urban")[0])
assert "นอกช่วงข้อมูลฝึก" in predict_house(500, 12, 3, 2020, "urban")[1]
assert "นอกช่วงข้อมูลฝึก" in predict_network(*([1e6] * 10))[2]

print(f"Consistency verified: {len(house_results)} house and "
      f"{len(network_results)} network examples")
print("Invalid input, boundary and range checks passed")
```

1. `itertuples(index=False, name=None)` ส่งค่าทีละแถวตามลำดับคอลัมน์ที่จัดไว้ เปรียบเทียบผลแอปกับการส่ง DataFrame ทั้งชุดเข้า Pipeline โดยตรง เพื่อจับความผิดพลาดเมื่อสร้างแถวหรือสลับคอลัมน์
2. `expect_invalid()` กำหนดให้กรณีทดสอบผ่านเฉพาะเมื่อฟังก์ชันยก `ValueError` หากฟังก์ชันรับข้อมูลผิดเงื่อนไขโดยไม่แจ้ง โปรแกรมทดสอบจะหยุดด้วย `AssertionError`
3. การทดสอบปี 1800 ตรวจว่าค่าขอบล่างตามกฎเข้าใช้งานได้ ส่วน 2027 ตรวจการปฏิเสธเกินขอบบน การทดสอบคะแนน 0.50 ตรวจพฤติกรรมที่มีโอกาสไม่ปรากฏใน CSV ตัวอย่าง
4. ไฟล์ `application_test_results(1).csv` รายงานผลผ่านของโน้ตบุ๊กเดิม 10 กรณี เช่น ค่าติดลบ ทำเลที่ไม่รู้จัก ความสอดคล้องของคะแนน และการเตือนนอกช่วง ส่วนบล็อกในบทเพิ่มการตรวจขอบเขตปี จำนวนคอลัมน์ ข้อความ และอนันต์

หากใช้สคริปต์ในเครื่อง ให้เริ่มแอปหลังบล็อกทดสอบจากคอนโซล Python หรือเพิ่มบรรทัดต่อไปนี้ท้ายสคริปต์

```python
demo.launch(share=False)
```

**ผลจากการรันโค้ดในบท** การโหลดกลับให้ผลตรงกับก่อนบันทึก และผลจากฟังก์ชันตรงกับ Pipeline โดยตรงสำหรับบ้าน 5 แถวและเครือข่าย 5 แถว การเรียกผ่าน Gradio ในเครื่องด้วยบ้านขนาด 8 × 12 เมตร มี 3 ห้องนอน สร้างปี 2016 และทำเล urban ได้ราคาจำลองประมาณ 2,267,120 บาท ส่วนเวกเตอร์เครือข่ายที่มีศูนย์ทั้งสิบค่าได้คลาส Normal และคะแนนประมาณ 0.0178 ตัวอย่างสองรายการนี้ใช้ตรวจเส้นทางจาก UI ไปถึงผลทำนาย ค่าทำนายอาจต่างเล็กน้อยเมื่อเปลี่ยนรุ่นไลบรารี

### 5.5.2 การสื่อสารข้อจำกัดของผล

ความสอดคล้องของ Pipeline เป็นสมบัติของระบบซอฟต์แวร์ ส่วนความแม่นยำเป็นสมบัติที่ต้องวัดจากชุดประเมินที่เหมาะสม แอปราคาบ้านและข้อมูลเครือข่ายในบทสร้างจากข้อมูลจำลอง จึงเหมาะสำหรับศึกษาวิธีเชื่อมโปรแกรมและตีความผล องค์ประกอบอย่างการเปลี่ยนรูปแบบข้อมูลตามเวลาและการเก็บคุณลักษณะในระบบจริงอาจทำให้คะแนนเปลี่ยนได้

เมื่อทบทวนระบบหลังใช้งาน สามารถบันทึกเวลาทำนาย จำนวนข้อผิดพลาด และสัดส่วนอินพุตที่อยู่นอกช่วงโดยไม่จำเป็นต้องเก็บเนื้อหาอินพุตทั้งหมด ตัวอย่าง หาก 25 จาก 500 คำขออยู่นอกช่วง สัดส่วนเท่ากับ $25/500=0.05$ ค่า 5% ใช้ตั้งคำถามเรื่องความครอบคลุมของข้อมูลหรือหน่วยที่ผู้ใช้กรอก ส่วนการวัด F1 หรือ MAE ภายหลังต้องมีคำตอบจริงประกอบ

## 5.6 โครงงานบูรณาการและการใช้ Generative AI

เลือกหนึ่งกรณีจาก Iris Classifier แอปประมาณราคาบ้านจำลอง หรือแอปจำแนกเครือข่ายจำลอง แล้วอธิบายเส้นทางข้อมูลตั้งแต่แบบฟอร์มจนถึงผลทำนาย สำหรับ Iris ใช้ความกว้างและความยาวของกลีบเลี้ยงและกลีบดอก หน่วยเซนติเมตร เมื่อโมเดลคืนค่าสามคลาสให้แม็ปรหัสเป็นชื่อสายพันธุ์ตามข้อมูลฝึกและตรวจว่าลำดับชื่อถูกต้อง

| งาน | หลักฐานที่ควรส่ง |
|---|---|
| กำหนดโจทย์และข้อมูล | นิยามอินพุต เป้าหมาย หน่วย และข้อมูลที่พร้อมเมื่อทำนาย |
| สร้างและประเมินโมเดล | คะแนนแบบจำลองฐานและแบบที่เลือก พร้อมอธิบายวิธีแบ่งข้อมูลและตัวชี้วัด |
| สร้างแอป | Pipeline ที่โหลดใช้งานได้ ฟังก์ชันทำนาย และ UI ที่แสดงผลพร้อมหน่วยหรือคลาส |
| ทดสอบและสื่อสารข้อจำกัด | ตารางอินพุต ผลคาดหวัง ผลจริง และข้อจำกัดของข้อมูล |
| อธิบายการใช้ Generative AI | ระบุส่วนที่ AI ช่วยร่าง วิธีตรวจสอบ และสิ่งที่แก้หลังทดสอบจริง |

ตัวอย่างการใช้ Generative AI คือขอให้ช่วยเพิ่มตัวอย่างในหน้า Gradio จาก CSV พร้อมระบุชื่อและลำดับคอลัมน์ แล้วตรวจทีละกรณีว่าปุ่มส่งอินพุตตรงกับ Schema นักศึกษาควรเขียนผลที่คาดหวังก่อนรัน โดยเฉพาะกรณีขอบเขต เช่น ขนาดศูนย์ ค่า NaN และคะแนนเท่ากับเกณฑ์ การรันโค้ดและอธิบายเหตุผลของผลที่ได้เป็นส่วนหนึ่งของหลักฐานการเรียนรู้

## สรุปท้ายบท

แอปการเรียนรู้ของเครื่องเชื่อมแบบจำลองที่ฝึกแล้วกับการใช้งานผ่าน Schema, Pipeline และฟังก์ชันทำนาย การฝึกและเลือกแบบจำลองทำก่อนเริ่มให้บริการ ส่วนแอปตรวจข้อมูลและใช้ขั้นแปลงที่บันทึกไว้เพื่อคืนคำตอบ การทดสอบควรตรวจทั้งพฤติกรรมเมื่ออินพุตผิด ค่าขอบเขต และผลเทียบกับ Pipeline โดยตรง พร้อมสื่อสารข้อจำกัดของข้อมูลที่ใช้ฝึกและประเมิน

## แบบฝึกหัดท้ายบท

1. กำหนด Schema ของแอปจำแนก Iris ระบุชื่อ หน่วย ชนิด และจำนวนค่าที่รับ จากนั้นอธิบายผลที่อาจเกิดเมื่อป้อนมิลลิเมตรในช่องที่กำหนดให้เป็นเซนติเมตร
2. ตัวปรับสเกลเรียนรู้ $\mu=50$ และ $\sigma=5$ จงคำนวณค่าที่แปลงแล้วเมื่อผู้ใช้ป้อน 45 และ 62 เหตุใดจึงต้องใช้ $\mu$ และ $\sigma$ เดิมทุกครั้ง
3. แอปเครือข่ายได้คะแนน 0.49, 0.50 และ 0.51 จงหาป้ายคลาสตามกฎในบท แล้วเขียนคำสั่งทดสอบที่ตรวจสามกรณีนี้
4. สมมติ Pipeline บ้านรับทำเลใหม่ได้ แต่ UI รับเพียงสามหมวด จงอธิบายว่าควรเพิ่มกรณีทดสอบใดบ้างหากปรับนโยบายให้ UI รับทำเลใหม่และแสดงคำเตือน
5. เขียนตารางทดสอบอย่างน้อยห้ากรณีสำหรับแอปที่เลือกในโครงงาน ให้มีกรณีปกติ ขอบเขต ข้อมูลผิดรูปแบบ นอกช่วงฝึก และตรวจความสอดคล้องกับ Pipeline
6. ให้ Generative AI ร่างโค้ดอ่านไฟล์ตัวอย่างเข้า UI และอธิบายด้วยตนเองว่าตรวจหน่วย ลำดับคอลัมน์ และผลจริงอย่างไร

## เอกสารและชุดข้อมูลที่ใช้จัดทำบท

- `adv_ml(1).md` กรอบสถาปัตยกรรม Pipeline การบันทึกแบบจำลอง การตรวจอินพุต Gradio และโครงงานบูรณาการ
- `05_application(1).ipynb` กรณีศึกษาการทำนายราคาบ้านและการจำแนกข้อมูลเครือข่ายจำลอง
- `house_data(4).csv` และ `network_anomaly(4).csv` ข้อมูลจำลองสำหรับสร้าง Pipeline ที่ใช้สาธิต
- `house_examples(1).csv`, `network_examples(1).csv` และ `application_test_results(1).csv` อินพุตตัวอย่างและผลทดสอบเดิม
