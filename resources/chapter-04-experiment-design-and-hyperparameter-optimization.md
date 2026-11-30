# บทที่ 4 การออกแบบการทดลองและการปรับไฮเปอร์พารามิเตอร์

**กลุ่มผู้อ่าน** นักศึกษาเทคโนโลยีสารสนเทศชั้นปีที่ 2 ที่เขียนโปรแกรมได้และเริ่มเรียนการเรียนรู้ของเครื่อง

## บทนำ

ในบทที่ 2 นักศึกษาได้ฝึกแบบจำลองจำแนกประเภทและเปรียบเทียบผลโดยใช้ชุดตรวจสอบ ส่วนบทที่ 3 แสดงว่าการเพิ่มคุณลักษณะเพียงหนึ่งคอลัมน์สามารถเปลี่ยนความคลาดเคลื่อนของแบบจำลองถดถอยได้ เมื่อมีทางเลือกหลายอย่าง เช่น จำนวนต้นไม้ ความลึก อัตราการเรียนรู้ และวิธีจัดการคลาสไม่สมดุล ผู้พัฒนาต้องกำหนดว่าจะค้นหาค่าใด ใช้ข้อมูลชุดใดตัดสิน และจะรายงานผลอย่างไร เพื่อให้คะแนนหลังปรับแต่งยังมีความหมายกับข้อมูลใหม่

บทนี้ใช้ XGBoost บนข้อมูลเครือข่ายจำลองชุดเดียวกับบทที่ 2 เป็นกรณีศึกษาหลัก นักศึกษาจะเขียนโปรแกรมเปรียบเทียบการตั้งค่าอ้างอิง การค้นหาด้วยมือ Grid Search, Random Search และ Optuna จากนั้นขยายการค้นหาจากตัวแบบไปสู่ Pipeline ที่รวมการจัดการคลาสไม่สมดุล และประเมินขั้นสุดท้ายด้วยชุดทดสอบที่กันไว้

### ผลลัพธ์การเรียนรู้

เมื่อศึกษาบทนี้แล้ว นักศึกษาสามารถ

1. แยกพารามิเตอร์ที่เรียนรู้ระหว่างฝึกจากไฮเปอร์พารามิเตอร์ที่กำหนดกระบวนการฝึก
2. กำหนดขอบเขตค้นหา ตัวชี้วัด ทิศทางการค้นหา และงบการทดลองให้สอดคล้องกับโจทย์
3. เขียน Objective Function ของ Optuna และอ่านผลของ Trial, Study และประวัติการค้นหา
4. ใช้ Cross-validation และ Pipeline เพื่อฝึกขั้นตอนเตรียมข้อมูลภายในแต่ละ Fold
5. เลือกการตั้งค่าจากชุดตรวจสอบ ฝึกใหม่บนข้อมูลชุดพัฒนา และรายงานผลชุดทดสอบอย่างถูกต้อง

## 4.1 พารามิเตอร์ ไฮเปอร์พารามิเตอร์ และความซับซ้อน

### 4.1.1 ค่าที่เรียนรู้และค่าที่กำหนดกระบวนการฝึก

ในสมการถดถอย $\hat y=\beta_0+\beta_1x$ ค่า $\beta_0$ และ $\beta_1$ คือ **พารามิเตอร์ของแบบจำลอง (Model Parameters)** เพราะประมาณจากข้อมูลฝึก สำหรับต้นไม้ เงื่อนไขแบ่งที่เรียนรู้ เช่น `feature_3 <= 0.72` และค่าคำตอบในใบเป็นค่าที่ได้จากการฝึกเช่นกัน ส่วนค่าที่กำหนดล่วงหน้า เช่น ความลึกสูงสุดหรือจำนวนต้นไม้ เรียกว่า **ไฮเปอร์พารามิเตอร์ (Hyperparameters)** โปรแกรมค้นหาค่าเหล่านี้ได้โดยทดลองฝึกและประเมินหลายครั้ง โดยแยกชุดข้อมูลและบทบาทของแต่ละคะแนนอย่างชัดเจน

| ตัวอย่าง | ประเภท | ผลต่อการทดลอง |
|---|---|---|
| ค่าสัมประสิทธิ์ $\beta_j$ | พารามิเตอร์ | ประมาณใหม่เมื่อข้อมูลฝึกเปลี่ยน |
| จุดแบ่งและค่าที่ใบของต้นไม้ | พารามิเตอร์ที่เรียนรู้ | เปลี่ยนตามตัวอย่างและการตั้งค่าที่ใช้ฝึก |
| `max_depth` | ไฮเปอร์พารามิเตอร์ | จำกัดความลึกและความละเอียดที่ต้นไม้แทนได้ |
| `learning_rate` | ไฮเปอร์พารามิเตอร์ | กำหนดขนาดการปรับคะแนนของต้นไม้แต่ละรอบ |
| `n_estimators` | ไฮเปอร์พารามิเตอร์ | กำหนดจำนวนรอบเพิ่มต้นไม้ในตัวอย่าง XGBoost บทนี้ |

แบบจำลองที่เรียบง่ายเกินไปอาจพลาดโครงสร้างสำคัญ (Underfitting) ส่วนแบบจำลองยืดหยุ่นมากอาจเรียนรู้รายละเอียดที่เกิดเฉพาะในชุดฝึก (Overfitting) เช่น เมื่อเพิ่มความลึกจาก 2 เป็น 8 ต้นไม้อาจแยกกลุ่มย่อยได้มากกว่า คะแนนฝึกอาจเพิ่มขึ้นแม้ว่าคะแนนตรวจสอบลดลง อัตราการเรียนรู้และจำนวนต้นไม้ยังสัมพันธ์กัน การลดอัตราการเรียนรู้อาจต้องเพิ่มจำนวนรอบเพื่อให้โมเดลปรับค่าทำนายได้เพียงพอ การประเมินจึงควรพิจารณาค่าร่วมกันภายใต้งบที่กำหนด

### 4.1.2 การค้นหาเป็นการตัดสินใจสองระดับ

ให้ $\lambda$ เป็นชุดไฮเปอร์พารามิเตอร์ และ $\hat\theta(\lambda)$ เป็นพารามิเตอร์ที่ได้เมื่อฝึกด้วยการตั้งค่านั้น กระบวนการเขียนได้เป็น

$$
\hat\theta(\lambda)=\operatorname{Fit}(D_{\mathrm{train}};\lambda),
\qquad
\hat\lambda\in\arg\max_{\lambda\in\mathcal H_{\mathrm{tried}}}
S\bigl(D_{\mathrm{val}},f_{\hat\theta(\lambda),\lambda}\bigr).
$$

สมการแรกคือการฝึกแบบจำลองหนึ่งครั้ง สมการที่สองคือการเลือกจากเซตการตั้งค่าที่ทดลองจริง $\mathcal H_{\mathrm{tried}}$ โดยใช้คะแนน $S$ ในบทนี้ใช้ F1 ของคลาสผิดปกติ สมการสามารถเปลี่ยนเป็น $\arg\min$ เมื่อต้องการลดตัวชี้วัด เช่น RMSE ของราคาบ้าน ตัวอย่าง หากความลึก 2, 4 และ 6 ให้ F1 เท่ากับ 0.64, 0.71 และ 0.68 จะเลือกความลึก 4 จากสามค่าที่ทดลอง คำตอบนี้ยังขึ้นกับช่วงค้นหา ชุดแบ่ง และงบการทดลอง

## 4.2 กลยุทธ์การค้นหาและการกำหนดงบ

| วิธี | วิธีเสนอการตั้งค่า | ลักษณะการใช้งาน |
|---|---|---|
| Manual Search | ผู้ทดลองระบุค่าที่ต้องการตรวจเอง | เหมาะเริ่มจากสมมติฐานที่อธิบายได้ เช่น เปลี่ยนความลึกทีละค่า |
| Grid Search | ทดลองทุกชุดค่าบนตารางที่กำหนด | เหมาะเมื่อมีเพียงไม่กี่ค่าและต้องการเห็นผลของทุกคู่ |
| Random Search | สุ่มชุดค่าตามการกระจายหรือรายการที่ระบุ | ควบคุมจำนวนชุดค่าที่ทดลองได้เมื่อขอบเขตมีหลายมิติ |
| TPE | ใช้คะแนนจากการทดลองก่อนหน้าเพื่อช่วยเสนอค่าถัดไปหลังช่วงเริ่มต้น | จัดสรรการค้นหาโดยอาศัยประวัติและยังต้องกำหนดช่วง ค่าเริ่มต้น และงบ |

ถ้า Grid มีความลึก 3 ค่า อัตราการเรียนรู้ 4 ค่า และจำนวนต้นไม้ 5 ค่า จะมี $3\times4\times5=60$ การตั้งค่า เมื่อใช้ 3-fold CV จะเกิดการฝึก $60\times3=180$ ครั้งสำหรับให้คะแนน และอาจมีการฝึกใหม่อีกครั้งสำหรับการตั้งค่าที่เลือก เวลาโดยประมาณจึงสัมพันธ์กับจำนวนการตั้งค่า จำนวน Fold และต้นทุนต่อการฝึก หากต้องเปรียบเทียบประสิทธิภาพของวิธีค้นหา ควรบันทึกทั้งจำนวน Trial จำนวนครั้งที่ฝึก ช่วงค้นหา และเวลาบนสภาพแวดล้อมเดียวกัน ปฏิบัติการนี้ใช้งบต่างกันเพื่อสาธิตการทำงานของแต่ละวิธี ผลจึงบอกว่าการตั้งค่าใดให้คะแนนเท่าใดภายใต้การทดลองที่ระบุ

Tree-structured Parzen Estimator (TPE) ใช้ประวัติแบ่งค่าที่เคยทดลองตามคุณภาพของคะแนน แล้วประมาณว่าการตั้งค่าแบบใดมีแนวโน้มปรากฏในกลุ่มคะแนนดี กลไกนี้ช่วยให้การเสนอค่าหลังช่วงเริ่มต้นใช้ข้อมูลจาก Trial ที่เสร็จแล้ว การใช้ TPE ภายใต้งบน้อยจึงต้องอ่านควบคู่กับจำนวน Trial เริ่มต้น หากตั้งไว้ 10 และรันรวม 10 Trial การค้นหาจะอยู่ในช่วงเริ่มต้นทั้งหมด

## 4.3 Cross-validation และการเลือกตัวชี้วัด

### 4.3.1 บทบาทของ Train, Validation และ Test

ไฟล์ `network_anomaly(3).csv` มี 3,000 แถว คุณลักษณะตัวเลข 10 ตัว คลาส 0 คือปกติ 2,850 แถว และคลาส 1 คือผิดปกติ 150 แถว ไฟล์นี้มีข้อมูลตรงกับชุดปฏิบัติการบทที่ 2 ใช้ Seed 42 และแบ่งแบบรักษาสัดส่วนคลาสตามเดิม

| ชุดข้อมูล | ปกติ | ผิดปกติ | บทบาทในบทนี้ |
|---|---:|---:|---|
| Train | 1,710 | 90 | ฝึกผู้สมัคร และใช้สร้าง Fold สำหรับการค้นหาแบบ CV |
| Validation | 570 | 30 | เลือกค่าของ Manual และ Optuna แบบแบ่งครั้งเดียว และเปรียบเทียบวิธีทั้งหมด |
| Test | 570 | 30 | วัดผลของการตั้งค่าที่เลือก หลังฝึกใหม่บน Train รวม Validation |

เนื่องจากหลายวิธีเห็นคะแนน Validation ระหว่างค้นหา ตาราง Validation จึงมีสถานะเป็นผลสำหรับการคัดเลือก หากลองหลายค่าบนชุดเดียวกัน ระบบอาจเลือกค่าที่เข้ากับความผันผวนเฉพาะของชุดนั้น (Validation Overfitting) การกัน Test ช่วยให้มีข้อมูลที่ไม่ถูกใช้เลือกการตั้งค่า หากข้อมูลจริงมีหลายแถวต่ออุปกรณ์หรือมีลำดับเวลา ควรแบ่งตามอุปกรณ์หรือเวลาเพื่อจำลองการใช้งานจริง การรักษาสัดส่วนคลาสเพียงอย่างเดียวไม่สามารถป้องกันการรั่วไหลจากกลุ่มหรือเวลาได้

### 4.3.2 การหมุนชุดประเมินใน $K$-Fold

สำหรับข้อมูลฝึก 1,800 แถว หากแบ่งเป็น 3 Fold แต่ละรอบใช้ประมาณ 1,200 แถวฝึกและ 600 แถวประเมิน สลับให้ทุกแถวอยู่ใน Fold ประเมินหนึ่งครั้ง คะแนนของการตั้งค่า $\lambda$ คำนวณได้จาก

$$
\bar s(\lambda)=\frac{1}{K}\sum_{k=1}^{K}s_k(\lambda),
\qquad
s_{\mathrm{sd}}=\sqrt{\frac{\sum_k(s_k-\bar s)^2}{K-1}}\quad(K>1).
$$

ถ้า F1 ราย Fold เป็น 0.62, 0.68 และ 0.71 ค่าเฉลี่ยประมาณ 0.670 และส่วนเบี่ยงเบนมาตรฐานตัวอย่างประมาณ 0.046 ค่าส่วนเบี่ยงเบนช่วยบอกความเปลี่ยนแปลงระหว่าง Fold ในการทดลองนั้น เนื่องจากข้อมูลฝึกของแต่ละ Fold ซ้อนทับกัน ค่านี้จึงใช้บรรยายความแปรผันมากกว่าตีความเป็นช่วงความเชื่อมั่นโดยตรง อีกทั้งค่าเฉลี่ย F1 ราย Fold อาจต่างจาก F1 ที่คำนวณหลังรวมคำทำนายทุก Fold เพราะสูตร F1 เป็นอัตราส่วน

งานจำแนกที่คลาสไม่สมดุลใช้ `StratifiedKFold` เพื่อให้สัดส่วนคลาสในแต่ละ Fold ใกล้กัน งานถดถอยที่แถวเป็นอิสระอาจใช้ `KFold` โดยไม่ป้อนราคาดิบเป็นคลาส ไม่ว่าจะเลือกวิธีใด การเติมค่าสูญหาย การปรับมาตราส่วน การคัดเลือกคุณลักษณะ และการสุ่มตัวอย่างต้องเรียนรู้จากส่วนฝึกของ Fold นั้น

### 4.3.3 Objective ของการฝึกและ Objective ของการค้นหา

Objective Function ใน Optuna คืนคะแนนที่ใช้เปรียบเทียบ Trial ตัวอย่างในบทนี้ใช้

$$
F_1=\frac{2TP}{2TP+FP+FN}
$$

แล้วกำหนดทิศทาง `maximize` เมื่อ $TP=21$, $FP=5$, $FN=9$ จะได้ $F_1=42/56=0.75$ แม้ตัวแบบ XGBoost เรียนรู้คะแนนจำแนกด้วยวัตถุประสงค์ภายในของแบบจำลอง การค้นหาภายนอกยังสามารถใช้ F1 เพื่อเลือกการตั้งค่าได้ สำหรับงานถดถอยแบบบทที่ 3 อาจเลือก `minimize` และคืน RMSE โดยตรง หากใช้ตัวให้คะแนน `neg_root_mean_squared_error` ของ scikit-learn แล้วต้องการคืน RMSE บวกให้ Study แบบ `minimize` ให้ใส่เครื่องหมายลบหน้าค่าเฉลี่ยของคะแนนดังกล่าว

Accuracy ใช้ประกอบการอ่านผล แต่ระบบที่ทายปกติทั้งหมดสามารถได้ 95% บนข้อมูลนี้แม้ตรวจผิดปกติไม่ได้เลย F1 ให้ความสำคัญกับทั้ง Precision และ Recall ของคลาสบวก หากโจทย์จริงมีค่าเสียหายจากการพลาดสูงมากหรือมีเพดานจำนวนแจ้งเตือน ควรกำหนดตัวชี้วัดหรือข้อจำกัดให้ตรงกับการใช้งาน ตั้งไว้ก่อนเริ่มค้นหา

## 4.4 ปฏิบัติการค้นหาไฮเปอร์พารามิเตอร์

รันบล็อก Python ในบทตามลำดับใน Notebook เดียวกัน โดยวาง `network_anomaly(3).csv` ในไดเรกทอรีทำงาน ต้องมี `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, `optuna` และ `imbalanced-learn` บน Colab สามารถใช้ `%pip install xgboost optuna imbalanced-learn` ในเซลล์ติดตั้ง หากใช้เทอร์มินัลให้ใช้ `python -m pip install xgboost optuna imbalanced-learn` ในสภาพแวดล้อม Python ของตนเอง

### 4.4.1 สร้างชุดแบ่งและฟังก์ชันร่วม

```python
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    cross_val_score, train_test_split,
)
from xgboost import XGBClassifier

SEED = 42
THRESHOLD = 0.50
optuna.logging.set_verbosity(optuna.logging.WARNING)

data = pd.read_csv("network_anomaly(3).csv")
X = data.drop(columns="target")
y = data["target"]
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED,
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED,
)
print(pd.DataFrame({
    "train": y_train.value_counts(),
    "validation": y_val.value_counts(),
    "test": y_test.value_counts(),
}).sort_index())

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def make_xgb(**changes):
    params = {
        "n_estimators": 100, "max_depth": 3, "learning_rate": 0.1,
        "random_state": SEED, "n_jobs": 2, "eval_metric": "logloss",
    }
    params.update(changes)
    return XGBClassifier(**params)


def evaluate(model, inputs, actual):
    positive_column = list(model.classes_).index(1)
    scores = model.predict_proba(inputs)[:, positive_column]
    predicted = (scores > THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "AP": average_precision_score(actual, scores),
    }


rows = []
candidates = {}


def record(name, model):
    candidates[name] = model
    rows.append({"method": name, **evaluate(model, X_val, y_val)})
```

1. การแบ่งรอบแรกกัน Test 20% และรอบที่สองใช้ 25% ของส่วนที่เหลือเป็น Validation จึงได้ 60:20:20 การอ่านจำนวนคลาสใช้ตรวจสัดส่วน โดยไม่มีการใช้คำตอบ Test เพื่อฝึกหรือเลือกการตั้งค่า
2. `make_xgb()` กำหนดการตั้งค่าอ้างอิง และเปิดให้แทนเฉพาะค่าที่ต้องการทดลอง ชื่อ Default ในบทนี้หมายถึงค่าฐานที่กำหนดในฟังก์ชัน
3. `evaluate()` เลือกคอลัมน์คลาสบวกตาม `classes_` และตัดเกณฑ์ 0.50 โดยคะแนนเท่ากับเกณฑ์ให้ผลคลาส 0 ตามพฤติกรรมการตัดสินสองคลาสของ XGBoost ที่ใช้กับตัวให้คะแนน F1 ใน CV ส่วน AP ใช้คะแนนก่อนตัดเกณฑ์
4. `record()` เก็บตัวแบบที่ฝึกแล้วและคะแนนบน Validation การทำนาย Test จะเกิดในบล็อกสุดท้ายหลังเลือกผู้สมัคร

### 4.4.2 ทดลองค่าฐาน Manual, Grid และ Random

```python
record("Default", make_xgb().fit(X_train, y_train))

manual_models = []
for depth in (2, 3, 5, 8):
    model = make_xgb(max_depth=depth).fit(X_train, y_train)
    score = evaluate(model, X_val, y_val)["f1"]
    manual_models.append((depth, score, model))
print(pd.DataFrame(
    [(depth, score) for depth, score, _ in manual_models],
    columns=["depth", "validation_f1"],
).to_string(index=False))
record("Manual", max(manual_models, key=lambda item: item[1])[2])

grid = GridSearchCV(
    make_xgb(), {"max_depth": [2, 4], "learning_rate": [0.05, 0.10]},
    scoring="f1", cv=cv, n_jobs=1, error_score="raise",
)
random_search = RandomizedSearchCV(
    make_xgb(),
    {"max_depth": [2, 4, 6], "learning_rate": [0.05, 0.10, 0.20],
     "n_estimators": [50, 100]},
    n_iter=5, scoring="f1", cv=cv, random_state=SEED,
    n_jobs=1, error_score="raise",
)
for name, search in (("Grid", grid), ("Random", random_search)):
    search.fit(X_train, y_train)
    print(name, search.best_params_, "mean CV F1:", round(search.best_score_, 4))
    record(name, search.best_estimator_)
```

1. Manual เปลี่ยนความลึกสี่ค่าแล้วเลือกด้วย Validation F1 หากค่าที่เลือกเท่ากับค่าฐาน คะแนนอาจเท่ากันได้
2. Grid ประเมินสี่การตั้งค่า ส่วน Random สุ่มห้าการตั้งค่าจากตัวเลือก 18 ชุด ทั้งสองใช้ 3 Fold ภายใน Train จึงมีการฝึกเพื่อให้คะแนน 12 และ 15 ครั้งตามลำดับ ก่อนฝึกผู้ชนะของแต่ละวิธีใหม่บน Train
3. `best_score_` เป็นค่าเฉลี่ย CV ภายใน Train ส่วน `record()` วัดผู้ชนะของวิธีนั้นบน Validation เพื่อเทียบกับวิธีอื่น คะแนนสองค่านี้มาจากคนละขั้นตอนและมีบทบาทต่างกัน

### 4.4.3 Study, Trial, Sampler และ Search Space

| คำใน Optuna | ความหมายในปฏิบัติการ |
|---|---|
| Study | กลุ่มการทดลองที่ใช้กฎประเมินและทิศทางค้นหาเดียวกัน |
| Trial | การเสนอชุดค่า ฝึก และส่งคืนคะแนนหนึ่งครั้ง |
| Sampler | กลไกเสนอค่า เช่น TPE |
| Objective | ฟังก์ชันที่รับ Trial แล้วคืนคะแนน |
| Search Space | ช่วงค่าหรือรายการทางเลือกที่ Trial สามารถเสนอ |

จำนวนต้นไม้และความลึกใช้จำนวนเต็ม ส่วน Learning Rate ใช้จำนวนจริงบนสเกลลอการิทึม เหมาะเมื่อสนใจการเปลี่ยนแปลงเป็นอัตราส่วน ตัวอย่างช่วง 0.01–0.10 และ 0.10–1.00 ทั้งสองเพิ่มขึ้นสิบเท่าจึงมีความกว้างเท่ากันบนสเกล $\log_{10}$ การตั้งช่วงควรมีเหตุผลจากขนาดข้อมูล ต้นทุน และการทดลองเบื้องต้น

```python
def suggest_xgb(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
    }


def make_study():
    return optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5),
    )


def objective_validation(trial):
    model = make_xgb(**suggest_xgb(trial)).fit(X_train, y_train)
    return evaluate(model, X_val, y_val)["f1"]


study_validation = make_study()
study_validation.optimize(objective_validation, n_trials=15)
print("Validation study:", study_validation.best_params, study_validation.best_value)
record(
    "Optuna validation",
    make_xgb(**study_validation.best_params).fit(X_train, y_train),
)
```

1. `suggest_xgb()` ขอค่าตามชนิดของพารามิเตอร์ ค่าที่เสนอถูกบันทึกพร้อมคะแนนโดย Study
2. `objective_validation()` ฝึกหนึ่งครั้งต่อ Trial และคืน F1 จากข้อมูล Validation `best_params` และ `best_value` คือค่าที่พบและคะแนนสูงสุดภายใน Study นี้
3. กำหนดช่วงเริ่มต้น 5 Trial โดยตั้งอย่างชัดเจนให้เห็นการเสนอค่าโดยอาศัยประวัติในทั้งสอง Study ของบท ตัวเลือกนี้เป็นการปรับจากโน้ตบุ๊กที่แนบซึ่งใช้ค่าตั้งต้นของ Sampler จึงไม่คาดว่าลำดับ Trial และผลจะตรงกับ CSV ทุกแถว

## 4.5 การปรับแต่ง Pipeline โดยใช้ Cross-validation

### 4.5.1 ทางเลือกในการจัดการคลาสไม่สมดุล

การปรับแต่งทั้ง Pipeline สามารถเลือกได้ทั้งขั้นเตรียมข้อมูลและการตั้งค่าตัวแบบ กิจกรรมนี้ใช้ XGBoost เป็นตัวจำแนกตลอด และกำหนดทางเลือก `none`, `weight` และ `smote` ให้ใช้ทีละทาง สำหรับ `weight` ค่า `scale_pos_weight=19` เป็นน้ำหนักที่กำหนดล่วงหน้าตามโจทย์จำลอง 95:5 และคงค่าเดียวกันทุก Fold ส่วน `smote` ฝึกตัวปรับสเกลและสร้างตัวอย่างจากส่วนฝึกของ Fold เท่านั้น

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(params):
    model_options = params.copy()
    handling = model_options.pop("handling")
    if handling == "weight":
        model_options["scale_pos_weight"] = 19.0
    sampler = SMOTE(random_state=SEED) if handling == "smote" else "passthrough"
    return Pipeline([
        ("scale", StandardScaler()),
        ("sample", sampler),
        ("model", make_xgb(**model_options)),
    ])


def objective_cv(trial):
    params = suggest_xgb(trial)
    params["handling"] = trial.suggest_categorical(
        "handling", ["none", "weight", "smote"],
    )
    scores = cross_val_score(
        build_pipeline(params), X_train, y_train,
        scoring="f1", cv=cv, n_jobs=1, error_score="raise",
    )
    trial.set_user_attr("fold_f1", scores.tolist())
    return float(scores.mean())


study_cv = make_study()
study_cv.optimize(objective_cv, n_trials=10)
print("CV study:", study_cv.best_params, study_cv.best_value)
print("F1 by fold:", study_cv.best_trial.user_attrs["fold_f1"])
record(
    "Optuna CV pipeline",
    build_pipeline(study_cv.best_params).fit(X_train, y_train),
)
```

1. `params.copy()` ป้องกันการแก้ Dictionary ของผู้เรียก `pop("handling")` นำตัวเลือกของ Pipeline ออกก่อนส่งส่วนที่เหลือให้ XGBoost
2. `StandardScaler` อยู่ก่อน SMOTE เพื่อให้ระยะที่ใช้หาเพื่อนบ้านคำนวณบนสเกลที่เทียบกันได้ Pipeline ของ imbalanced-learn ทำ Sampling ระหว่าง `fit()` และข้ามขั้น Sampling ระหว่างทำนาย ชุดตรวจสอบจึงคงจำนวนและสัดส่วนแถวเดิม
3. `cross_val_score()` สร้าง Pipeline ใหม่ในแต่ละ Fold ตัวปรับสเกล ตัวสุ่มตัวอย่าง และต้นไม้จึงไม่มีการเรียนรู้ข้าม Fold การเรียก SMOTE ก่อน CV จะเปิดโอกาสให้ตัวอย่างสังเคราะห์ใช้ข้อมูลจากจุดที่จะไปอยู่ใน Fold ประเมิน
4. Objective เก็บคะแนนราย Fold และคืนค่าเฉลี่ย การค้นหา 10 Trial แบบสาม Fold จึงฝึกเพื่อให้คะแนน 30 ครั้ง ส่วนการค้นหา Validation 15 Trial ฝึกเพื่อให้คะแนน 15 ครั้ง ความต่างของคะแนนระหว่าง Study รวมทั้งความต่างด้านขอบเขตค้นหาและข้อมูลประเมิน จึงควรนำผู้สมัครมาวัดบน Validation เดียวกันก่อนเลือก

## 4.6 การอ่านประวัติการค้นหาและการประเมินขั้นสุดท้าย

### 4.6.1 คะแนนราย Trial กับคะแนนดีที่สุดสะสม

สำหรับการค้นหาแบบเพิ่มคะแนน ให้ $s_t$ เป็นคะแนน Trial ที่ $t$ และให้ $b_t=\max_{j\le t}s_j$ เป็นคะแนนดีที่สุดสะสม ถ้าคะแนนราย Trial คือ $0.62,0.71,0.68,0.73$ จะได้คะแนนสะสม $0.62,0.71,0.71,0.73$ คะแนนราย Trial ขึ้นลงได้ ส่วนคะแนนสะสมเพิ่มขึ้นหรือคงเดิม สำหรับโจทย์ลดความคลาดเคลื่อนให้ใช้ค่าต่ำสุดสะสมแทน เมื่อกราฟราบหลาย Trial อาจหมายถึงยังไม่พบค่าที่ดีขึ้นในงบที่ใช้ จำนวน Trial ที่มากขึ้นไม่ได้รับประกันว่าผลบนข้อมูลใหม่จะดีขึ้น

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (label, study) in zip(axes, [
    ("Validation F1", study_validation), ("Mean CV F1", study_cv),
]):
    trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    complete = trials.loc[trials["state"] == "COMPLETE"].sort_values("number")
    ax.plot(complete["number"], complete["value"], "o-", label="Trial F1")
    ax.step(
        complete["number"], complete["value"].cummax(),
        where="post", label="Best so far",
    )
    ax.set(xlabel="Trial number", ylabel="F1", title=label)
    ax.legend()
fig.tight_layout()
plt.show()

results = pd.DataFrame(rows).sort_values("f1", ascending=False, kind="stable")
print(results.round(4).to_string(index=False))
winner = results.iloc[0]["method"]
print("Frozen configuration:", winner)
```

1. กรองเฉพาะ Trial ที่เสร็จสมบูรณ์ จากนั้นเรียงตามหมายเลข `cummax()` คำนวณค่ามากที่สุดตั้งแต่เริ่มถึงแถวปัจจุบัน
2. แกนตั้งของกราฟซ้ายคือ F1 บน Validation ส่วนกราฟขวาคือค่าเฉลี่ย F1 ภายใน Train ใช้ดูการเปลี่ยนแปลงภายในแต่ละ Study
3. เลือกผู้สมัครจาก F1 บน Validation เดียวกันที่เกณฑ์ 0.50 หากเท่ากัน `kind="stable"` คงลำดับการบันทึกไว้ การกดรันเซลล์บันทึกผลซ้ำใน Notebook เดิมจะเพิ่มแถว ควรรันบล็อกทั้งหมดตามลำดับจากสภาพแวดล้อมใหม่เมื่อต้องการทำซ้ำการทดลอง

### 4.6.2 อ่านผลจากไฟล์ประกอบ

ตารางนี้ใช้ผลการทดลองเดิมใน `optimization_results(1).csv` คะแนนมาจาก Validation 600 แถวและปัดเศษสี่ตำแหน่ง

| วิธี | Accuracy | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|
| Optuna CV pipeline | 0.9767 | 0.8077 | 0.7000 | 0.7500 | 0.7880 |
| Optuna validation | 0.9783 | 0.9048 | 0.6333 | 0.7451 | 0.8065 |
| Grid | 0.9750 | 0.8261 | 0.6333 | 0.7170 | 0.8330 |
| Default | 0.9717 | 0.7826 | 0.6000 | 0.6792 | 0.8147 |
| Manual | 0.9717 | 0.7826 | 0.6000 | 0.6792 | 0.8147 |
| Random | 0.9733 | 1.0000 | 0.4667 | 0.6364 | 0.8117 |

Default ตรวจพบ 18 จาก 30 รายการผิดปกติ ส่วน Optuna CV pipeline ตรวจพบ 21 รายการ ทั้งสองแจ้งผิด 5 รายการในชุดนี้ F1 จึงเพิ่มประมาณ 0.071 หรือ 7.1 จุดเปอร์เซ็นต์บน Validation ผู้สมัครที่ได้ Accuracy สูงสุดคือ Optuna validation และผู้สมัครที่ได้ AP สูงสุดคือ Grid หากระบบเลือก F1 เป็นเกณฑ์ล่วงหน้า การจัดอันดับตามตัวชี้วัดอื่นใช้เพื่ออธิบายผลประกอบ

ใน `optuna_trials_validation(1).csv` Trial หมายเลข 11 จาก 15 Trial ให้ F1 สูงสุดประมาณ 0.7451 ด้วยต้นไม้ 158 ต้น ความลึก 2 และ Learning Rate ประมาณ 0.2191 ส่วน `optuna_trials_cv(1).csv` Trial หมายเลข 8 จาก 10 Trial ให้ **ค่าเฉลี่ย CV F1** สูงสุดประมาณ 0.6581 โดยเลือกวิธีถ่วงน้ำหนัก ต้นไม้ 132 ต้น ความลึก 3 และ Learning Rate ประมาณ 0.2705 การตั้งค่านี้เมื่อนำมาฝึกเต็ม Train แล้ววัดบน Validation ให้ F1 เท่ากับ 0.7500 คะแนน 0.6581 และ 0.7500 จึงมาจากคนละชุดและคนละขั้นตอน

### 4.6.3 ฝึกใหม่และวัดผลชุดทดสอบ

```python
final_model = clone(candidates[winner]).fit(X_dev, y_dev)
test_metrics = evaluate(final_model, X_test, y_test)
print(pd.DataFrame([{"method": winner, **test_metrics}]).round(4).to_string(index=False))

positive_column = list(final_model.classes_).index(1)
test_score = final_model.predict_proba(X_test)[:, positive_column]
test_prediction = (test_score > THRESHOLD).astype(int)
print("Confusion matrix (rows actual, columns predicted):")
print(confusion_matrix(y_test, test_prediction, labels=[0, 1]))
```

1. `clone()` สร้างแบบจำลองที่ยังไม่ฝึกโดยคงการตั้งค่าผู้ชนะไว้ `X_dev` รวม Train กับ Validation จึงใช้ฝึกใหม่ได้หลังเสร็จขั้นเลือก การตั้งค่าและเกณฑ์ตัดสินคงตามที่กำหนดก่อนเปิดผล Test
2. ตารางความสับสนแสดงผลลัพธ์จากการตัดเกณฑ์ 0.50 ผู้อ่านควรตรวจจำนวน TP, FP, FN และ TN ประกอบคะแนน เมื่อผล Test ถูกนำกลับไปตัดสินใจเลือกค่าถัดไป ชุดนั้นกลายเป็นข้อมูลที่มีอิทธิพลต่อการพัฒนาและควรใช้ชุดทดสอบอิสระเพื่อยืนยันผลใหม่
3. จาก `optimization_test_results(1).csv` ผลการทดลองเดิมของ Optuna CV pipeline ได้ Accuracy **0.9733**, Precision **0.7692**, Recall **0.6667**, F1 **0.7143** และ AP **0.8844** คิดเป็น TP 20, FP 6, FN 10 และ TN 564 ผลทดสอบนี้รายงานเฉพาะผู้ชนะจาก Validation จึงใช้บอกคุณภาพของผู้ชนะบนชุดกันไว้ โดยยังสรุปผลต่าง Test ระหว่าง Default กับผู้ชนะไม่ได้จากไฟล์นี้

### 4.6.4 ผลจากการรันโปรแกรมในบท

เมื่อรันโค้ดในบทด้วย Seed 42 และ XGBoost 3.4.1 ค่า Default ได้ Validation F1 **0.7308** ส่วน Optuna validation ได้ **0.7600** และถูกเลือกก่อนประเมิน Test หลังฝึกใหม่บน Development การตั้งค่านี้ได้ Test F1 **0.6939** โดยมี TP 17, FP 2, FN 13 และ TN 568 ส่วน Study แบบ CV ได้คะแนนเฉลี่ยดีที่สุด **0.6794** และการตั้งค่าที่เลือกได้ F1 **0.6939** เมื่อนำไปวัดบน Validation

ผลนี้ใช้ประกอบการตรวจโค้ดของบท ตารางหัวข้อ 4.6.2 และ 4.6.3 อ้างอิงผลการทดลองเดิมจากไฟล์แนบ การกำหนดช่วงเริ่มต้นของ TPE เป็น 5 Trial เปลี่ยนลำดับการค้นหา และค่าที่ได้อาจเปลี่ยนตามรุ่นไลบรารีด้วย จึงควรรายงานการตั้งค่า Sampler รุ่นซอฟต์แวร์ Seed และชุดแบ่งทุกครั้งที่นำผลมาเปรียบเทียบ

## สรุปท้ายบท

การปรับไฮเปอร์พารามิเตอร์เป็นการทดลองเปรียบเทียบหลายกระบวนการฝึกภายใต้ขอบเขตและงบที่กำหนด Optuna ช่วยเสนอและบันทึกค่าที่ทดลอง แต่ความหมายของผลขึ้นอยู่กับวิธีแบ่งข้อมูลและ Objective ที่เลือก Cross-validation ใช้ประเมินหลายชุดย่อย ส่วน Pipeline ช่วยจำกัดการเรียนรู้ของตัวแปลงและการสุ่มตัวอย่างไว้ภายในข้อมูลฝึกแต่ละ Fold การรายงานควรแยกคะแนนที่ใช้ค้นหา คะแนนที่ใช้เลือกผู้สมัคร และคะแนนชุดทดสอบของการตั้งค่าที่กำหนดไว้แล้ว

## แบบฝึกหัดท้ายบท

1. Grid มีความลึก 4 ค่า จำนวนต้นไม้ 3 ค่า และ Learning Rate 5 ค่า จงคำนวณจำนวนการตั้งค่าและจำนวนครั้งที่ฝึกเมื่อใช้ 4-fold CV รวมการฝึกใหม่หนึ่งครั้ง
2. แบบจำลองสองตัวมี F1 ราย Fold เท่ากับ $(0.60,0.70,0.80)$ และ $(0.68,0.70,0.71)$ จงหาค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานตัวอย่าง อธิบายเหตุผลที่ควรรายงานทั้งสองค่า
3. สมมติเป้าหมายคือพยากรณ์ราคาบ้านโดยลด RMSE ระบุ Objective, ทิศทางของ Study และชนิด Cross-validation ที่เหมาะเมื่อบ้านแต่ละรายการเป็นอิสระ จากนั้นอธิบายว่าจะแก้การแบ่งชุดอย่างไรเมื่อมีหลายรายการต่อโครงการเดียวกัน
4. แก้โค้ดให้ทดลอง `n_startup_trials=3` กับ `n_startup_trials=8` ที่งบ 15 Trial และ Seed เดียวกัน เปรียบเทียบกราฟคะแนนสะสมบนข้อมูลพัฒนา โดยไม่เรียกบล็อกประเมิน Test
5. อธิบายด้วยตัวอย่างว่าการทำ SMOTE ก่อนแบ่ง Fold ทำให้คะแนนตรวจสอบสูงเกินจริงได้อย่างไร แล้วระบุว่าบรรทัดใดใน Pipeline ช่วยจัดลำดับการทำงาน
6. ให้ Generative AI ช่วยร่างการบันทึกคะแนนราย Fold และการตั้งค่าของแต่ละ Trial แล้วตรวจด้วยตนเองว่าฟังก์ชัน Objective ไม่รับข้อมูล Test และค่าที่ส่งคืนตรงกับทิศทางการค้นหา

## เอกสารและชุดข้อมูลที่ใช้จัดทำบท

- `adv_ml(1).md` กรอบไฮเปอร์พารามิเตอร์ วิธีค้นหา Optuna, Cross-validation, Pipeline, Optimization History และการประเมินก่อนและหลังปรับแต่ง
- `04_optimization(1).ipynb` แนวทางปฏิบัติการเปรียบเทียบวิธีและประเมินผู้ชนะ
- `network_anomaly(3).csv` ข้อมูลจำลองสำหรับฝึกและประเมิน ไม่มีการเก็บจากเครือข่ายจริง
- `optuna_trials_validation(1).csv`, `optuna_trials_cv(1).csv`, `optimization_results(1).csv` และ `optimization_test_results(1).csv` ประวัติและผลการทดลองเดิม
