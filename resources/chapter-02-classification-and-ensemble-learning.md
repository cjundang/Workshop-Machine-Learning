# บทที่ 2 การจำแนกประเภทและการเรียนรู้แบบกลุ่ม

**กลุ่มผู้อ่าน** นักศึกษาเทคโนโลยีสารสนเทศชั้นปีที่ 2 ที่เขียนโปรแกรมได้และเริ่มเรียนการเรียนรู้ของเครื่อง

## บทนำ

ระบบจำแนกประเภทนำข้อมูลของแต่ละรายการมาประกอบการเลือกป้ายกำกับ เช่น ระบุสายพันธุ์ดอกไม้จากขนาดกลีบ หรือระบุว่ารายการข้อมูลเครือข่ายจัดอยู่ในกลุ่มปกติหรือผิดปกติ การเลือกป้ายกำกับมีผลต่อสิ่งที่ระบบทำต่อ หากระบบแจ้งเตือนมากเกินไป ผู้ดูแลต้องเสียเวลาตรวจรายการปกติ หากแจ้งเตือนน้อยเกินไป รายการผิดปกติอาจไม่ได้รับการตรวจสอบ การพัฒนาระบบจึงต้องพิจารณาทั้งวิธีให้คะแนน วิธีแปลงคะแนนเป็นคำตัดสิน และวิธีประเมินความผิดพลาดแต่ละชนิด

บทนี้ใช้ข้อมูลจำลอง `network_anomaly(2).csv` เป็นกรณีศึกษาหลัก เพื่อให้เห็นผลของคลาสที่มีขนาดต่างกันอย่างชัดเจน และใช้ชุด Iris ในกรณีศึกษาเสริมเพื่อขยายจากสองคลาสเป็นหลายคลาส เนื้อหาต่อยอดการแบ่งข้อมูลและ Pipeline จากบทที่ 1 ไปสู่การเปรียบเทียบต้นไม้ตัดสินใจ แบบจำลองกลุ่มต้นไม้ วิธีปรับจำนวนตัวอย่าง น้ำหนักคลาส และเกณฑ์ตัดสิน

### ผลลัพธ์การเรียนรู้

เมื่อศึกษาบทนี้แล้ว นักศึกษาสามารถ

1. อธิบายความสัมพันธ์ระหว่างคะแนน ความน่าจะเป็น ป้ายคลาส และเกณฑ์ตัดสินได้
2. อธิบายวิธีสร้างและรวมต้นไม้ใน Bagging, Random Forest และ Gradient Boosting ได้
3. เลือกวิธีจัดการข้อมูลคลาสไม่สมดุลและจัดขั้นตอนฝึกเพื่อป้องกันข้อมูลรั่วไหลได้
4. คำนวณและตีความตัวชี้วัดจากตารางความสับสนและกราฟ Precision–Recall ได้
5. เขียนโปรแกรมทดลองเปรียบเทียบแบบจำลองบนชุดตรวจสอบ และสงวนชุดทดสอบไว้สำหรับการประเมินขั้นสุดท้ายได้

## 2.1 หลักการจำแนกประเภทและกฎการตัดสินใจ

### 2.1.1 ป้ายกำกับ คะแนน และความน่าจะเป็น

กำหนดให้ $\mathbf{x}=(x_1,\ldots,x_p)$ เป็นคุณลักษณะของตัวอย่างหนึ่งรายการ และ $y\in\mathcal{C}$ เป็นป้ายคลาสจริง ในโจทย์สองคลาสให้ $\mathcal{C}=\{0,1\}$ โดยกำหนดคลาส 1 เป็นกลุ่มที่สนใจหรือคลาสบวก (Positive Class) ในตัวอย่างเครือข่าย คลาส 0 คือปกติ และคลาส 1 คือผิดปกติ เมื่อมีมากกว่าสองคลาส เช่น Iris สามสายพันธุ์ จะเรียกว่าการจำแนกหลายคลาส (Multiclass Classification) โดยดอกไม้แต่ละตัวอย่างอยู่ในหนึ่งคลาส

แบบจำลองบางชนิดคืนค่าความน่าจะเป็นประมาณ $\hat p=P_\theta(y=1\mid\mathbf{x})$ ส่วนบางชนิดคืนคะแนน เช่น ระยะที่มีเครื่องหมายจากเส้นแบ่ง ค่าคะแนนใช้เรียงระดับความเชื่อมั่นได้ตามนิยามของแบบจำลอง การตีความว่าโอกาสเกิดจริงเป็นกี่เปอร์เซ็นต์ต้องพิจารณา **การสอบเทียบความน่าจะเป็น (Calibration)** ด้วย ตัวอย่างเช่น หากระบบให้ค่าประมาณใกล้ 0.8 กับรายการจำนวนมาก ผลจริงในกลุ่มนั้นควรเป็นบวกใกล้ 80% จึงจะตีความเป็นความน่าจะเป็นได้สอดคล้องกับข้อมูลประเมิน

### 2.1.2 เกณฑ์ตัดสินและขอบเขตการจำแนก

สำหรับแบบจำลองที่ให้คะแนนคลาสบวก $s(\mathbf{x})$ กฎการตัดสินเขียนได้เป็น

$$
\hat y=\begin{cases}
1,& s(\mathbf{x})\ge \tau,\\
0,& s(\mathbf{x})<\tau,
\end{cases}
$$

โดย $\tau$ คือเกณฑ์ตัดสิน (Decision Threshold) สมมติว่าคะแนนของสามรายการคือ 0.20, 0.48 และ 0.83 เมื่อใช้ $\tau=0.50$ ระบบแจ้งเตือนเพียงรายการสุดท้าย เมื่อใช้ $\tau=0.40$ ระบบแจ้งเตือนสองรายการท้าย ค่าคะแนนทั้งสามคงเดิม เพราะการเปลี่ยนเกณฑ์เปลี่ยนเฉพาะกฎการตัดสินหลังจากแบบจำลองคำนวณคะแนนแล้ว

ขอบเขตการจำแนก (Decision Boundary) คือบริเวณที่คำตัดสินเปลี่ยนคลาส ตัวอย่างเช่น กฎ $x_1>2$ แบ่งระนาบสองมิติด้วยเส้น $x_1=2$ ต้นไม้ลึกสามารถรวมเงื่อนไขหลายช่วงจนได้ขอบเขตซับซ้อน ส่วนโจทย์หลายคลาสโดยทั่วไปใช้ $\hat y=\arg\max_{c\in\mathcal C}\hat p_c$ เช่น เมื่อความน่าจะเป็นสามคลาสเท่ากับ $(0.10,0.68,0.22)$ จะเลือกคลาสที่สอง การกำหนดเกณฑ์แยกหลายคลาสต้องกำหนดวิธีจัดการกรณีผ่านหลายเกณฑ์หรือไม่ผ่านเลยเพิ่มเติม

## 2.2 อัลกอริทึมพื้นฐานและแบบจำลองอ้างอิง

| วิธี | การให้คำตอบ | ประเด็นที่ใช้ชี้แนะการเลือก |
|---|---|---|
| Majority baseline | คืนคลาสที่พบบ่อยที่สุดในชุดฝึก | ใช้วัดว่าตัวชี้วัดให้รางวัลกับการทายคลาสใหญ่เพียงใด |
| K-Nearest Neighbors | นับเสียงจากเพื่อนบ้านใกล้ที่สุด | ระยะทางไวต่อหน่วยวัดตามที่ศึกษาในบทที่ 1 |
| Logistic Regression | คำนวณคะแนนเชิงเส้นและส่งผ่านฟังก์ชันซิกมอยด์ | เหมาะเป็นแบบจำลองอ้างอิงที่อธิบายผลของสัมประสิทธิ์ได้ |
| Decision Tree | เดินตามเงื่อนไขทีละโหนดจนถึงใบ | สื่อสารกฎได้จากต้นไม้ขนาดเล็กและจับความสัมพันธ์ไม่เชิงเส้นได้ |
| Support Vector Machine | ตัดสินจากคะแนนที่สัมพันธ์กับระยะขอบระหว่างคลาส | โดยทั่วไปควรตรวจมาตราส่วนเมื่อใช้เคอร์เนลที่ไวต่อระยะทาง |
| Naive Bayes | คำนวณคะแนนจากความน่าจะเป็นของคลาสและคุณลักษณะ | ใช้สมมติฐานความเป็นอิสระของคุณลักษณะเมื่อทราบคลาส |

สำหรับ Logistic Regression สองคลาส คะแนนดิบ $z=\beta_0+\sum_j\beta_jx_j$ ถูกแปลงเป็น $\hat p=1/(1+e^{-z})$ ดังนั้น $z=0$ ให้ $\hat p=0.5$ ส่วนต้นไม้ตัดสินใจอาจประมาณ $\hat p$ ด้วยสัดส่วนคลาสบวกในใบเดียวกัน เช่น ใบที่มีตัวอย่างปกติ 8 และผิดปกติ 2 ให้ค่าประมาณ 0.20 เมื่อใช้การนับแบบไม่ถ่วงน้ำหนัก ปริมาณข้อมูลในใบมีผลต่อความเสถียรของค่าประมาณ ใบที่มีเพียงสองตัวอย่างอาจให้คะแนนสุดขั้วจากหลักฐานน้อย

ต้นไม้เลือกเงื่อนไขแบ่งโหนดจากการลดความไม่บริสุทธิ์ (Impurity) ตัวอย่างหนึ่งคือ Gini impurity

$$
G=1-\sum_{c\in\mathcal C}p_c^2.
$$

ถ้าโหนดมีสองคลาสในสัดส่วน 0.8 และ 0.2 จะได้ $G=1-0.8^2-0.2^2=0.32$ เมื่อลองแบ่งโหนด จะนำค่า Gini ของโหนดลูกมาเฉลี่ยโดยถ่วงตามขนาด แล้วพิจารณาว่าลดลงจากโหนดเดิมเท่าใด พารามิเตอร์ `max_depth` จำกัดจำนวนระดับ ซึ่งช่วยควบคุมความซับซ้อน แบบจำลองต้นไม้เดี่ยวในปฏิบัติการทำหน้าที่เป็นตัวเปรียบเทียบว่าการรวมต้นไม้ให้ประโยชน์เพียงใดบนชุดข้อมูลเดียวกัน

## 2.3 การรวมแบบจำลอง Bagging และ Random Forest

### 2.3.1 การโหวตและการเฉลี่ย

การเรียนรู้แบบกลุ่ม (Ensemble Learning) รวมผลจากแบบจำลองหลายตัว หากมีแบบจำลอง $B$ ตัว การโหวตจากป้ายคำตอบ (Hard Voting) เลือกคลาสที่ได้เสียงมากที่สุด

$$
\hat y=\arg\max_{c\in\mathcal C}\sum_{b=1}^{B}\mathbf{1}\{h_b(\mathbf{x})=c\}.
$$

สัญลักษณ์ $\mathbf{1}\{\cdot\}$ มีค่า 1 เมื่อเงื่อนไขเป็นจริงและ 0 ในกรณีอื่น สำหรับคำตอบ $(1,0,1)$ คลาส 1 ได้สองเสียง การเฉลี่ยความน่าจะเป็น (Soft Voting) ใช้ค่า $\bar p_c=B^{-1}\sum_{b=1}^{B}\hat p_{b,c}$ ก่อนเลือกคลาส ตัวอย่างเช่น คะแนนคลาสบวก $(0.51,0.52,0.10)$ ให้เสียงบวกสองจากสามเสียง แต่คะแนนเฉลี่ยประมาณ 0.377 จึงถูกจัดเป็นคลาส 0 ที่เกณฑ์ 0.5 วิธีรวมจึงมีผลต่อคำตัดสิน โดยเฉพาะเมื่อแบบจำลองให้คะแนนที่มีระดับความมั่นใจต่างกัน

### 2.3.2 การสุ่มแบบใส่คืนและการลดความแปรปรวน

Bagging ย่อมาจาก Bootstrap Aggregating แต่ละแบบจำลองฝึกจากชุดสุ่มแบบใส่คืน (Bootstrap Sample) ตัวอย่างเช่น จากดัชนี $[1,2,3,4]$ อาจสุ่มได้ $[4,1,4,2]$ แถวที่ 4 ปรากฏสองครั้งและแถวที่ 3 ไม่ปรากฏ แบบจำลองที่ได้จึงมีโอกาสเรียนรู้กฎต่างกัน การเฉลี่ยช่วยลดผลของต้นไม้ที่ตอบสุดขั้วบางต้น หากคะแนนทุกต้นมีความแปรปรวนเท่ากับ $\sigma^2$ และมีสหสัมพันธ์ระหว่างคู่เท่ากับ $\rho$ ความแปรปรวนของค่าเฉลี่ยในกรณีสมมตินี้คือ

$$
\operatorname{Var}(\bar s)=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).
$$

เมื่อคะแนนมีความสัมพันธ์กันสูง การเพิ่มจำนวนต้นไม้จะลดความแปรปรวนได้จำกัด สูตรนี้ช่วยอธิบายเหตุผลที่ Random Forest สุ่มกลุ่มคุณลักษณะผู้สมัครที่จุดแบ่ง โดยปกติใช้ร่วมกับการสุ่มแถวแบบ Bootstrap เพื่อให้ต้นไม้มีความแตกต่างมากขึ้น ใน `RandomForestClassifier` การทำนายใช้ค่าเฉลี่ยความน่าจะเป็นของต้นไม้แต่ละต้น ประสิทธิผลขึ้นกับทั้งความแม่นของต้นไม้และความหลากหลายของคำตอบ การเพิ่มจำนวนต้นไม้มักเพิ่มเวลาและหน่วยความจำ และคะแนนชุดตรวจสอบอาจขึ้นหรือลงเมื่อจำนวนต้นไม้เปลี่ยน

## 2.4 Boosting และแบบจำลองกลุ่มต้นไม้สมัยใหม่

### 2.4.1 การปรับปรุงคะแนนเป็นลำดับ

Boosting เพิ่มแบบจำลองฐานทีละตัว โดยแบบจำลองถัดไปสร้างจากข้อมูลเกี่ยวกับข้อผิดพลาดหรือทิศทางการปรับปรุงของแบบจำลองรวมปัจจุบัน ใน Gradient Boosting ต้นไม้ใหม่พยายามประมาณค่าลบของอนุพันธ์ของฟังก์ชันสูญเสียเทียบกับคะแนนปัจจุบัน สามารถเขียนการอัปเดตในรูปทั่วไปได้เป็น

$$
F_m(\mathbf{x})=F_{m-1}(\mathbf{x})+\eta h_m(\mathbf{x}),
$$

โดย $F_m$ คือคะแนนรวมหลังขั้นที่ $m$ และ $\eta$ คืออัตราการเรียนรู้ (Learning Rate) สมมติว่าคะแนนดิบปัจจุบันคือ 0.4 ต้นไม้ใหม่เสนอการแก้ไข $-0.6$ และ $\eta=0.1$ คะแนนดิบใหม่จะเป็น $0.4+0.1(-0.6)=0.34$ ในการจำแนกสองคลาสแบบ Logistic คะแนนดิบดังกล่าวจึงถูกแปลงเป็นค่าความน่าจะเป็นในขั้นทำนาย

สำหรับความสูญเสียแบบ Binary Log Loss ให้ $p_i=1/(1+e^{-F(\mathbf{x}_i)})$ จะได้

$$
\ell(y_i,p_i)=-y_i\log p_i-(1-y_i)\log(1-p_i),
\qquad
-\frac{\partial\ell}{\partial F}=y_i-p_i.
$$

หากค่าจริงเป็น 1 และโมเดลปัจจุบันให้ $p_i=0.2$ ค่า $y_i-p_i=0.8$ ชี้ทิศทางให้เพิ่มคะแนนดิบสำหรับตัวอย่างนั้น ต้นไม้หนึ่งต้นต้องประมาณทิศทางแก้ไขหลายตัวอย่างพร้อมกัน การลด Learning Rate ทำให้แต่ละต้นเปลี่ยนคะแนนน้อยลงและอาจต้องเพิ่มจำนวนต้นไม้ ส่วนการใช้ต้นไม้ลึกเกินไปอาจทำให้เรียนรู้รายละเอียดเฉพาะของชุดฝึก

### 2.4.2 XGBoost, LightGBM และ CatBoost

| แบบจำลอง | กลไกที่ควรเข้าใจในระดับเบื้องต้น | ตัวแปรที่ใช้ทดลอง |
|---|---|---|
| Gradient Boosting | เพิ่มต้นไม้เพื่อปรับคะแนนตามทิศทางลดความสูญเสีย | จำนวนต้นไม้ ความลึก และ Learning Rate |
| XGBoost | ใช้ข้อมูลอนุพันธ์ของความสูญเสียประกอบการสร้างต้นไม้ และมีพจน์ลงโทษความซับซ้อน | `n_estimators`, `max_depth`, `learning_rate` และน้ำหนักคลาสบวก |
| LightGBM | จัดค่าคุณลักษณะเป็นช่วงเพื่อช่วยค้นจุดแบ่ง และขยายใบที่ให้ผลปรับปรุงสูง | `num_leaves`, `max_depth` และขนาดขั้นต่ำของใบ |
| CatBoost | มีวิธีใช้สถิติของตัวแปรหมวดหมู่แบบมีลำดับสำหรับกรณีที่ระบุคอลัมน์หมวดหมู่ | `iterations`, `depth`, `learning_rate` และ `cat_features` เมื่อข้อมูลมีหมวดหมู่ |

ข้อมูลเครือข่ายจำลองในบทนี้ประกอบด้วยตัวเลขทั้งหมด การทดลองจึงเปรียบเทียบพฤติกรรมของตัวจำแนกบนข้อมูลเดียวกัน และไม่ได้ทดสอบความสามารถเฉพาะของ CatBoost ในการประมวลผลหมวดหมู่ การเปรียบเทียบค่าตั้งต้นที่เลือกไว้เป็นการเปรียบเทียบ **การตั้งค่าที่ทดลอง** จึงต้องบันทึกค่าพารามิเตอร์ งบคำนวณ และสัดส่วนข้อมูลประกอบการอ่านผล

## 2.5 การเรียนรู้จากข้อมูลคลาสไม่สมดุล

### 2.5.1 สัดส่วนคลาสและผลต่อแบบจำลอง

ใน CSV ที่แนบมีข้อมูล 3,000 แถว คุณลักษณะตัวเลข 10 ตัว ปกติ 2,850 แถว และผิดปกติ 150 แถว อัตราส่วน 95:5 ทำให้ระบบที่ตอบว่าปกติทุกครั้งมี Accuracy 95% แต่ตรวจพบรายการผิดปกติ 0 รายการ ตัวอย่างนี้แสดงว่าความแม่นยำรวมอาจสะท้อนความสำเร็จในคลาสใหญ่เป็นส่วนมาก การแบ่งแบบ Stratified ช่วยรักษาสัดส่วนคลาสในชุดฝึก ชุดตรวจสอบ และชุดทดสอบ จึงทำให้ชุดประเมินยังสะท้อนเงื่อนไขที่ต้องการศึกษา

### 2.5.2 ปรับจำนวนตัวอย่างในชุดฝึก

| วิธี | การดำเนินการ | ผลที่ควรตรวจ |
|---|---|---|
| Random Undersampling | สุ่มลดจำนวนตัวอย่างจากคลาสใหญ่ | อาจสูญเสียตัวอย่างปกติที่ช่วยจำแนกกรณีใกล้ขอบเขต |
| Random Oversampling | สุ่มเพิ่มสำเนาตัวอย่างจากคลาสเล็ก | เพิ่มสัดส่วนที่โมเดลเห็น แต่ไม่เพิ่มรูปแบบใหม่ของข้อมูล |
| SMOTE | สร้างจุดใหม่จากตัวอย่างคลาสเล็กและเพื่อนบ้านคลาสเดียวกัน | จุดใหม่อาจอยู่ในพื้นที่ซ้อนทับหรือไม่สอดคล้องกับข้อจำกัดของตัวแปร |

ใน SMOTE ให้ $\mathbf x_i$ เป็นตัวอย่างคลาสเล็ก และ $\mathbf x_j$ เป็นตัวอย่างที่สุ่มเลือกจากเพื่อนบ้านคลาสเดียวกัน จะสร้างจุดใหม่ด้วย

$$
\tilde{\mathbf x}=\mathbf x_i+\lambda(\mathbf x_j-\mathbf x_i),
\qquad 0\leq\lambda\leq1.
$$

เมื่อ $\mathbf x_i=(2,4)$, $\mathbf x_j=(6,8)$ และ $\lambda=0.25$ จะได้ $\tilde{\mathbf x}=(3,5)$ จุดใหม่นี้เพิ่มตัวอย่างบนช่วงระหว่างสองจุดที่มีอยู่เดิม ความหมายของตำแหน่งจึงขึ้นกับคุณลักษณะและมาตราส่วน หากคอลัมน์เป็นรหัสหมวดหมู่ ค่า 1.25 ที่เกิดจากการแทรกระหว่างรหัสอาจไม่มีความหมาย กรณีข้อมูลผสมควรพิจารณาวิธีที่รองรับหมวดหมู่ เช่น SMOTENC การปรับมาตราส่วนก่อนหาเพื่อนบ้านช่วยลดอิทธิพลจากความต่างของหน่วยวัดในข้อมูลเชิงตัวเลข

การทำ Resampling ต้องอยู่หลังการแบ่งชุด และทำเฉพาะช่วงฝึก หากทำ Oversampling ก่อนแบ่ง สำเนาของตัวอย่างเดียวกันอาจอยู่ทั้งในชุดฝึกและชุดตรวจสอบ สำหรับ Cross-validation ตัวแปลงและ Sampler ต้องถูกฝึกใหม่ภายในข้อมูลฝึกของแต่ละ Fold ส่วนข้อมูลตรวจสอบและทดสอบคงสัดส่วนเดิม

### 2.5.3 การถ่วงน้ำหนักและการเปลี่ยนเกณฑ์ตัดสิน

การถ่วงน้ำหนักเพิ่มผลของข้อผิดพลาดในคลาสที่สนใจระหว่างฝึก ตัวอย่างความสูญเสียถ่วงน้ำหนักคือ

$$
L_w=\frac{\sum_i w_{y_i}\ell(y_i,\hat p_i)}{\sum_i w_{y_i}}.
$$

เมื่อใช้ `class_weight="balanced"` ในแบบจำลองที่รองรับ น้ำหนักเบื้องต้นของคลาส $c$ คำนวณเป็น $w_c=n/(K n_c)$ โดย $K$ คือจำนวนคลาส และ $n_c$ คือจำนวนตัวอย่างคลาสนั้นในชุดฝึก จากชุดฝึก 1,800 แถวที่มีตัวอย่างคลาสบวก 90 แถว จะได้ $w_1=10$ และ $w_0\approx0.526$ สำหรับ XGBoost แบบสองคลาส ค่า `scale_pos_weight` ที่เริ่มทดลองได้คือ $n_0/n_1=19$ โดยนับจากชุดฝึก การถ่วงน้ำหนักอาจเปลี่ยนทั้งลำดับคะแนนและการสอบเทียบของคะแนน

การเปลี่ยน Threshold เปลี่ยนคำตัดสินหลังฝึก เมื่อใช้คะแนนชุดเดียวกันและลดเกณฑ์ จำนวนรายการที่ถูกตัดสินเป็นบวกจะไม่ลดลง Recall จึงไม่ลดลง ส่วน Precision อาจสูงขึ้นหรือลดลงตามองค์ประกอบของรายการที่เพิ่มเข้ามา การเลือกเกณฑ์ควรยึดวัตถุประสงค์ เช่น ให้น้ำหนักกับการตรวจพบหรือจำกัดจำนวนแจ้งเตือน และใช้ชุดตรวจสอบในการเลือก

## 2.6 การวัดผลและการอ่านความผิดพลาด

### 2.6.1 ตารางความสับสนและตัวชี้วัด

กำหนดแถวเป็นคลาสจริงและคอลัมน์เป็นคลาสที่ทำนาย ตามลำดับปกติและผิดปกติ

| คลาสจริง | ทำนายปกติ | ทำนายผิดปกติ |
|---|---:|---:|
| ปกติ | TN ลบจริง | FP บวกลวง |
| ผิดปกติ | FN ลบลวง | TP บวกจริง |

FP คือรายการปกติที่ถูกรายงานว่าผิดปกติ ส่วน FN คือรายการผิดปกติที่ระบบพลาด ตัวชี้วัดสำคัญคือ

$$
\begin{aligned}
\mathrm{Accuracy}&=\frac{TP+TN}{TP+TN+FP+FN},\\
\mathrm{Precision}&=\frac{TP}{TP+FP}, \qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\\
F_1&=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}
=\frac{2TP}{2TP+FP+FN},\\
\mathrm{Balanced\ Accuracy}&=\frac{1}{2}
\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
\end{aligned}
$$

Precision ตอบว่าในบรรดารายการที่ระบบแจ้งเตือน มีรายการผิดปกติจริงเท่าใด Recall ตอบว่าในบรรดารายการผิดปกติทั้งหมด ระบบตรวจพบเท่าใด F1 เป็นค่าเฉลี่ยฮาร์มอนิกที่ลดลงเมื่อค่าใดค่าหนึ่งต่ำ ส่วน Balanced Accuracy เฉลี่ย Recall ของทั้งสองคลาส หากไม่มีการแจ้งเตือนเลย ตัวหารของ Precision เป็นศูนย์ ปฏิบัติการกำหนดให้โปรแกรมรายงานเป็น 0 ด้วย `zero_division=0` และควรอ่านร่วมกับจำนวนคำทำนายบวก

**ตัวอย่างคำนวณ** ในชุด 200 รายการ มีรายการผิดปกติจริง 10 รายการ ระบบตรวจพบ 7 และแจ้งผิดอีก 8 จะได้ $TP=7$, $FN=3$, $FP=8$, $TN=182$ ดังนั้น Accuracy = 94.5%, Precision ≈ 46.7%, Recall = 70.0%, F1 = 56.0% และ Balanced Accuracy ≈ 82.9% หากตอบปกติทุกครั้งบนข้อมูลเดียวกัน Accuracy จะเป็น 95% แต่ Recall เป็น 0% ผลสองแบบนี้อธิบายว่าตัวชี้วัดต่างกันสามารถจัดลำดับแบบจำลองต่างกัน

### 2.6.2 เส้นโค้ง Precision–Recall และ Average Precision

เส้นโค้ง Precision–Recall แสดงผลจากการเลื่อน Threshold หลายระดับ โดยคำนวณคู่ Recall และ Precision ในแต่ละจุด Average Precision (AP) สรุปคุณภาพการจัดลำดับคะแนนด้วย

$$
AP=\sum_{k}(R_k-R_{k-1})P_k
$$

เมื่อเรียงจุดให้ Recall เพิ่มขึ้น $R_k$ คือ Recall และ $P_k$ คือ Precision ที่จุดนั้น ผลรวมนี้ถ่วงด้วยปริมาณ Recall ที่เพิ่มขึ้น วิธีคำนวณจึงต่างจากการใช้สูตรสี่เหลี่ยมคางหมูหาพื้นที่ใต้เส้นโค้ง คะแนนคงที่ทุกแถวให้ AP เท่ากับสัดส่วนคลาสบวก เช่น 0.05 ในชุดตรวจสอบของบทนี้ สำหรับงานหลายคลาสให้รายงาน Precision, Recall และ F1 รายคลาสก่อนสรุป ค่า Macro-F1 คือค่าเฉลี่ย F1 ที่ให้ทุกคลาสมีน้ำหนักเท่ากัน

## 2.7 ปฏิบัติการเปรียบเทียบแบบจำลอง

เริ่มด้วย Python ที่มี `numpy`, `pandas`, `matplotlib` และ `scikit-learn` วาง CSV ที่แนบในไดเรกทอรีทำงาน แล้วรันบล็อกหลักตามลำดับใน Notebook เดียวกัน ส่วนทดลองเพิ่มเติมใช้ `imbalanced-learn`, `xgboost`, `lightgbm` และ `catboost` ตามป้ายกำกับของแต่ละบล็อก สามารถติดตั้งด้วย `python -m pip install imbalanced-learn xgboost lightgbm catboost` ในเทอร์มินัล หรือใช้ `%pip install imbalanced-learn xgboost lightgbm catboost` ในเซลล์ Notebook ที่แยกจากโค้ดหลัก

### 2.7.1 อ่านข้อมูลและแบ่งชุด

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

SEED = 42
data = pd.read_csv("network_anomaly(2).csv")
features = [f"feature_{i}" for i in range(1, 11)]
X = data[features]
y = data["target"]

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED,
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED,
)
print(y.value_counts().sort_index())
print("Train / Validation / Test:", len(y_train), len(y_val), len(y_test))
print("Positive cases in train and validation:", y_train.sum(), y_val.sum())
```

1. รายการ `features` ระบุชื่อคอลัมน์อินพุตทั้งสิบ ส่วน `target` ถูกแยกเป็น `y` จึงไม่ถูกนำเข้าโมเดลในฐานะคุณลักษณะ
2. รอบแรกกัน 20% เป็น Test และรอบที่สองใช้ 25% ของส่วนพัฒนาเป็น Validation จึงได้ 1,800 / 600 / 600 แถวตามลำดับ ชุดฝึกมีคลาสบวก 90 แถว ชุดตรวจสอบมี 30 แถว
3. การทดลองในบทนี้คง Test ที่กันไว้สำหรับบทที่ 4 ซึ่งจะอธิบายวิธีปรับไฮเปอร์พารามิเตอร์และประเมินขั้นสุดท้าย

### 2.7.2 ฝึกแบบจำลองและสร้างตารางคะแนน

```python
from time import perf_counter

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score,
)
from sklearn.tree import DecisionTreeClassifier

candidates = {
    "Majority": DummyClassifier(strategy="most_frequent"),
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random forest 20": RandomForestClassifier(
        n_estimators=20, max_depth=6, random_state=SEED, n_jobs=2,
    ),
    "Random forest 100": RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=SEED, n_jobs=2,
    ),
    "Random forest weighted": RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced",
        random_state=SEED, n_jobs=2,
    ),
    "Gradient boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED,
    ),
}

validation_scores = {}
rows = []


def measure(y_true, predicted, scores):
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "ap": average_precision_score(y_true, scores),
    }


def evaluate_models(models):
    for name, model in models.items():
        start = perf_counter()
        model.fit(X_train, y_train)
        elapsed = perf_counter() - start
        positive_column = list(model.classes_).index(1)
        scores = model.predict_proba(X_val)[:, positive_column]
        validation_scores[name] = scores
        predicted = (scores >= 0.50).astype(int)
        rows.append({
            "model": name,
            "threshold": 0.50,
            "fit_seconds": elapsed,
            **measure(y_val, predicted, scores),
        })


evaluate_models(candidates)
print(pd.DataFrame(rows).sort_values("f1", ascending=False).round(3).to_string(index=False))
```

1. `candidates` รวบรวมแบบจำลองที่ใช้สัดส่วนข้อมูลตรงกัน การเปลี่ยนจำนวนต้นไม้จาก 20 เป็น 100 โดยคงความลึกไว้ใช้ศึกษาผลของจำนวนต้น ส่วนการถ่วงน้ำหนักเปรียบเทียบกับป่าสุ่ม 100 ต้นที่ไม่ถ่วงน้ำหนัก
2. `model.classes_` ระบุลำดับคอลัมน์ผลทำนาย `index(1)` จึงชี้คอลัมน์ของคลาสบวกโดยตรง แล้วใช้เกณฑ์ 0.50 เหมือนกันทุกตัว
3. `fit_seconds` วัดเวลาฝึก วัดเพื่อเปรียบเทียบคร่าว ๆ ในสภาพแวดล้อมเดียวกัน เพราะเวลาเปลี่ยนตามเครื่องและภาระงาน เมื่อวัด AP โปรแกรมใช้คะแนนก่อนตัดเกณฑ์ ส่วนตัวชี้วัดที่เหลือใช้ป้ายคำตอบที่ตัดเกณฑ์แล้ว

### 2.7.3 ทดลองเสริม Resampling และแบบจำลอง Boosting สมัยใหม่

รันบล็อกต่อไปนี้เมื่อมีแพ็กเกจเพิ่มเติมครบ แล้วจึงไปหัวข้อ 2.7.4 หากใช้เฉพาะไลบรารีหลัก ให้ข้ามบล็อกนี้ได้

```python
from catboost import CatBoostClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import make_pipeline as make_sampling_pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

samplers = {
    "RF undersampling": RandomUnderSampler(random_state=SEED),
    "RF oversampling": RandomOverSampler(random_state=SEED),
    "RF SMOTE": SMOTE(random_state=SEED),
}
extra_candidates = {
    name: make_sampling_pipeline(
        StandardScaler(),
        sampler,
        RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=SEED, n_jobs=2,
        ),
    )
    for name, sampler in samplers.items()
}

xgb_options = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    eval_metric="logloss", random_state=SEED, n_jobs=2,
)
training_counts = y_train.value_counts()
extra_candidates.update({
    "XGBoost": XGBClassifier(**xgb_options),
    "XGBoost weighted": XGBClassifier(
        **xgb_options, scale_pos_weight=training_counts[0] / training_counts[1],
    ),
    "XGBoost SMOTE": make_sampling_pipeline(
        StandardScaler(), SMOTE(random_state=SEED), XGBClassifier(**xgb_options),
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        random_state=SEED, n_jobs=2, verbosity=-1,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=100, depth=3, learning_rate=0.1,
        random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False,
    ),
})
evaluate_models(extra_candidates)
print(pd.DataFrame(rows).sort_values("f1", ascending=False).round(3).to_string(index=False))
```

1. Pipeline ของ `imbalanced-learn` ใช้ Sampler ใน `fit()` และข้าม Sampler ตอน `predict_proba()` จึงคงแถวและสัดส่วนคลาสของ Validation ไว้
2. `StandardScaler` ฝึกจากข้อมูลก่อนสุ่มตัวอย่างและทำให้ระยะสำหรับ SMOTE อยู่ในมาตราส่วนที่เทียบกันได้ ในชุดทดลอง Resampling ของป่าสุ่มใช้ขั้นตอน Scaling เหมือนกันเพื่อเน้นความต่างของวิธีสุ่ม สำหรับต้นไม้ Scaling เพียงอย่างเดียวมักไม่จำเป็น
3. `training_counts` หาค่าอัตราส่วนคลาสจากชุดฝึกสำหรับ XGBoost แบบถ่วงน้ำหนัก การเปรียบเทียบนี้ใช้จำนวนรอบสร้างต้นไม้และ Learning Rate ใกล้เคียงกันในกลุ่ม Boosting แต่พารามิเตอร์ของแต่ละไลบรารีมีความหมายเฉพาะของตนเอง

### 2.7.4 เลือกเกณฑ์จาก Validation และแสดงผล

```python
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

report = pd.DataFrame(rows)
ranked = report.sort_values(["f1", "ap"], ascending=False, kind="stable")
best_name = ranked.iloc[0]["model"]
best_scores = validation_scores[best_name]

threshold_rows = []
for threshold in (0.20, 0.35, 0.50, 0.65, 0.80):
    predicted = (best_scores >= threshold).astype(int)
    threshold_rows.append({
        "threshold": threshold, **measure(y_val, predicted, best_scores),
    })

threshold_report = pd.DataFrame(threshold_rows).sort_values(
    ["f1", "threshold"], ascending=[False, False],
)
chosen_threshold = float(threshold_report.iloc[0]["threshold"])
chosen_predictions = (best_scores >= chosen_threshold).astype(int)
print("Selected model at threshold 0.50:", best_name)
print(threshold_report.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(
    y_val, chosen_predictions, labels=[0, 1],
    display_labels=["Normal", "Anomaly"], ax=axes[0], colorbar=False,
)
PrecisionRecallDisplay.from_predictions(y_val, best_scores, ax=axes[1])
axes[0].set_title(f"Validation at threshold {chosen_threshold:.2f}")
axes[1].set_title("Validation Precision–Recall")
fig.tight_layout()
plt.show()
```

1. โปรแกรมเลือกโมเดลจาก F1 ของคลาสบวกที่เกณฑ์ 0.50 โดยใช้ AP ตัดสินเมื่อ F1 เท่ากัน จากนั้นจึงเลือกเกณฑ์สำหรับโมเดลเดียว วิธีสองขั้นนี้เป็นการสาธิตการปรับเกณฑ์ ผลลำดับโมเดลอาจเปลี่ยนหากปรับเกณฑ์ของทุกโมเดลด้วยงบค้นหาเดียวกัน
2. F1 ที่เท่ากันในการค้นหาเกณฑ์จะเลือกเกณฑ์สูงกว่า การตรวจ TP, FP, FN และ TN หลังเลือกช่วยประเมินจำนวนการแจ้งเตือนจริง ส่วน AP คงเดิมตลอดบล็อกเพราะยังใช้ชุดคะแนนชุดเดียวกัน
3. กราฟและคะแนนทั้งหมดในบล็อกเป็นผลชุดตรวจสอบ คะแนนของเกณฑ์ที่ถูกเลือกจึงมีอิทธิพลจากการค้นหาบนชุดเดียวกัน การรายงานทั่วไปของแบบจำลองที่เลือกจะดำเนินการกับชุดทดสอบในบทที่ 4

**ผลจากการรันกับ CSV ที่แนบและ Seed 42** ตารางนี้รายงานผลชุดตรวจสอบที่เกณฑ์ 0.50

| การตั้งค่า | Recall | F1 | AP |
|---|---:|---:|---:|
| Majority baseline | 0.000 | 0.000 | 0.050 |
| Decision Tree | 0.367 | 0.512 | 0.419 |
| Random Forest 100 | 0.400 | 0.571 | 0.749 |
| Random Forest ถ่วงน้ำหนัก | 0.733 | 0.647 | 0.649 |
| Gradient Boosting | 0.567 | 0.694 | 0.795 |
| XGBoost | 0.633 | 0.731 | 0.832 |
| XGBoost ถ่วงน้ำหนัก | 0.800 | 0.696 | 0.755 |
| XGBoost ร่วมกับ SMOTE | 0.833 | 0.641 | 0.788 |

ถ้ารันเฉพาะชุดหลัก Gradient Boosting ถูกเลือก และเกณฑ์ 0.20 ให้ F1 เท่ากับ 0.741 ในกลุ่มเกณฑ์ที่ทดลอง เมื่อรวมชุดเสริม XGBoost ถูกเลือก และเกณฑ์ 0.65 ให้ F1 เท่ากับ 0.750 ที่เกณฑ์นี้ตรวจพบ 18 จาก 30 รายการโดยไม่มีการแจ้งเตือนผิด ส่วนเกณฑ์ 0.20 ตรวจพบ 23 รายการและแจ้งเตือนผิด 10 รายการ ผลบนข้อมูลจำลองและการแบ่งครั้งเดียวใช้ฝึกตีความทางเลือกระหว่างการตรวจพบกับภาระการตรวจแจ้งเตือน

### 2.7.5 กรณีศึกษาเสริม Iris แบบหลายคลาส

```python
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report

iris = load_iris(as_frame=True)
Xi_train, Xi_val, yi_train, yi_val = train_test_split(
    iris.data, iris.target, test_size=0.25,
    stratify=iris.target, random_state=SEED,
)
iris_models = {
    "Iris tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
    "Iris forest": RandomForestClassifier(
        n_estimators=100, max_depth=3, random_state=SEED, n_jobs=2,
    ),
}
for name, model in iris_models.items():
    model.fit(Xi_train, yi_train)
    predicted = model.predict(Xi_val)
    print(name)
    print(classification_report(
        yi_val, predicted, labels=[0, 1, 2],
        target_names=iris.target_names, zero_division=0,
    ))
```

Iris มีคุณลักษณะสี่คอลัมน์จากความกว้างและความยาวของกลีบเลี้ยงและกลีบดอกและเป้าหมายสามสายพันธุ์ `stratify` ช่วยให้ทุกสายพันธุ์ปรากฏในการประเมิน ส่วน `classification_report()` แสดงคะแนนรายคลาสและจำนวนตัวอย่างจริงในคอลัมน์ `support` หากต้องการรู้ว่าสายพันธุ์ใดสลับกับสายพันธุ์ใด ให้สร้าง Confusion Matrix ขนาด $3\times3$ ด้วยลำดับเดียวกับ `iris.target_names` ตัวอย่างนี้ใช้ชุดตรวจสอบเพื่อฝึกอ่านผลหลายคลาส และแยกจากชุดทดสอบของกรณีเครือข่าย

## สรุปท้ายบท

งานจำแนกประเภทประกอบด้วยการสร้างคะแนนและการแปลงคะแนนเป็นป้ายตัดสิน Bagging และ Random Forest ใช้ความหลากหลายของต้นไม้ช่วยลดความแปรปรวน ส่วน Boosting สร้างต้นไม้เป็นลำดับเพื่อปรับคะแนนไปในทิศทางลดความสูญเสีย สำหรับข้อมูลคลาสไม่สมดุล การสุ่มตัวอย่างและถ่วงน้ำหนักเปลี่ยนกระบวนการฝึก ขณะที่การเปลี่ยนเกณฑ์เปลี่ยนกฎหลังการฝึก การประเมินจึงควรระบุทั้งชุดข้อมูล เกณฑ์ตัดสิน และตัวชี้วัด พร้อมแยกชุดตรวจสอบสำหรับการตัดสินใจออกจากชุดทดสอบขั้นสุดท้าย

## แบบฝึกหัดท้ายบท

1. คะแนนคลาสบวกคือ 0.18, 0.42, 0.55 และ 0.71 โดยค่าจริงคือ 0, 1, 0 และ 1 ตามลำดับ จงสร้าง Confusion Matrix ที่เกณฑ์ 0.50 และ 0.40 แล้วคำนวณ Precision, Recall และ F1 ของทั้งสองกรณี
2. ต้นไม้สามต้นให้คะแนนคลาสบวก 0.49, 0.49 และ 0.95 จงหาผลจาก Hard Voting ที่เกณฑ์รายต้น 0.50 และผลจากการเฉลี่ยคะแนนแล้วตัดเกณฑ์ 0.50 อธิบายความแตกต่างของผล
3. จงคำนวณจุด SMOTE ระหว่าง $(4,6)$ และ $(10,12)$ เมื่อ $\lambda=0.4$ แล้วอธิบายว่าเหตุใดการแทนทำเลด้วยรหัสจำนวนเต็มเพื่อใช้ SMOTE แบบตรง ๆ จึงอาจให้ตัวอย่างที่ไร้ความหมาย
4. เพิ่ม Random Forest ที่ใช้ 50 ต้นโดยคงค่าที่เหลือ แล้วเปรียบเทียบ F1, AP และเวลาฝึกบน Validation อธิบายว่าข้อมูลที่ได้รองรับข้อสรุปอะไรเกี่ยวกับจำนวนต้นไม้
5. ผู้ดูแลยอมตรวจการแจ้งเตือนได้ไม่เกิน 35 รายการในชุดตรวจสอบ จงปรับเกณฑ์ให้ Recall สูงที่สุดในกลุ่มเกณฑ์ที่ไม่เกินข้อจำกัดนี้ ระบุ TP, FP และ FN ของเกณฑ์ที่เลือก
6. ให้ Generative AI ช่วยร่างโค้ดสร้างตารางความสับสนสามคลาสของ Iris แล้วใช้ตัวอย่างขนาดเล็กที่คำนวณด้วยมือตรวจลำดับแถว คอลัมน์ และค่าผลรวมบนแนวทแยงก่อนใช้กับข้อมูลจริง

## เอกสารและชุดข้อมูลที่ใช้จัดทำบท

- `adv_ml(1).md` ส่วนการจำแนกประเภท การเรียนรู้แบบกลุ่ม คลาสไม่สมดุล และการวัดผล
- `02_classification(2).ipynb` และ `README_02(2).md` กรอบกิจกรรม เป้าหมายของการเปรียบเทียบ และเงื่อนไขสงวนชุด Test
- `network_anomaly(2).csv` ชุดข้อมูลจำลองประกอบโปรแกรม ไม่ได้เก็บจากการใช้งานเครือข่ายจริง
