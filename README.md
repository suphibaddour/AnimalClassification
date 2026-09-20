# 🐾 Hayvan Görüntü Sınıflandırma — EfficientNetB2

Bu proje, hayvan görüntülerinin **10 farklı sınıfa** ayrılması amacıyla geliştirilmiş bir derin öğrenme görüntü sınıflandırma projesidir.

Model olarak **EfficientNetB2** kullanılmış ve **Transfer Learning + Fine-Tuning** yaklaşımı uygulanmıştır.

Model eğitildikten sonra performansı çeşitli sınıflandırma metrikleri ile değerlendirilmekte ve son aşamada **ONNX formatına dönüştürülmektedir.**

---

## 📌 Sınıflar

Model toplam **10 hayvan sınıfı** üzerinde çalışmaktadır:

| Label | Sınıf      |
| ----: | ---------- |
|     0 | cane       |
|     1 | cavallo    |
|     2 | elefante   |
|     3 | farfalla   |
|     4 | gallina    |
|     5 | gatto      |
|     6 | mucca      |
|     7 | pecora     |
|     8 | ragno      |
|     9 | scoiattolo |

Sınıf isimleri veri setindeki klasör isimlerinden alınmaktadır.

---

# 🧠 Kullanılan Model

Projede:

**EfficientNetB2**

kullanılmıştır.

Model ImageNet üzerinde önceden eğitilmiş ağırlıklarla başlatılmaktadır:

```python
base_model = EfficientNetB2(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)
```

EfficientNet'in orijinal classification head kısmı kullanılmamış, bunun yerine projeye özel bir classification head oluşturulmuştur.

Modelin son kısmı:

```text
EfficientNetB2
      ↓
GlobalAveragePooling2D
      ↓
Dropout(0.4)
      ↓
Dense(512, ReLU)
      ↓
Dropout(0.3)
      ↓
Dense(num_classes, Softmax)
```

---

# 🔄 Eğitim Yaklaşımı

Projede iki aşamalı eğitim uygulanmaktadır:

```text
1. Transfer Learning
        ↓
2. Fine-Tuning
```

Bu yaklaşımın temel amacı, ImageNet üzerinde öğrenilmiş genel görsel özelliklerden yararlanmak ve daha sonra modeli mevcut hayvan veri setine adapte etmektir.

---

# 1️⃣ Transfer Learning

İlk aşamada EfficientNetB2'nin tüm temel katmanları dondurulur:

```python
base_model.trainable = False
```

Bu aşamada EfficientNetB2'nin önceden öğrenilmiş ağırlıkları değiştirilmez.

Sadece oluşturulan yeni classification head eğitilir.

Kullanılan optimizer:

```python
Adam(learning_rate=1e-3)
```

Loss:

```python
categorical_crossentropy
```

Metric:

```python
accuracy
```

Eğitim:

```python
history_head = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, lr_reduce]
)
```

Varsayılan epoch sayısı:

```python
EPOCHS = 30
```

Ancak `EarlyStopping` kullanıldığı için modelin gerçekten 30 epoch çalışacağı garanti değildir.

---

# 2️⃣ Fine-Tuning

İlk eğitim aşamasından sonra modelin son katmanlarının bir kısmı eğitime açılır.

Kod:

```python
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True
```

Burada önemli nokta:

> EfficientNetB2'nin yalnızca **son 30 katmanı** fine-tuning için açılmaktadır.

Diğer katmanlar dondurulmaya devam eder.

Bu sayede modelin ImageNet üzerinde öğrendiği genel özellikler büyük ölçüde korunurken, son katmanlar hayvan sınıflandırma problemine adapte edilir.

---

## 🔽 Fine-Tuning Learning Rate

Fine-tuning aşamasında learning rate önemli ölçüde azaltılır:

```python
Adam(learning_rate=1e-5)
```

İlk aşamadaki:

```text
1e-3
```

learning rate'i yerine:

```text
1e-5
```

kullanılır.

Bu fark önemlidir.

### Neden?

Fine-tuning sırasında önceden eğitilmiş ağırlıklar zaten anlamlı özellikler içermektedir.

Learning rate çok yüksek tutulursa:

* önceden öğrenilmiş özellikler hızlı şekilde değişebilir,
* modelin ImageNet'ten öğrendiği faydalı bilgiler bozulabilir,
* eğitim kararsız hale gelebilir.

Bu nedenle fine-tuning sırasında daha küçük bir learning rate kullanılır.

```text
Transfer Learning
LR = 1e-3
       ↓
Classification Head öğrenir

Fine-Tuning
LR = 1e-5
       ↓
EfficientNet'in son 30 katmanı
veri setine adapte olur
```

Fine-tuning eğitim süreci:

```python
history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=[early_stop, lr_reduce]
)
```

Varsayılan fine-tuning epoch sayısı:

```python
FINE_TUNE_EPOCHS = 40
```

Ancak burada da `EarlyStopping` kullanıldığı için eğitim 40 epoch'a ulaşmadan durabilir.

---

# 🛑 Early Stopping

Modelde:

```python
EarlyStopping(
    patience=5,
    restore_best_weights=True
)
```

kullanılmaktadır.

Model validation performansında iyileşme olmadığında eğitim durdurulur.

`restore_best_weights=True` sayesinde eğitim sonunda modelin son ağırlıkları yerine, validation açısından en iyi durumdaki ağırlıklar geri yüklenir.

---

# 📉 Learning Rate Reduction

Eğitim sırasında:

```python
ReduceLROnPlateau(
    factor=0.3,
    patience=3,
    verbose=1
)
```

kullanılmaktadır.

Validation performansı belirli bir süre iyileşmediğinde learning rate:

```text
Yeni LR = Eski LR × 0.3
```

şeklinde azaltılır.

Bu mekanizma hem ilk eğitim hem de fine-tuning aşamasında kullanılmaktadır.

---

# 🖼️ Görüntü Ön İşleme

Model:

```text
224 × 224 × 3
```

boyutunda görüntü beklemektedir.

Kod:

```python
IMG_SIZE = (224, 224)
```

Görüntüler RGB formatına dönüştürülmektedir.

EfficientNet için:

```python
preprocess_input
```

kullanılmaktadır.

---

# 🔄 Data Augmentation

Training verisinde aşağıdaki augmentation işlemleri uygulanmaktadır:

```python
ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.15,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1,
    brightness_range=[0.9, 1.1]
)
```

Uygulanan işlemler:

* Horizontal Flip
* Rotation: ±15°
* Zoom: %10
* Brightness: 0.9–1.1

Amaç, modelin yalnızca eğitim görüntülerini ezberlemesini azaltmak ve farklı görüntü koşullarına karşı genelleme yeteneğini artırmaktır.

---

# 📊 Training / Validation Split

Veri setinin:

```text
%85 → Training
%15 → Validation
```

olarak ayrılması için:

```python
validation_split=0.15
```

kullanılmaktadır.

Training:

```python
subset="training"
```

Validation:

```python
subset="validation"
```

Validation verisinde augmentation uygulanmamaktadır.

Bu önemlidir çünkü validation seti modelin gerçek performansını daha doğru değerlendirmek amacıyla mümkün olduğunca değiştirilmeden kullanılmalıdır.

---

# 🏗️ Classification Head

EfficientNetB2'nin üzerine aşağıdaki yapı eklenmiştir:

```python
x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(num_classes, activation="softmax")(x)
```

### GlobalAveragePooling2D

CNN feature map'lerini tek boyutlu bir özellik vektörüne dönüştürür.

### Dropout(0.4)

Overfitting riskini azaltmaya yardımcı olur.

### Dense(512)

Öğrenilen özellikleri sınıflandırma görevine adapte eder.

### Dropout(0.3)

Ek regularization sağlar.

### Softmax

10 sınıf için sınıf olasılıklarını üretir.

---

# 📈 Model Değerlendirme

Eğitim sonrasında model validation veri seti üzerinde değerlendirilir.

Kullanılan temel metrik:

```text
Accuracy
```

Ayrıca:

```text
Classification Report
Confusion Matrix
ROC Curve
AUC
```

hesaplanmaktadır.

---

## Classification Report

Aşağıdaki metrikler sınıf bazında raporlanmaktadır:

```text
Precision
Recall
F1-score
Support
```

Kod:

```python
classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)
```

---

# 🔲 Confusion Matrix

Her sınıfın:

```text
Gerçek sınıf
       ↕
Tahmin edilen sınıf
```

ilişkisini görmek için confusion matrix oluşturulmaktadır.

```python
cm = confusion_matrix(y_true, y_pred)
```

Sonuç `seaborn` heatmap ile görselleştirilmektedir.

Bu grafik özellikle hangi hayvan sınıflarının birbiriyle karıştırıldığını görmek için kullanılabilir.

---

# 📉 ROC Curve ve AUC

Çok sınıflı sınıflandırma için her sınıfa ait ROC eğrisi hesaplanmaktadır.

Öncelikle gerçek etiketler binary forma dönüştürülür:

```python
y_true_bin = label_binarize(
    y_true,
    classes=range(num_classes)
)
```

Daha sonra her sınıf için:

```text
False Positive Rate (FPR)
True Positive Rate (TPR)
AUC
```

hesaplanmaktadır.

Her hayvan sınıfının ROC eğrisi ayrı olarak çizdirilmektedir.

---

# 💾 Model Kaydetme

Eğitim tamamlandıktan sonra model:

```python
model.save(MODEL_PATH)
```

ile kaydedilir.

Daha sonra tekrar yüklenebilir:

```python
model = tf.keras.models.load_model(MODEL_PATH)
```

---

# 📚 Training History

İki eğitim aşamasının history bilgileri birleştirilmektedir:

```python
acc = history_head.history["accuracy"] + \
      history_finetune.history["accuracy"]

val_acc = history_head.history["val_accuracy"] + \
          history_finetune.history["val_accuracy"]

loss = history_head.history["loss"] + \
       history_finetune.history["loss"]

val_loss = history_head.history["val_loss"] + \
           history_finetune.history["val_loss"]
```

Böylece grafiklerde:

```text
Transfer Learning
        +
Fine-Tuning
```

tek bir eğitim süreci gibi gösterilebilmektedir.

History bilgileri JSON olarak kaydedilmektedir.

---

# 🔄 Eğitim Akışının Özeti

Projenin genel pipeline'ı:

```text
Dataset
   │
   ▼
Image Loading
   │
   ▼
224 × 224 × 3
   │
   ▼
Data Augmentation
   │
   ▼
EfficientNetB2
(ImageNet Weights)
   │
   ▼
Base Model Frozen
   │
   ▼
Classification Head Training
LR = 1e-3
   │
   ▼
Early Stopping / LR Reduction
   │
   ▼
Fine-Tuning
Son 30 EfficientNet Katmanı
   │
   ▼
LR = 1e-5
   │
   ▼
Early Stopping / LR Reduction
   │
   ▼
Best Model
   │
   ├──────────────► Accuracy
   │
   ├──────────────► Classification Report
   │
   ├──────────────► Confusion Matrix
   │
   └──────────────► ROC / AUC
   │
   ▼
Saved Keras Model
   │
   ▼
ONNX Conversion
```

---

# ⚙️ Kullanılan Kütüphaneler

Projenin bağımlılıkları `requirements.txt` dosyasında bulunmaktadır.

Başlıca kullanılan kütüphaneler:

* NumPy
* TensorFlow
* TensorFlow Keras
* Matplotlib
* Seaborn
* Pillow
* imutils
* scikit-learn
* tf2onnx

Kurulum:

```bash
pip install -r requirements.txt
```

---

# 📁 Önerilen Proje Yapısı

```text
project/
│
├── dataset/
│   ├── cane/
│   ├── cavallo/
│   ├── elefante/
│   ├── farfalla/
│   ├── gallina/
│   ├── gatto/
│   ├── mucca/
│   ├── pecora/
│   ├── ragno/
│   └── scoiattolo/
│
├── config.py
├── requirements.txt
├── train.py
├── README.md
│
├── model/
│   └── model.keras
│
└── history/
    └── history.json
```

Dataset klasörlerinin doğrudan sınıf klasörlerini içermesi beklenmektedir.

Örneğin:

```text
dataset/
├── cane/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
│
├── gatto/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
```

---

# 🔧 Config

Dataset ve çıktı yolları `config.py` üzerinden yönetilmektedir.

Kod:

```python
DATASET_PATH = config.DATASET_PATH
MODEL_PATH   = config.MODEL_PATH
HISTORY_PATH = config.HISTORY_PATH
```

Bu nedenle dosya yollarının doğrudan ana eğitim koduna yazılması yerine `config.py` üzerinden yönetilmesi tercih edilmiştir.

---

# 🚀 Çalıştırma

Öncelikle gerekli paketler kurulmalıdır:

```bash
pip install -r requirements.txt
```

Daha sonra `config.py` içerisindeki yollar kontrol edilir.

Ardından:

```bash
python train.py
```

çalıştırılır.

Eğitim sırasında sırasıyla:

1. Dataset yüklenir.
2. Görüntüler görselleştirilir.
3. Training / validation generator oluşturulur.
4. EfficientNetB2 yüklenir.
5. Classification head eğitilir.
6. Fine-tuning gerçekleştirilir.
7. Eğitim history'si kaydedilir.
8. Model kaydedilir.
9. Accuracy / Loss grafikleri oluşturulur.
10. Classification Report oluşturulur.
11. Confusion Matrix oluşturulur.
12. ROC / AUC grafikleri oluşturulur.
13. Model ONNX formatına dönüştürülür.

---

# 🔌 ONNX Export

Eğitim tamamlandıktan sonra TensorFlow/Keras modeli ONNX formatına dönüştürülmektedir.

Kullanılan araç:

```python
tf2onnx
```

Dönüşüm:

```python
tf2onnx.convert.from_keras(
    model,
    input_signature=spec,
    output_path=onnx_model_path,
    opset=13
)
```

ONNX export sırasında:

```text
Input:
(None, 224, 224, 3)

Output:
(None, 10)
```

şeklinde bir model arayüzü hedeflenmektedir.

`None`, batch size'ın dinamik olduğunu ifade eder.

---

# ⚠️ Önemli Teknik Notlar

## 1. Fine-Tuning sırası önemlidir

Fine-tuning doğrudan başlangıçta yapılmamaktadır.

Önce:

```python
base_model.trainable = False
```

ile classification head eğitilir.

Daha sonra:

```python
base_model.layers[-30:].trainable = True
```

ile son 30 katman açılır.

Bu iki aşamalı yaklaşım projenin önemli parçalarından biridir.

---

## 2. Fine-Tuning sırasında Learning Rate düşürülmektedir

İlk aşama:

```text
1e-3
```

Fine-tuning:

```text
1e-5
```

Bu, pretrained ağırlıkların çok agresif şekilde değiştirilmesini önlemeye yardımcı olur.

---

## 3. Validation verisine augmentation uygulanmıyor

Training:

```text
Augmentation → Var
```

Validation:

```text
Augmentation → Yok
```

Bu nedenle validation performansı daha kontrollü şekilde ölçülmektedir.

---

## 4. `class_mode="categorical"`

Model:

```python
Dense(num_classes, activation="softmax")
```

kullandığı için:

```python
class_mode="categorical"
```

kullanılmaktadır.

Dolayısıyla loss:

```python
categorical_crossentropy
```

ile uyumludur.

---

# 📝 Teknik Not

Kodda ONNX çıktı yolu şu şekilde tanımlanmıştır:

```python
onnx_model_path = config.HISTORY_PATH
```

Burada dikkat edilmesi gereken nokta, ONNX modelinin history dosyasıyla aynı yolu kullanmamasıdır.

Daha doğru bir yapı örneği:

```python
ONNX_MODEL_PATH = "model/model.onnx"
```

ve:

```python
onnx_model_path = config.ONNX_MODEL_PATH
```

şeklinde ayrı bir ONNX çıktı yolu tanımlamaktır.

---

# 🎯 Projenin Temel Amacı

Bu projenin temel amacı:

> ImageNet üzerinde önceden eğitilmiş EfficientNetB2 modelini kullanarak, hayvan görüntülerini 10 farklı sınıfa ayıran bir görüntü sınıflandırma modeli geliştirmek ve modeli hem Keras hem de ONNX formatında kullanılabilir hale getirmektir.

Model eğitiminde **Transfer Learning ve Fine-Tuning** birlikte kullanılmıştır.

Özellikle fine-tuning aşamasında EfficientNetB2'nin yalnızca son 30 katmanı eğitime açılmış ve daha düşük bir learning rate (`1e-5`) kullanılmıştır.

---

# 📌 Teknolojiler

```text
Python
TensorFlow
Keras
EfficientNetB2
NumPy
OpenCV / Pillow
Scikit-learn
Matplotlib
Seaborn
tf2onnx
ONNX
```
