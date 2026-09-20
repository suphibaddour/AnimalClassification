import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from imutils import paths
from sklearn.utils import shuffle
from io import StringIO
import tf2onnx
import sys
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB2
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
FINE_TUNE_EPOCHS = 40

DATASET_PATH = r"D:\hs\raw-img"
MODEL_PATH   = r"D:\hs\YapayOgrenme\efficientnetB2_temiz.h5"
HISTORY_PATH = r"D:\hs\YapayOgrenme\efficientnetB2_history.json"
onnx_model_path = r"D:\hs\YapayOgrenme\efficientnetB2_temiz.onnx"


# Etiketler
hayvan_label = {
    "cane": 0,        # köpek
    "cavallo": 1,     # at
    "elefante": 2,    # fil
    "farfalla": 3,    # kelebek
    "gallina": 4,     # tavuk
    "gatto": 5,       # kedi
    "mucca": 6,       # inek
    "pecora": 7,      # koyun
    "ragno": 8,       # örümcek
    "scoiattolo": 9   # sincap
}

# VEri YÜkleme Ve Önişlme
def yukleme(path):
    ozellik= []
    etiket =[]
    
    resimlerin_yollari = sorted(list(paths.list_images(path)))
    for resim_yolu in resimlerin_yollari:
        try:
            resim = Image.open(resim_yolu)
            resim = resim.resize(IMG_SIZE)
            if resim.mode != 'RGB':
                resim = resim.convert('RGB')
                resim = np.array(resim) /255.0
        
            if resim.shape == (224, 224, 3):  
                ozellik.append(resim)
            else:
                print(f"HATA: {resim_yolu} - Boyutlar uyumsuz!")
            # Etiketleme     
                
            etiket = resim_yolu.split(os.path.sep)[-2]
            if etiket in hayvan_label:
                etiket.append(hayvan_label[etiket])
            else:
                print(f"Uyarı: '{etiket}' etiketi bulunamadı. Atlanıyor...")
                
        except Exception as e:
            print(f"HATA: {resim_yolu} yüklenemedi! Hata mesajı: {e}")
        
    ozellik , etiket = shuffle(ozellik, etiket, random_state=42)
    # Sonuç bilgisi
    print(f"özellik boyutu: {np.array(ozellik).shape}")
    print(f"Etiket sınıf sayısı: {len(np.unique(etiket))}")
    print(f"Gözlem sayısı: {len(etiket)}")
    return np.array(ozellik), np.array(etiket)

x , y = yukleme(DATASET_PATH)

#VEri GÖRSELLEŞTİRME

etiket_ters = {v: k for k, v in hayvan_label.items()}

def gorsellestirme(image_batch, label_batch):
    plt.figure(figsize=(10, 10))
    for n in range(min(10, len(image_batch))):
        plt.imshow(image_batch[n])
        class_index = label_batch[n]
        class_name = etiket_ters[class_index] 
        plt.title(class_name.title())
        plt.axis('off')
    plt.show()
    
gorsellestirme(x, y)


# VERİ ARTIRMA
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.15,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1,
    brightness_range=[0.9, 1.1]
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.15
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",  
    subset="training",
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",   
    subset="validation",
    shuffle=False
)
#sınif isimleri
class_names = list(train_generator.class_indices.keys())
num_classes = len(class_names)

#MODELLEME
base_model = EfficientNetB2(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(num_classes, activation="softmax")(x)
  
model = Model(inputs=base_model.input, outputs=output)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",  
    metrics=["accuracy"]
)
model.summary()

buffer = StringIO()
sys.stdout = buffer
model.summary()
sys.stdout = sys.__stdout__

summary_text = buffer.getvalue()
plt.figure(figsize=(14, 18))
plt.axis("off")
plt.text(
    0.01, 0.99,
    summary_text,
    fontsize=9,
    family="monospace",
    verticalalignment="top"
)
plt.show()

early_stop = EarlyStopping(
    patience=5,
    restore_best_weights=True)
lr_reduce = ReduceLROnPlateau(
    factor=0.3,
    patience=3, 
    verbose=1)

# Eğitim

history_head = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, lr_reduce]
)

for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=[early_stop, lr_reduce]
)

acc      = history_head.history["accuracy"] + history_finetune.history["accuracy"]
val_acc  = history_head.history["val_accuracy"] + history_finetune.history["val_accuracy"]
loss     = history_head.history["loss"] + history_finetune.history["loss"]
val_loss = history_head.history["val_loss"] + history_finetune.history["val_loss"]

with open(HISTORY_PATH, "w") as f:
    json.dump({
        "accuracy": acc,
        "val_accuracy": val_acc,
        "loss": loss,
        "val_loss": val_loss
    }, f)

print("✅ Eğitim geçmişi kaydedildi")


# =========================================================
# 💾 MODEL KAYDET
# =========================================================
model.save(MODEL_PATH)
print("✅ Model kaydedildi")
model = tf.keras.models.load_model(MODEL_PATH)



epochs_range = range(1, len(acc) + 1)
# DEĞERLENDİRME

plt.figure()
plt.plot(epochs_range, acc, label="Train")
plt.plot(epochs_range, val_acc, label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(epochs_range, loss, label="Train")
plt.plot(epochs_range, val_loss, label="Validation")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

val_generator.reset()
y_true = val_generator.classes
y_pred_probs = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)

print(f"\n🎯 Accuracy: %{accuracy_score(y_true, y_pred)*100:.2f}\n")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
rapor = classification_report(y_true, y_pred, target_names=class_names, digits=4)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Confusion Matrix")
plt.show()

y_true_bin = label_binarize(y_true, classes=range(num_classes))

plt.figure()
for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.2f})")

plt.plot([0, 1], [0, 1], "--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.show()



spec = (tf.TensorSpec(
    (None, *model.input_shape[1:]),
    tf.float32,
    name="input"
),)

tf2onnx.convert.from_keras(
    model,
    input_signature=spec,
    output_path=onnx_model_path,
    opset=13
)

print("✅ Model başarıyla ONNX formatına dönüştürüldü.")


