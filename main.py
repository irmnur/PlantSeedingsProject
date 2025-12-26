import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Flatten, Dropout, Input
from tensorflow.keras.applications import VGG16
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


data_dir = r"D:\Desktop\PlantSeedingsProject\dataset\train"
IMG_SIZE = 128

"""
    Toprağı silip sadece yeşil bitkiyi bırakan fonksiyon.
"""

def create_mask_for_plant(image):

    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(image_hsv, lower_green, upper_green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    boolean_mask = mask > 0
    new = np.zeros_like(image, np.uint8)
    new[boolean_mask] = image[boolean_mask]
    return new


def load_data():
    images = []
    labels = []
    classes = os.listdir(data_dir)
    print("VGG16 için veriler yükleniyor ve temizleniyor...")

    for category in classes:
        path = os.path.join(data_dir, category)
        if not os.path.isdir(path): continue

        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img_array = cv2.imread(img_path)

                # Boyutlandır ve Temizle
                img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                img_cleaned = create_mask_for_plant(img_resized)

                images.append(img_cleaned)
                labels.append(category)
            except Exception as e:
                pass

    print(f"Toplam {len(images)} resim işlendi.")
    return np.array(images), np.array(labels)


# 1. Veri Yükleme
X, y = load_data()

# 2. Veriyi Hazırlama 0-255 arasından veriyi 0-1 arasına çektiim
X = X.astype('float32') / 255.0
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_final = to_categorical(y_encoded)

# Eğitim ve Test Ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y_final, test_size=0.2, random_state=42)

#veriyi döndürerk yakınlaştırarark ve ters çevirirerek veri ürettim overfittingi engellemek için.
datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True
)
datagen.fit(X_train)

#TRANSFER LEARNING: VGG16 Modelini Yükledim
#"VGG16 Modeli internetten indiriliyor"
# include_top=False: Son katmanı (1000 sınıfı) almayacağız, kendi 12 sınıfımızı ekleyeceğiz.
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))


for layer in base_model.layers:
    layer.trainable = False

# Kendi Modelim
x = base_model.output
x = Flatten()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)  # Ezberlemeyi önle
predictions = Dense(len(np.unique(y_encoded)), activation='softmax')(x)

# Modeli birleştirdim
model = Model(inputs=base_model.input, outputs=predictions)

# Derleme
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks (Akıllı Durdurma ve Kaydetme)
# EarlyStopping: Eğer 5 tur boyunca gelişme olmazsa eğitimi durdur dedik takılma olmasın diye.

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# ModelCheckpoint: Sadece en iyi sonucu kaydet diye yaptım
checkpoint = ModelCheckpoint('plant_model_vgg16.keras', monitor='val_accuracy', save_best_only=True, verbose=1)

#EĞİTİM (VGG16) BAŞLIYOR
history = model.fit(datagen.flow(X_train, y_train, batch_size=32),
                    epochs=25,  # Gerekirse erken duracak
                    validation_data=(X_test, y_test),
                    callbacks=[early_stop, checkpoint])

# Sınıf isimlerini kaydettim
np.save('classes.npy', le.classes_)
#Eğitim Tamamlandı! En iyi model 'plant_model_vgg16.keras' olarak kaydedildi.

# Grafik

plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Eğitim Başarısı')
plt.plot(history.history['val_accuracy'], label='Test Başarısı')
plt.title('VGG16 Transfer Learning Başarısı')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()