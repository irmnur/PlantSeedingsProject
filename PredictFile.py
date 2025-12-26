import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os

MODEL_PATH = 'plant_model_vgg16.keras'
CLASSES_PATH = 'classes.npy'
IMG_SIZE = 128

# TEST ETMEK İSTEDİĞİM RESMİN YOLUNU AŞAĞIYA YAPIŞTIRDIM !!!
TEST_IMAGE_PATH = r"D:\Desktop\PlantSeedingsProject\dataset\test\00c47e980.png"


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


def predict_image():
    # 1. Dosya Kontrolü yaptım
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"HATA: Belirtilen yolda resim bulunamadı!")
        print(f"Kontrol edilen yol: {TEST_IMAGE_PATH}")
        return

    # 2. Modeli Yükleme kısmı
    print(f"Model yükleniyor: {MODEL_PATH} ...")
    try:
        model = load_model(MODEL_PATH)
        class_names = np.load(CLASSES_PATH)
        print("Model ve sınıf isimleri başarıyla yüklendi!")
    except Exception as e:
        print(f"Model yüklenirken hata oluştu: {e}")
        return

    # 3. Resmi Okuyorum
    img_array = cv2.imread(TEST_IMAGE_PATH)
    if img_array is None:
        print("Resim dosyası okunamadı (Bozuk veya format hatası).")
        return

    # Ekranda göstermek için orijinal resmi
    original_img = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

    # Resmi İşliyorum yeniden boyutlandırıyorum, maskeliyorum ve normalize ediyorum.
    img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    img_cleaned = create_mask_for_plant(img_resized)  # Temizle

    # Modele sokmadan önce 0-1 arasına çektim ve boyut ekledim
    img_final = img_cleaned.astype('float32') / 255.0
    img_final = np.expand_dims(img_final, axis=0)

    # Tahmin Yapma kısmı
    prediction = model.predict(img_final)
    predicted_class_index = np.argmax(prediction)
    predicted_class_name = class_names[predicted_class_index]
    confidence = np.max(prediction)  # Güven oranı

    # Sonuçları Yazdırıyorum
    print(f"\n--- SONUÇ (VGG16) ---")
    print(f"Dosya: {os.path.basename(TEST_IMAGE_PATH)}")
    print(f"TAHMİN: {predicted_class_name}")
    print(f"GÜVEN ORANI: %{confidence * 100:.2f}")

    # Görselleri veren kısım
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Orijinal Resim")
    plt.imshow(original_img)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f"Modelin Kararı: {predicted_class_name}\n(Güven: %{confidence * 100:.1f})")
    plt.imshow(cv2.cvtColor(img_cleaned, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.show()


if __name__ == "__main__":
    predict_image()