import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model


TEST_DIR = r"D:\Desktop\PlantSeedingsProject\dataset\test"


MODEL_PATH = 'plant_model_vgg16.keras' # Yeni modelin ismini yazdım
CLASSES_PATH = 'classes.npy'
IMG_SIZE = 128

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

def generate_submission():
    print(f"Model yükleniyor: {MODEL_PATH} ...")
    try:
        model = load_model(MODEL_PATH)
        class_names = np.load(CLASSES_PATH)
        print("Model başarıyla yüklendi! ")
    except Exception as e:
        print(f"HATA: Model yüklenemedi. {e}")
        return

    filenames = []
    predictions = []

    test_images = os.listdir(TEST_DIR)
    total_images = len(test_images)
    print(f"Toplam {total_images} adet test resmi işlenecek...")

    count = 0
    for img_name in test_images:
        if not img_name.endswith(('.png', '.jpg', '.jpeg')):
            continue

        file_path = os.path.join(TEST_DIR, img_name)
        img = cv2.imread(file_path)
        if img is None: continue

        # İşle
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = create_mask_for_plant(img) # Temizle
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)

        # Tahmin
        pred = model.predict(img, verbose=0)
        pred_index = np.argmax(pred)
        pred_label = class_names[pred_index]

        filenames.append(img_name)
        predictions.append(pred_label)

        count += 1
        if count % 100 == 0:
            print(f"%{(count/total_images)*100:.1f} tamamlandı...")

    # Kaydet
    submission_df = pd.DataFrame({'file': filenames, 'species': predictions})
    submission_df.to_csv('submission_vgg16.csv', index=False)
    print("\n'submission_vgg16.csv' dosyası oluşturuldu.")

if __name__ == "__main__":
    generate_submission()