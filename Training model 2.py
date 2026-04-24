import os
import zipfile
import subprocess
import random
import shutil

DATA_PATH = r"D:\Fake-Image-Detection-master\data"
MODEL_PATH = r"D:\Fake-Image-Detection-master\models"
ZIP_NAME = "deepfake-and-real-images.zip"

# =========================
# 🔥 AUTO DOWNLOAD DATASET
# =========================
def download_dataset():
    os.makedirs(DATA_PATH, exist_ok=True)
    zip_path = os.path.join(DATA_PATH, ZIP_NAME)

    if not os.path.exists(zip_path):
        print("Downloading dataset...")
        subprocess.call([
            "kaggle", "datasets", "download",
            "-d", "manjilkarki/deepfake-and-real-images",
            "-p", DATA_PATH
        ])
    else:
        print("Dataset zip already exists, skipping download...")

    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(DATA_PATH)

    print("Dataset ready!")

# =========================
# 🔥 FIND THE DATASET FOLDER
# =========================
def get_dataset_folder():
    for item in os.listdir(DATA_PATH):
        item_path = os.path.join(DATA_PATH, item)
        if os.path.isdir(item_path) and item.lower() != "models":  # skip models folder
            subfolders = os.listdir(item_path)
            if any("real" in f.lower() or "fake" in f.lower() or "deepfake" in f.lower() for f in subfolders):
                return item_path
    raise FileNotFoundError("Cannot find dataset folder in extracted files")
print("Folders in DATA_PATH:", os.listdir(DATA_PATH))
# =========================
# 🔥 PREPARE TRAIN/VALIDATION FOLDERS
# =========================
def prepare_data(max_images_per_class=50):
    src_folder = get_dataset_folder()
    target_folder = os.path.join(DATA_PATH, "real_and_fake_face")
    train_folder = os.path.join(target_folder, "training")
    val_folder = os.path.join(target_folder, "validation")

    # Detect class folders
    class_mapping = {}
    for f in os.listdir(src_folder):
        full_path = os.path.join(src_folder, f)
        if os.path.isdir(full_path):
            if "real" in f.lower():
                class_mapping["real"] = f
            elif "fake" in f.lower() or "deepfake" in f.lower():
                class_mapping["fake"] = f

    if "real" not in class_mapping or "fake" not in class_mapping:
        raise ValueError(f"Cannot find 'real' or 'fake' folders in {src_folder}")

    # Create train/validation folders
    for folder in [train_folder, val_folder]:
        for cls in ["real", "fake"]:
            os.makedirs(os.path.join(folder, cls), exist_ok=True)

    # Copy images safely
    for cls in ["real", "fake"]:
        src_cls = os.path.join(src_folder, class_mapping[cls])
        images = os.listdir(src_cls)
        random.shuffle(images)
        # Limit max images
        images = images[:max_images_per_class]

        split = max(1, int(len(images) * 0.8))  # Ensure at least 1 image in training
        for img in images[:split]:
            shutil.copy(os.path.join(src_cls, img), os.path.join(train_folder, cls))
        for img in images[split:]:
            shutil.copy(os.path.join(src_cls, img), os.path.join(val_folder, cls))

    print("Training and validation folders prepared!")

# =========================
# 🔥 TRAIN MODEL
# =========================
def train_model():
    import tensorflow as tf
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Flatten
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.optimizers import Adam

    IMG_SIZE = 96
    train_path = os.path.join(DATA_PATH, "real_and_fake_face", "training")
    val_path = os.path.join(DATA_PATH, "real_and_fake_face", "validation")

    train_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        train_path, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=16, class_mode='binary'
    )
    val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        val_path, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=16, class_mode='binary'
    )

    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base_model.layers[:-4]:
        layer.trainable = False

    model = Sequential([
        base_model,
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(train_gen, validation_data=val_gen, epochs=5)

    os.makedirs(MODEL_PATH, exist_ok=True)
    model.save(os.path.join(MODEL_PATH, "fake_image_detector_2.h5"))
    print("Model trained and saved!")

# =========================
# 🚀 RUN ALL
# =========================
download_dataset()
prepare_data(max_images_per_class=50)  # limit images to 50 per class for fast training
train_model()