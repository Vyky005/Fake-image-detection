import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# =========================
# PATHS
# =========================
BASE_PATH = r"D:\Fake-Image-Detection-master\data\Dataset"

train_path = os.path.join(BASE_PATH, "Train")
val_path   = os.path.join(BASE_PATH, "Validation")

IMG_SIZE = 96
BATCH_SIZE = 16

# =========================
# DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(rescale=1./255, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    val_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# =========================
# MODEL
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

for layer in base_model.layers:
    layer.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# 🚀 ULTRA FAST TRAINING
# =========================
history = model.fit(
    train_gen,
    steps_per_epoch=1000,     # 🔥 ONLY 50 BATCHES
    validation_data=val_gen,
    validation_steps=20,
    epochs=3
)

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)

model.save(r"D:\Fake-Image-Detection-master\models\fake_image_detector.h5")

print("✅ FAST MODEL READY")