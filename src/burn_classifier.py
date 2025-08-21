import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
import tensorflow as tf
from tensorflow.keras import layers, models
import os
import cv2
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from keras.layers import Activation, Dropout, Flatten, Dense
import matplotlib.image as mpimg
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
from collections import Counter
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


first_degree = 'data/burn_dataset/1st_degree_burn'
secound_degree = 'data/burn_dataset/2nd_degree_burn'
third_degree='data/burn_dataset/3rd_degree_burn'
img_size = 128
augment_count = 2

def load_images_with_augmentation(folder_path, label, augmentor,augment_count):
    images = []
    labels = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img / 255.0

            images.append(img)
            labels.append(label)

            # Data augmentation
            img = np.expand_dims(img, axis=0)
            aug_iter = augmentor.flow(img, batch_size=1)
            for _ in range(augment_count):
                aug_img = aug_iter.__next__()[0]
                images.append(aug_img)
                labels.append(label)

    return images, labels

augmentor = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

first_degree_imgs, first_degree_labels = load_images_with_augmentation(first_degree, label=0, augmentor=augmentor, augment_count=1)
secound_degree_imgs, secound_degree_labels = load_images_with_augmentation(secound_degree, label=1, augmentor=augmentor, augment_count=1)
third_degree_imgs, third_degree_labels = load_images_with_augmentation(third_degree, label=2, augmentor=augmentor, augment_count=3)

X = np.array(first_degree_imgs + secound_degree_imgs+third_degree_imgs)
y = np.array(first_degree_labels + secound_degree_labels+third_degree_labels)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, random_state = 0)

label_counts = Counter(y)
plt.bar(label_counts.keys(), label_counts.values(), color='skyblue')
plt.title("Class Distribution in data Set")
plt.xlabel("Class Label")
plt.ylabel("Number of Samples")
plt.xticks([0, 1,2])
plt.grid(axis='y')
plt.show()

from tensorflow.keras.applications import Xception

base_model = tf.keras.applications.Xception(
    include_top=False,
    weights="imagenet",
    input_shape=(128, 128, 3)
)

base_model.trainable = False
pre_traind = models.Sequential([
    layers.Resizing(128, 128),
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

early_stop = EarlyStopping(patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(patience=3, factor=0.5, verbose=1)

pre_traind.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

pre_traind.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    callbacks=[early_stop, reduce_lr],

)

import matplotlib.pyplot as plt
epochs = list(range(1, 14))
train_accuracy = [0.5347, 0.7051, 0.7681, 0.8133, 0.8642, 0.8884, 0.8822, 0.9164, 0.9153, 0.9255, 0.9300, 0.9448, 0.9595]
train_loss     = [2.1928, 0.6858, 0.5509, 0.4591, 0.3397, 0.2787, 0.3109, 0.2173, 0.2017, 0.1915, 0.1903, 0.1392, 0.1073]
val_accuracy = [0.6751, 0.7038, 0.7128, 0.7488, 0.7692, 0.7553, 0.7692, 0.7889, 0.8134, 0.8101, 0.8061, 0.8191, 0.8126]
val_loss     = [0.7079, 0.6966, 0.7017, 0.6272, 0.5993, 0.5906, 0.6068, 0.5862, 0.6103, 0.6473, 0.6528, 0.6469, 0.7504]
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_accuracy, label='Train Accuracy', marker='o')
plt.plot(epochs, val_accuracy, label='Validation Accuracy', marker='o')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label='Train Loss', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', marker='o')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


pre_traind.save('my_model.h5')


pre_traind.save('my_model.keras')


