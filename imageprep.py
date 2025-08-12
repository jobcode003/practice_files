import tensorflow as tf
from keras import models, layers
from keras.callbacks import EarlyStopping
from keras.preprocessing import image
import numpy as np

train_ds=tf.keras.preprocessing.image_dataset_from_directory(
    'images\\train',
    image_size=(128, 128),
    batch_size=32,
    label_mode='int'
)
val_ds=tf.keras.preprocessing.image_dataset_from_directory(
    "images\\test",
    image_size=(128, 128),
    batch_size=32,
    label_mode='int'
)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze base

model = tf.keras.Sequential([
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=2,               # Stop if no improvement after 2 epochs
    restore_best_weights=True,  # Restore best weights before overfitting
    verbose=1
)

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy']
)

model.fit(train_ds, validation_data=val_ds,epochs=10, callbacks=[early_stop])
model.evaluate(val_ds)

def make_predictions(img,class_name):
    image_n = image.load_img(img, target_size=(128, 128))
    image_arr = image.img_to_array(image_n)

    image_arr = np.expand_dims(image_arr, axis=0)
    image_arr = image_arr / 255
    predictions = model.predict(image_arr)
    class_index = np.argmax(predictions, axis=1)[0]
    print("Prediction:", class_name[class_index])
    return class_names[class_index]

image_path="C:\\Users\\PC\\Desktop\\pyproject1\\imagedata\\test\\test\\11.jpg"
class_names = ['cat', 'dog']
make_predictions(image_path,class_names)
