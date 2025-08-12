import tensorflow as tf
from keras import models, layers
#loading data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

#preproces data
X_train,X_test=X_train/255.0,X_test/255.0

#building the model
model=models.Sequential([
    layers.Conv2D(input_shape=(28,28,1),filters=32,kernel_size=(3,3),activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    layers.Conv2D(filters=64,kernel_size=(3,3),activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    layers.Flatten(),
    layers.Dense(units=784,activation='relu'),
    layers.Dense(units=10,activation='softmax')
])

#compillig the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#training the model
model.fit(X_train,y_train,epochs=5)
model.evaluate(X_test,y_test)