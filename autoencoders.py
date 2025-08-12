import tensorflow as tf
from keras import models,layers
from keras import Model

(X_train,_),(X_test,_)=tf.keras.datasets.mnist.load_data()
X_train,X_test=X_train/255,X_test/255

class AutoEncoder(Model):
    def __init__(self,latent_dimension):
        super(AutoEncoder,self).__init__()
        self.encoder=models.Sequential([
            layers.Input(shape=(28,28,1)),
            layers.Flatten(),
            layers.Dense(latent_dimension,activation='relu'),
        ])
        self.decoder=models.Sequential([
            layers.Dense(28*28,activation='relu'),
            layers.Reshape((28,28,1))

        ])
    def call(self,x):
        encoded=self.encoder(x)
        decoded=self.decoder(encoded)
        return decoded

latent_dim=64
model=AutoEncoder(latent_dim)
model.compile(optimizer='adam',loss='mse')

model.fit(
    X_train,X_train,
    epochs=10,
    validation_data=(X_test,X_test),
    batch_size=128
)

import matplotlib.pyplot as plt

# Pick 10 test images
test_images = X_test[:10]
reconstructed = model.predict(test_images)

# Plot originals and reconstructions
plt.figure(figsize=(20, 4))
for i in range(10):
    # Original
    plt.subplot(2, 10, i + 1)
    plt.imshow(test_images[i].reshape(28, 28), cmap='gray')
    plt.axis('off')

    # Reconstructed
    plt.subplot(2, 10, i + 11)
    plt.imshow(reconstructed[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
plt.show()



