import tensorflow as tf
from keras import models,layers,callbacks
import numpy as np

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()
x_train,x_test=x_train/255.0,x_test/255.0


#model building
model=models.Sequential([
    layers.Conv2D(input_shape=(28,28,1),filters=32,kernel_size=(3,3),activation='relu'),
    layers.MaxPool2D(pool_size=(2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3),activation='relu'),
    layers.MaxPool2D(pool_size=(2,2)),

    layers.Conv2D(filters=128,kernel_size=(3,3),activation='relu'),\
    layers.MaxPool2D(pool_size=(2,2)),

    layers.Flatten(),
    layers.Dense(units=128,activation='relu'),
    layers.Dense(units=64,activation='relu'),
    layers.Dense(units=10,activation='softmax')
])

model.compile(
    optimizer='adam',
    metrics=['accuracy'],
    loss='binary_crossentropy'
)
model.fit(x_train,y_train,validation_data=(x_test,y_test),epochs=5)
print("model evailation on test data",model.evaluate(x_test,y_test))





X=X.str.lower()
X=X.apply(lambda x: re.sub('[^a-zA-Z]', ' ', x))
stopwords=set(stopwords.words('english'))
X=X.apply(lambda x:''.join([word for word in x.split() if word not  in stopwords]))
X=X.apply(lambda x:''.join([lemmatizer.lemmatize(word) for word in x.split()]))
tokens=X.apply(word_tokenize)


print(tokens)