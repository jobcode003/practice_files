#loading a dataset in tensorflow
import tensorflow as tf
from keras import models,layers
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler





path="C:\\Users\\PC\\cleanedfile.csv"
df=pd.read_csv(path)

scaler=StandardScaler()
X=df[["Glucose","BloodPressure","Insulin","Age"]]
y=df["Outcome"]
x_scaled=scaler.fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)

#train_dataset=tf.data.Dataset.from_tensor_slices(X_train,y_train)
##test_dataset=tf.data.Dataset.from_tensor_slices(X_test,y_test)

#BATCH_SIZE = 32
#train_datasets = train_dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
#test_datasets = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model = models.Sequential([
    layers.Dense(256,input_shape=(5,)),
    layers.Dense(168, activation='relu'),
    layers.Dense(1, activation='sigmoid'),

])
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 5. Train

model.fit(X_train,y_train,epochs=3)