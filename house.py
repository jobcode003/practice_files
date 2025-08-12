import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from keras import models,layers,Model

df=pd.read_csv('C:\\Users\\PC\\Desktop\\clean_lung_cancer.csv')

features=["Age","Smoking Status","Treatment Type","Hospital Visits"]
X=df[features]
y=df["Recovered"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

model=models.Sequential([
  
    layers.Dense(64,activation='relu',kernel_initializer="glorot_uniform",input_shape=(4,)),
    
    layers.Dense(128,activation='relu'),
    layers.Dense(512,activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1,activation='softmax')
    
])
model.compile(
    optimizer='adam',
    metrics=["accuracy"],
    loss="binary_crossentropy"
    
)
model.fit(X_train,y_train,epochs=10,validation_data=(X_test,y_test))
        
        
    