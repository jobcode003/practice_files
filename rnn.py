import tensorflow as tf
import numpy as np
from keras import layers,models
from  sklearn.preprocessing import MinMaxScaler

temp=np.array([23,34,56,23,56,45,34,49,46,38],dtype=float)#10
scaler=MinMaxScaler()
temp=scaler.fit_transform(temp.reshape(-1, 1)).flatten()
seq_len=7
X=[]
y=[]

for i in range(len(temp)-seq_len):
    seq=temp[i:i+seq_len]
    label=temp[i+seq_len]
    X.append(seq)
    y.append(label)
X=np.array(X)
y=np.array(y)

X=X.reshape(X.shape[0],X.shape[1],1)
model=models.Sequential()
model.add(layers.GRU(100,activation='relu',input_shape=(seq_len,1)))
model.add(layers.Dense(640,activation='relu'))
model.add(layers.Dense(1))
model.compile(
    loss='mse',
    optimizer='adam',
    metrics=['mae']
)
model.fit(X,y,epochs=10,validation_split=0.2)
model.evaluate(X,y)