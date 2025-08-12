import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras import models,layers
from keras.callbacks import EarlyStopping
import pandas as pd




file_path="C:\\Users\\PC\\Desktop\\projectdatasets\\diabetes.csv"

data=pd.read_csv(file_path)
features=["Glucose","Insulin","Age", "BMI","DiabetesPedigreeFunction"]
X=data[features]
y=data["Outcome"]
scaler = StandardScaler()

X_scaled=scaler.fit_transform(X)

X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.2)




model = models.Sequential([
    layers.Input(shape=(X.shape[1],)),  # Dynamic input shape
    layers.Dense(256, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Binary classification
])
early_stop=EarlyStopping(monitor='val_loss', patience=5,restore_best_weights=True)
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.fit(X_train, y_train,
          epochs=5,
          validation_data=(X_test,y_test),
          callbacks=[early_stop],

          )
model.evaluate(X_test, y_test)


