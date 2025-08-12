import pandas as pd
from sklearn.model_selection import train_test_split
import re
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from nltk.stem import WordNetLemmatizer
import numpy as np
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier



file=pd.read_csv('sentiment\\sentiment_analysis.csv')
file.drop("Unnamed: 0", axis=1, inplace=True)

X=file["text"]
y=file["sentiment"]
lemmatizer=WordNetLemmatizer()

def preprocess(text):
    text=text.lower()
    text=re.sub(r"[^a-zA-Z0-9]", " ", text)
    text=text.split()
    stop_words = set(stopwords.words('english'))
    words=[word for word in text if word not in stop_words]
    lemmas=[lemmatizer.lemmatize(word) for word in words]
    return lemmas



preprocessed_data=X.apply(preprocess)


w2v_model = Word2Vec(sentences=preprocessed_data, vector_size=100, window=5, min_count=1, workers=4)

def vectorize_text(text, model, vector_size):
    vec = np.zeros(vector_size)
    count = 0
    for word in text:
        if word in model.wv:
            vec += model.wv[word]
            count += 1
    return vec / count if count != 0 else vec

X_vectors = np.array([vectorize_text(text, w2v_model, 100) for text in preprocessed_data])

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X_vectors, y_encoded, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

xg=xgb.XGBClassifier(

)
model=LogisticRegression()
model2=RandomForestClassifier()
model2.fit(X_train, y_train)
y_pred = model2.predict(X_test)

print(classification_report(y_test, y_pred))







