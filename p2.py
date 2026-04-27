import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("test.csv")
target = input()

from sklearn.model_selection import train_test_split

text_data = df.drop(target,axis = 1).astype(str).agg(' '.join,axis = 1)

vectorizer = TfidfVectorizer(stop_words = 'english')
X = vectorizer.fit_transform(text_data)
y = df[target]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state = 42)

model = MultinomialNB()
model.fit(X_train,y_train)

print("Accuracy Score: ",model.score(X_test,y_test))

sample = input()
sample_vec = vectorizer.transform([sample])

print(model.predict(sample_vec))