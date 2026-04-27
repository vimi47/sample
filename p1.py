import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

df = df.fillna(df.mean(numeric_only = True))

for col in df.select_dtypes(include = 'object'):
    df[col] = df[col].fillna(df[col].mode()[0])

df = df.dropna()

print("Visualization")

sns.heatmap(df.corr(numeric_only = True),annot = True)
plt.show()

sns.pairplot(df)
plt.show()

sns.histplot(df.iloc[:,0],kde = True)
plt.show()

sns.boxplot(x = df.iloc[:,0])
plt.show()

sns.scatterplot(x = df.iloc[:,0],y = df.iloc[:,1])
plt.show()


from sklearn.preprocessing import LabelEncoder

for col in df.select_dtypes(include = 'object'):
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

target = input("Enter target variable: ")

X = df.drop(target,axis = 1)
y = df[target]

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state = 42)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression 

model = LogisticRegression()

model.fit(X_train,y_train)

print("Accuracy: " ,model.score(X_test,y_test))

y_pred = model.predict(X_test)

from sklearn.metrics import *

print(confusion_matrix(y_test,y_pred))
print(accuracy_score(y_test,y_pred))
print(f1_score(y_test,y_pred))

prediction = model.predict([X_test[0]])

print("Actual: ",y_test.iloc[0])
print("Predicted: ",prediction[0])