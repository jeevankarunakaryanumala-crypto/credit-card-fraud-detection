import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns # pyright: ignore[reportMissingModuleSource]

df = pd.read_csv("credit/transactions.csv")
print(df.head())

print(df.info())
print(df['isFraud'].value_counts())

from sklearn.model_selection import train_test_split

X = df.drop('isFraud', axis=1)
y = df['isFraud']

X = X.select_dtypes(include=[np.number])
X = X.fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier()
rf.fit(X_train, y_train)

sns.countplot(x='isFraud', data=df)
plt.show()