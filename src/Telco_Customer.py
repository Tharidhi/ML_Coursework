from cProfile import label
from http.cookiejar import split_header_words

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL.ImageOps import scale
from fontTools.diff import color
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics


data = pd.read_csv("Telco-Customer-Churn.csv")
data.head()
print(data.shape)
print(data.dtypes)

data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
print(data.isna().sum(), "missing values")
data["TotalCharges"] = data["TotalCharges"].fillna(0)
data = data.drop(columns=["customerID"])

print(data["Churn"].value_counts())
data["Churn"].value_counts().plot(kind = "bar", color=["blue","red"])
plt.title("Churn count")
plt.show()

data.describe()

