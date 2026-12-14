from cProfile import label
from http.cookiejar import split_header_words
from sys import audit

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

for col in ["Contract","InternetService","PaymentMethod"]:
    rate = data.groupby(col)["Churn"].apply(lambda s:(s == "Yes").mean()*100)
    rate.plot(kind = "bar")
    plt.title("Churn % by " + col)
    plt.ylabel("churn %")
    plt.show()

for col in ["tenure","MonthlyCharges"]:
    data.boxplot(column=col, by="Churn")
    plt.show()
    print(data.groupby("Churn")[["tenure","MonthlyCharges"]].mean().round(2))

bands = pd.cut(data["tenure"], bins=[-1,6,12,24,48,72],labels=["0-6","7-12","13-24","25-48","49-72"])
print((data["Churn"] == "Yes").groupby(bands, observed=False).mean().mul(100).round(1))

for col in ["TechSupport", "SeniorCitizen", "gender"]:
    print((data["Churn"]== "Yes").groupby(data[col]).mean().mul(100).round(1))


Y = (data["Churn"] == "Yes").astype(int)
X = data.drop(columns= ["Churn"])
X = pd.get_dummies(X, drop_first= True)
print(X.shape)
print(X.corrwith(Y).sort_values().round(2))

#Task2

X_train , X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
print(X_train.shape, X_test.shape)

scaler_model = MinMaxScaler()
X_train_s = scaler_model.fit_transform(X_train)
X_test_s = scaler_model.transform(X_test)


def show_results(name, model, Xte):
    prob = model.predict_proba(Xte)[:,1]
    print("ROC-AUC: ", round(metrics.roc_auc_score(Y_test,prob),3))
    pred = model.predict(Xte)
    print(name)
    print("Accuracy :", round(metrics.accuracy_score(Y_test,pred), 3))
    print("Precision :", round(metrics.precision_score(Y_test,pred), 3))
    print("Recall :", round(metrics.recall_score(Y_test,pred), 3))
    print("F1 :", round(metrics.f1_score(Y_test,pred), 3))
    print(metrics.confusion_matrix(Y_test, pred))
    return metrics.f1_score(Y_test, pred)


knn = KNeighborsClassifier()
knn.fit(X_train_s, Y_train)
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_s, Y_train)
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_s, Y_train)

f1_default = {}
f1_default["KNN"] = show_results("KNN (default)", knn, X_test_s)
f1_default["LR"] = show_results("Logistic Regresso+ion (default)", lr,X_test_s)
f1_default["RF"] = show_results("Random Forest (default)", rf,X_test)

knn_grid = {"n_neighbors": [3,5,11,21,31], "weights": ["uniform", "distance"]}
lr_grid = {"C": [0.01, 0.1, 1, 10], "class_weight": [None,"balanced"]}
rf_grid = {"n_estimators": [100,200], "max_depth": [6,10,None], "min_samples_leaf": [1,5,10], "class_weight": [None, "balanced"]}

knn_cv = GridSearchCV(KNeighborsClassifier(), knn_grid, cv = 5, scoring="f1")
knn_cv.fit(X_train_s, Y_train)
lr_cv = GridSearchCV(LogisticRegression(max_iter=1000),lr_grid, cv = 5, scoring="f1")
lr_cv.fit(X_train_s, Y_train)
rf_cv = GridSearchCV(RandomForestClassifier(random_state=42), rf_grid, cv = 5, scoring="f1")
rf_cv.fit(X_train_s, Y_train)

print("KNN best: ", knn_cv.best_params_)
print("LR best: ", lr_cv.best_params_)
print("RF best: ", rf_cv.best_params_)


#results of the tuned models

f1_tuned = {}
f1_tuned["KNN"] = show_results("KNN (tuned)", knn_cv.best_estimator_, X_test_s)
f1_tuned["LR"] = show_results("Logistic Regression (tuned)", lr_cv.best_estimator_, X_test_s)
f1_tuned["RF"] = show_results("Random Forest (tuned)", rf_cv.best_estimator_, X_test)

audit = pd.DataFrame({"senior": X_test["SeniorCitizen"],
                      "male": X_test["gender_Male"].astype(int),
                      "actual": Y_test,
                      "flagged": rf_cv.best_estimator_.predict(X_test)})
for col in ["male", "senior"]:
    for value, g in audit.groupby(col):
        print(col,value, "n= ", len(g),
              "flagged %:", round(g["flagged"].mean()*100,1),
              "churn %:", round(g["actual"].mean()* 100, 1),
              "false alarm %:", round(g.loc[g["actual"] == 0, "flagged"].mean()* 100,1))


#comparing default and tuned F1 scores

names = ["KNN", "LR", "RF"]
x = np.arange(3)
plt.bar(x - 0.2, [f1_default[n] for n in names], width=0.4, label = "Default")
plt.bar(x + 0.2, [f1_tuned[n] for n in names], width=0.4, label = "Tuned")
plt.xticks(x, names)
plt.ylabel("F1 score (Churn class)")
plt.title("Default vs Tuned Models")
plt.legend()
plt.show()

importance = pd.Series(rf_cv.best_estimator_.feature_importances_, index=X.columns)
importance.sort_values().tail(10).plot(kind = "barh")
plt.title("Top 10 important features")
plt.show()