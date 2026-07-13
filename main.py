import pandas as pd

train = pd.read_csv("train.csv")

print(train.head())

print("\n資料筆數：")
print(train.shape)

print("\n資料資訊：")
print(train.info())

print("\n基本統計：")
print(train.describe())

print("\n生還人數統計：")
print(train["Survived"].value_counts())

print("\n性別統計：")
print(train["Sex"].value_counts())

print("\n生還率：")
print(train["Survived"].mean())

print("\n依性別統計生還率：")
print(train.groupby("Sex")["Survived"].mean())

print(train.groupby("Pclass")["Survived"].mean())


import matplotlib.pyplot as plt

train.groupby("Sex")["Survived"].mean().plot(kind="bar")

plt.title("Survival Rate by Sex")
plt.xlabel("Sex")
plt.ylabel("Survival Rate")

plt.show()