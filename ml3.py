import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

df = pd.read_csv("M:\\الترم التانى\\tasks\\ML\\task3\\tips.csv")
total_missing = df.isnull().sum().sum()
total_values = df.size
total_percentage = (total_missing / total_values) * 100
print(total_percentage)
missing_column = df.isnull().sum()
missing_percentage_column = (missing_column / len(df)) * 100
print(missing_percentage_column)
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
df[['total_bill','tip','size']] = imputer.fit_transform(df[['total_bill','tip','size']])

imputer_knn = KNNImputer(n_neighbors=2, weights="uniform")
df[['total_bill','tip','size']] = imputer_knn.fit_transform(df[['total_bill','tip','size']])

imputer_iter = IterativeImputer()
df[['total_bill','tip','size']] = imputer_iter.fit_transform(df[['total_bill','tip','size']])

print(df.head())