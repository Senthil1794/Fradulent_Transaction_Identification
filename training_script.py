# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 14:44:37 2025

@author: sea
"""

import pandas as pd
import warnings
import math
warnings.filterwarnings('ignore')
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
from xgboost import XGBClassifier
from collections import Counter
from sklearn.utils import class_weight
from sklearn.model_selection import GridSearchCV
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
from data_processing_and_features import (
    fetch_data_from_db,
    missing_value_imputation,
    chi2_test,
    t_test,
    remove_multicollinearity_categorical,
    outlier_removal,
    train_test_split_features,
    fit_and_evaluate_model
    )
numerical_columns = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
categorical_columns = ["type", "nameOrig", "nameDest"]
data = fetch_data_from_db("Classification.db", "fraud_detection")
print(data.describe())

data = missing_value_imputation(data, numerical_columns, categorical_columns)
data = outlier_removal(data, numerical_columns)


print(len(data)) 

print(data.info())
print(data.isnull().sum())

drop_feature_list1 = chi2_test(data, categorical_columns, "isFraud")
print(drop_feature_list1)

print("T-TEST--------------!!!!")
numerical_columns1 = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"]
data_fraud = data[data["isFraud"] == 1]
data_not_fraud = data[data["isFraud"] == 0]
drop_feature_list2 = t_test(data_fraud, data_not_fraud, numerical_columns1)
print(drop_feature_list2)

data.drop(["step"],axis=1,inplace=True)
data.drop(drop_feature_list1,axis=1,inplace=True)
data.drop(drop_feature_list2,axis=1,inplace=True)

print(data.info())

dataplot = sns.heatmap(data[["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "isFlaggedFraud"]].corr(),annot=True)
plt.show()

data.drop(["oldbalanceOrg"],axis=1,inplace=True)
print(data.info())
categorical_list = ["type"]
data = remove_multicollinearity_categorical(data, categorical_list)
print(data.info())

y = data["isFraud"]
x = data.drop("isFraud",axis=1)


x_train, x_test, y_train, y_test, feature = train_test_split_features(data, "isFraud")

print(Counter(y_train))
print(Counter(y_test))
#class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
#scale_pos_weight_value = math.sqrt(class_weights[0] / class_weights[1]) 

xgb =  XGBClassifier()
model = fit_and_evaluate_model(x_train, x_test, y_train, y_test,xgb)

print("Before OverSampling, counts of label '1': {}".format(sum(y_train == 1)))
print("Before OverSampling, counts of label '0': {} \n".format(sum(y_train == 0)))

sm = SMOTE(random_state = 2)
x_train_res, y_train_res = sm.fit_resample(x_train, y_train.ravel())

print('After OverSampling, the shape of train_X: {}'.format(x_train_res.shape))
print('After OverSampling, the shape of train_y: {} \n'.format(y_train_res.shape))

print("After OverSampling, counts of label '1': {}".format(sum(y_train_res == 1)))
print("After OverSampling, counts of label '0': {}".format(sum(y_train_res == 0)))


xgb =  XGBClassifier()
model = fit_and_evaluate_model(x_train_res, x_test, y_train_res, y_test,xgb)

importances = pd.DataFrame(model.feature_importances_) # calculated gain
importances['feature'] = feature
importances.columns = ['importance','feature']
importances.sort_values(by = 'importance', ascending= True,inplace=True)
plt.figure(figsize=(14, 8))
plt.barh(importances.feature, importances.importance)
plt.show()


'''
param_grid = [{'learning_rate': [0.1, 0.3, 0.5, 0.7],
               'max_depth': [3,6,10],
               'subsample': [0.8, 1],
               'colsample_bytree': [0.8, 1],
               'n_estimators' : [50, 100, 150]}
             ]

model1 = XGBClassifier(random_state=0,scale_pos_weight=scale_pos_weight_value)
search = GridSearchCV(estimator = model1, param_grid = param_grid, cv=5, refit=True, verbose=5)
search.fit(x_train, y_train)
print(search.best_params_)

xgb_final = XGBClassifier(scale_pos_weight=scale_pos_weight_value, learning_rate=search.best_params_["learning_rate"],
                          max_depth=search.best_params_["max_depth"], subsample=search.best_params_["subsample"],
                          colsample_bytree=search.best_params_["colsample_bytree"], n_estimators=search.best_params_["n_estimators"])
model = fit_and_evaluate_model(x_train, x_test, y_train, y_test,xgb_final)
'''