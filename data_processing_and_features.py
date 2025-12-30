# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 14:42:43 2025

@author: sea
"""

import sqlite3
import pandas as pd
import numpy as np
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,accuracy_score,roc_curve,classification_report
from sklearn.metrics import mean_squared_error
from scipy import stats


# fetch data from data base
def fetch_data_from_db(database, table):
    conn = sqlite3.connect(database)
    cursor = conn.cursor()
    '''
    cursor.execute("Select name from sqlite_master where type='table';")
    tables = cursor.fetchall()
    print(tables)
    '''
    query = "select * from " + table
    data = pd.read_sql_query(query, conn)
    return data

# Find missing value in dataset and fill those value   
def missing_value_imputation(data, numerical_columns, categorical_columns):
    for column in numerical_columns :
        data[column].fillna(data[column].median(),inplace=True)
    for column in categorical_columns :
        data[column].fillna(data[column].mode()[0],inplace=True)
    return data

# Performs outlier treatment
def outlier_removal(data,numerical_columns):
    for column in numerical_columns:
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        print(Q1,Q3)
        data = data[(data[column] >= Q1 - 1.5*IQR)&(data[column] <= Q3+1.5*IQR)]
        print(IQR)
        return data

def chi2_test(data, categorical_columns, label_column):
    drop_feature_list1 = []
    for column in categorical_columns:
        table = pd.crosstab(data[column], data[label_column])
        print(table)
        stat, p, dof, expected = chi2_contingency(table)
        print("Chi-square test for feature: ", column)
        print("p-value : ", p)
        print("DOF: ", dof)
        print("")
        if p > 0.05:
            drop_feature_list1.append(column)
        else:
            pass
    return drop_feature_list1

def t_test(data_list1, data_list2, numerical_columns):
    drop_feature_list2 = []
    for column in numerical_columns:
        samples_set1 = data_list1[column]
        samples_set2 = data_list2[column]
        stat, p = stats.ttest_ind(samples_set1, samples_set2)
        print("ttest for feature: ", column)
        print("p-value : ", p)
        print("")
        print("")
        print(type(p))
        if p > 0.05:
            drop_feature_list2.append(column)
        else:
            pass
    return drop_feature_list2

def remove_multicollinearity_categorical(data, categorical_list):
    for i in categorical_list:
        data_categorical = pd.get_dummies(data[i], dtype=int)
        data = pd.concat([data,data_categorical],axis=1)
        data.drop([i],axis=1,inplace=True)
    return data

def train_test_split_features(data,label) :
    y = data[label]
    x = data.drop(label,axis=1)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, shuffle = False, random_state = 0)
    features = list(x.columns)
    return x_train, x_test, y_train, y_test, features

def fit_and_evaluate_model(x_train, x_test, y_train, y_test,model):
    model.fit(x_train,y_train)
    y_predict = model.predict(x_test)
    xgb_conf_matrix = confusion_matrix(y_test, y_predict)
    xgb_acc_score = accuracy_score(y_test, y_predict)
    print("confussion matrix")
    print(xgb_conf_matrix)
    print("\n")
    print("Accuracy of XGBoost:",xgb_acc_score*100,'\n')
    print(classification_report(y_test,y_predict))
    return model