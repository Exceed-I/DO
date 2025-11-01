import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,Normalizer
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

j = "XXX"

root_file_path = f'XXX'
npy_challenge_file_path = f'XXX'
npy_response_file_path = f'XXX'

CH = np.load(npy_challenge_file_path)
RSP = np.load(npy_response_file_path)
RSP = RSP.reshape(199999,)

pl_svm = Pipeline([('Normal',Normalizer()),
                   ('PCA',PCA()),
                   ('SVC',SVC())])

CH_train,CH_test,RSP_train,RSP_test = train_test_split(CH,RSP,train_size=180000,test_size=19999,random_state=2,stratify=RSP)
clf = pl_svm.fit(CH_train,RSP_train)
RSP_pred = clf.predict(CH_test)
acc=accuracy_score(RSP_test,RSP_pred)
print(acc)