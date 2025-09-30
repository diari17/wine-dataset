import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.metrics import r2_score
from xgboost import XGBClassifier

wine = pd.read_csv('WineQT.csv')