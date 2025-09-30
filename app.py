import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Chargement des données
wine = pd.read_csv('WineQT.csv')
wine = wine.drop(columns='Id')

print(f"Dataset shape: {wine.shape}")
print(f"Qualités uniques: {sorted(wine['quality'].unique())}")

# Préparation des features et target
X = wine.drop(columns='quality')
Y = wine['quality']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encodage des labels UNE SEULE FOIS
le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

print(f"Labels après encodage: {np.unique(Y_encoded)}")

# Split des données
X_Train, X_Test, Y_Train, Y_Test = train_test_split(
    X_scaled, Y_encoded, random_state=2, test_size=0.2, stratify=Y_encoded
)

# Entraînement du modèle
classifier = XGBClassifier(
    use_label_encoder=False, 
    eval_metric='logloss', 
    random_state=123
)

classifier.fit(X_Train, Y_Train)

# Évaluations
X_Train_prediction = classifier.predict(X_Train)
X_Train_Accuracy = accuracy_score(X_Train_prediction, Y_Train)

X_Test_prediction = classifier.predict(X_Test)
X_Test_Accuracy = accuracy_score(X_Test_prediction, Y_Test)

print(f"\n📊 RÉSULTATS :")
print(f"Accuracy sur l'entraînement : {X_Train_Accuracy:.4f}")
print(f"Accuracy sur le test : {X_Test_Accuracy:.4f}")

# Rapport détaillé
print(f"\n📈 RAPPORT DE CLASSIFICATION :")
print(classification_report(Y_Test, X_Test_prediction))

# Features importance
print(f"\n🎯 IMPORTANCE DES VARIABLES :")
feature_importance = pd.DataFrame({
    'feature': wine.drop(columns='quality').columns,
    'importance': classifier.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance)