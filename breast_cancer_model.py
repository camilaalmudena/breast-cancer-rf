# Manipulación de datos
import pandas as pd
import numpy as np

# Dataset y preprocesamiento
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Modelos
from sklearn.ensemble import RandomForestClassifier

# Métricas
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = load_breast_cancer()
X = data.data      # Características
y = data.target    # 0 = maligno, 1 = benigno

# Convertir a DataFrame para explorar
df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y

print(df.head())

# Infogeneral
print("\nDataset info:")
print(df.info())
print("\nClass distribution (0=malignant, 1=benign):")
print(df['target'].value_counts())


# 1. Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify para mantener proporción de clases
)

# 2. Escalar características 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Crear y entrenar el modelo
model = RandomForestClassifier(
    n_estimators=100,     # Número de árboles
    random_state=42,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1
)

# Entrenar el modelo
model.fit(X_train_scaled, y_train)


# 4. Hacer predicciones
y_pred = model.predict(X_test_scaled)


# 5. Evaluar el modelo
print("\n" + "="*50)
print("Model results: ")
print("="*50)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Matriz de confusión
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("   [TN, FP]")
print("   [FN, TP]")

# Reporte detallado: precisión, recall, F1-score
print("\nClassification report: ")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))


# 6. Importancia de características
importances = model.feature_importances_
feature_importance = pd.Series(importances, index=data.feature_names).sort_values(ascending=False)
print("\nTop 10 most important characteristics:")
print(feature_importance.head(10))