
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Ubicacion principal del proyecto
BASE = Path(__file__).resolve().parent.parent

# Cargar los datos municipales
df = pd.read_csv(BASE / "datos" / "tramites_municipales.csv")

# Separar variables predictoras y resultado
X = df.drop(columns=["riesgo_retraso"])
y = df["riesgo_retraso"]

# Variables categoricas
categoricas = [
    "tipo_tramite",
    "area_responsable"
]

# Variables numericas
numericas = [
    "dias_transcurridos",
    "documentos_completos",
    "carga_area",
    "retrasos_historicos"
]

# Preparar los datos
preprocesamiento = ColumnTransformer([
    ("categoricas", OneHotEncoder(handle_unknown="ignore"), categoricas),
    ("numericas", "passthrough", numericas)
])

# Crear modelo Random Forest
modelo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("clasificador", RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42
    ))
])

# Dividir datos: 80% entrenamiento y 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Entrenar el modelo
modelo.fit(X_train, y_train)

# Realizar predicciones
predicciones = modelo.predict(X_test)

# Evaluar el modelo
exactitud = accuracy_score(y_test, predicciones)

print("\n===== EVALUACION DEL MODELO =====")
print(f"Registros para entrenamiento: {len(X_train)}")
print(f"Registros para prueba: {len(X_test)}")
print(f"Exactitud: {exactitud * 100:.2f}%")

print("\nREPORTE DE CLASIFICACION:")
print(classification_report(
    y_test,
    predicciones,
    target_names=["Riesgo bajo", "Riesgo alto"],
    zero_division=0
))

print("\nMATRIZ DE CONFUSION:")
print(confusion_matrix(y_test, predicciones))

# Guardar el modelo entrenado
ruta_modelo = BASE / "modelos" / "modelo_riesgo.pkl"
joblib.dump(modelo, ruta_modelo)

print("\nModelo entrenado y guardado correctamente.")
print("Ubicacion:", ruta_modelo)
