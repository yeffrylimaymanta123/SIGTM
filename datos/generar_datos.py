
import pandas as pd
import random
from pathlib import Path

random.seed(42)

# Tramites municipales y sus areas responsables
tramites = {
    "Licencia de funcionamiento": "Desarrollo economico",
    "Inspeccion tecnica de seguridad (ITSE)": "Gestion de riesgos",
    "Licencia de edificacion": "Desarrollo urbano",
    "Licencia de habilitacion urbana": "Desarrollo urbano",
    "Certificado de parametros urbanisticos": "Desarrollo urbano",
    "Certificado de numeracion municipal": "Catastro",
    "Certificado catastral": "Catastro",
    "Certificado de posesion": "Desarrollo urbano",
    "Certificado de compatibilidad de uso": "Desarrollo urbano",
    "Autorizacion de anuncios publicitarios": "Desarrollo economico",
    "Autorizacion de comercio ambulatorio": "Desarrollo economico",
    "Autorizacion de ocupacion de espacios publicos": "Desarrollo economico",
    "Copias certificadas de actas del registro civil": "Registro civil",
    "Celebracion de matrimonio civil": "Registro civil",
    "Constancia tributaria o de no adeudo": "Administracion tributaria"
}

registros = []

# Generar 1000 registros simulados
for i in range(1000):

    tipo = random.choice(list(tramites.keys()))
    area = tramites[tipo]

    dias_transcurridos = random.randint(1, 35)
    documentos_completos = random.choice([0, 1])
    carga_area = random.randint(1, 10)
    retrasos_historicos = random.randint(0, 8)

    # Calcular puntuacion de riesgo
    puntuacion = 0

    if dias_transcurridos > 15:
        puntuacion += 2
    if dias_transcurridos > 25:
        puntuacion += 1
    if documentos_completos == 0:
        puntuacion += 2
    if carga_area >= 8:
        puntuacion += 1
    if retrasos_historicos >= 5:
        puntuacion += 1

    riesgo = 1 if puntuacion >= 3 else 0

    registros.append({
        "tipo_tramite": tipo,
        "area_responsable": area,
        "dias_transcurridos": dias_transcurridos,
        "documentos_completos": documentos_completos,
        "carga_area": carga_area,
        "retrasos_historicos": retrasos_historicos,
        "riesgo_retraso": riesgo
    })

# Crear y guardar el archivo CSV
df = pd.DataFrame(registros)

ruta = Path(__file__).resolve().parent / "tramites_municipales.csv"
df.to_csv(ruta, index=False, encoding="utf-8-sig")

print("DATOS MUNICIPALES GENERADOS CORRECTAMENTE")
print("Total de registros:", len(df))

print("\nCANTIDAD POR TIPO DE TRAMITE:")
print(df["tipo_tramite"].value_counts())

print("\nDISTRIBUCION DEL RIESGO:")
print(df["riesgo_retraso"].value_counts())

print("\nPRIMEROS REGISTROS:")
print(df.head())
