import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# =====================================================
# 1. CONFIGURACION GENERAL
# =====================================================

BASE = Path(__file__).resolve().parent
BD = BASE / "sigtm.db"
RUTA_MODELO = BASE / "modelos" / "modelo_sigtm.keras"
RUTA_PREPROCESAMIENTO = BASE / "modelos" / "preprocesamiento.pkl"

st.set_page_config(
    page_title="SIGTM | Portal Municipal",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================
# 2. CATALOGO DE TRAMITES
# =====================================================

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
    "Constancia tributaria o de no adeudo": "Administracion tributaria",
}

# =====================================================
# 3. CARGA DEL MODELO
# =====================================================

@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model(RUTA_MODELO)
    preprocesamiento = joblib.load(RUTA_PREPROCESAMIENTO)
    return modelo, preprocesamiento


try:
    if not RUTA_MODELO.exists():
        st.error("No se encontró modelos/modelo_sigtm.keras.")
        st.stop()

    if not RUTA_PREPROCESAMIENTO.exists():
        st.error("No se encontró modelos/preprocesamiento.pkl.")
        st.stop()

    modelo, preprocesamiento = cargar_modelo()
    UMBRAL = float(preprocesamiento["umbral"])

except Exception as error:
    st.error(f"No se pudo cargar el modelo de Machine Learning: {error}")
    st.stop()


# =====================================================
# 4. BASE DE DATOS
# =====================================================

def conectar():
    return sqlite3.connect(BD)


def preparar_bd():
    with conectar() as conexion:
        cursor = conexion.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tramites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ciudadano TEXT NOT NULL,
                tipo_tramite TEXT NOT NULL,
                area_responsable TEXT NOT NULL,
                dias_transcurridos INTEGER,
                documentos_completos INTEGER,
                carga_area INTEGER,
                retrasos_historicos INTEGER,
                plazo_legal_dias INTEGER,
                documentos_requeridos INTEGER,
                numero_observaciones INTEGER,
                numero_derivaciones INTEGER,
                personal_disponible INTEGER,
                nivel_complejidad INTEGER,
                riesgo TEXT,
                probabilidad REAL,
                prioridad TEXT,
                estado TEXT,
                fecha_registro TEXT
            )
        """)

        columnas_nuevas = [
            "plazo_legal_dias INTEGER",
            "documentos_requeridos INTEGER",
            "numero_observaciones INTEGER",
            "numero_derivaciones INTEGER",
            "personal_disponible INTEGER",
            "nivel_complejidad INTEGER",
        ]

        columnas_existentes = [
            fila[1]
            for fila in cursor.execute(
                "PRAGMA table_info(tramites)"
            ).fetchall()
        ]

        for columna in columnas_nuevas:
            nombre = columna.split()[0]

            if nombre not in columnas_existentes:
                cursor.execute(
                    f"ALTER TABLE tramites ADD COLUMN {columna}"
                )

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS notificaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tramite_id INTEGER,
                mensaje TEXT,
                fecha TEXT
            )
        """)

        conexion.commit()


def obtener_tramites():
    with conectar() as conexion:
        return pd.read_sql_query(
            "SELECT * FROM tramites ORDER BY id DESC",
            conexion
        )


def crear_notificacion(codigo, mensaje):
    with conectar() as conexion:
        conexion.execute(
            """
            INSERT INTO notificaciones (tramite_id, mensaje, fecha)
            VALUES (?, ?, ?)
            """,
            (
                codigo,
                mensaje,
                datetime.now().strftime("%d/%m/%Y %H:%M"),
            ),
        )
        conexion.commit()


preparar_bd()


# =====================================================
# 5. ESTILOS
# =====================================================

st.markdown("""
<style>
.stApp { background: #F3F6F9; }

.block-container {
    max-width: 1400px;
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
}

h1, h2, h3 { color: #19344D; }
p, label, span { color: inherit; }

div[role="radiogroup"] { gap: 8px; }

div[role="radiogroup"] label {
    background: #FFFFFF;
    border: 1px solid #D8E0E8;
    border-radius: 8px;
    padding: 8px 14px;
}

.stButton button, .stFormSubmitButton button {
    background: #173B57;
    color: white;
    border: 1px solid #173B57;
    border-radius: 7px;
    min-height: 40px;
    font-weight: 600;
}

.stButton button:hover, .stFormSubmitButton button:hover {
    background: #285D78;
    color: white;
    border-color: #285D78;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border: 1px solid #DFE5EB;
    border-radius: 10px;
}

div[data-testid="stForm"] {
    background: white;
    padding: 20px;
    border: 1px solid #DFE5EB;
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #DFE5EB;
    border-radius: 9px;
}

.portal-card {
    background: white;
    padding: 22px;
    border: 1px solid #DFE5EB;
    border-radius: 10px;
    min-height: 155px;
    margin-bottom: 10px;
}

.hero {
    background: linear-gradient(110deg, #173B57, #285D78);
    padding: 46px 38px;
    border-radius: 12px;
    color: white;
    margin: 12px 0 26px 0;
}

.hero h1 {
    color: white !important;
    font-size: 35px;
}

.hero p {
    color: #E5EDF3 !important;
    font-size: 17px;
    max-width: 780px;
}

.pie {
    text-align: center;
    color: #667788;
    font-size: 13px;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. CABECERA Y NAVEGACION
# =====================================================

def cambiar_pagina(destino):
    st.session_state["pagina"] = destino


if "pagina" not in st.session_state:
    st.session_state["pagina"] = "Inicio"


cabecera1, cabecera2 = st.columns([5, 1])

with cabecera1:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:14px;">
      <div style="background:#173B57;color:white;width:52px;height:52px;
                  border-radius:9px;display:flex;align-items:center;
                  justify-content:center;font-size:28px;">🏛️</div>
      <div>
        <div style="color:#19344D;font-size:23px;font-weight:800;">SIGTM</div>
        <div style="color:#617386;font-size:12px;letter-spacing:.5px;">
          SISTEMA INTELIGENTE DE GESTIÓN DE TRÁMITES MUNICIPALES
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

with cabecera2:
    with st.popover("☰ Menú", use_container_width=True):
        st.markdown("### Accesos del portal")

        opciones_menu = [
            ("🏠 Inicio", "Inicio"),
            ("📄 Registrar trámite", "Trámites"),
            ("🔎 Seguimiento", "Seguimiento"),
            ("🔔 Notificaciones", "Notificaciones"),
            ("📊 Administración", "Administración"),
        ]

        for etiqueta, destino in opciones_menu:
            st.button(
                etiqueta,
                key=f"menu_{destino}",
                use_container_width=True,
                on_click=cambiar_pagina,
                args=(destino,),
            )


st.markdown(
    '<div style="height:4px;background:#173B57;border-radius:5px;margin:14px 0;"></div>',
    unsafe_allow_html=True,
)

paginas = [
    "Inicio",
    "Trámites",
    "Seguimiento",
    "Notificaciones",
    "Administración",
]

st.radio(
    "Navegación principal",
    paginas,
    horizontal=True,
    key="pagina",
    label_visibility="collapsed",
)

pagina = st.session_state["pagina"]


# =====================================================
# 7. FUNCIONES AUXILIARES
# =====================================================

def mostrar_grafico_barras(
    serie,
    titulo,
    etiqueta_x="",
    etiqueta_y="Cantidad"
):
    if serie.empty:
        st.info("No hay datos suficientes para generar este gráfico.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))

    serie = serie.sort_values(ascending=False)
    barras = ax.bar(serie.index.astype(str), serie.values)

    ax.set_title(
        titulo,
        fontsize=13,
        fontweight="bold",
        pad=14
    )

    ax.set_ylabel(etiqueta_y)
    ax.set_xlabel(etiqueta_x)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=25)

    for barra, valor in zip(barras, serie.values):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            str(int(valor)),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def mostrar_grafico_linea(datos):
    if datos.empty or "fecha_registro" not in datos.columns:
        st.info("Aún no hay datos para mostrar la evolución mensual.")
        return

    fechas = pd.to_datetime(
        datos["fecha_registro"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    validas = fechas.notna()

    if not validas.any():
        st.info(
            "No hay fechas válidas para construir la evolución mensual."
        )
        return

    mensual = (
        fechas[validas]
        .dt.to_period("M")
        .astype(str)
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(9, 3.8))

    ax.plot(
        mensual.index,
        mensual.values,
        marker="o",
        linewidth=2
    )

    ax.set_title(
        "Evolución mensual de trámites registrados",
        fontweight="bold"
    )

    ax.set_ylabel("Cantidad de trámites")
    ax.set_xlabel("Mes")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def metricas_generales(datos):
    total = len(datos)

    pendientes = (
        int((datos["estado"] == "Pendiente").sum())
        if total else 0
    )

    alto = (
        int((datos["riesgo"] == "Alto").sum())
        if total else 0
    )

    resueltos = (
        int((datos["estado"] == "Resuelto").sum())
        if total else 0
    )

    return total, pendientes, alto, resueltos


# =====================================================
# 8. FUNCIONES DEL NUEVO MODELO
# =====================================================

def convertir_tipo_tramite(tipo):
    tipo = tipo.lower()

    if "licencia" in tipo:
        return "Licencia"

    elif (
        "certificado" in tipo
        or "inspeccion" in tipo
        or "copias certificadas" in tipo
    ):
        return "Certificado"

    elif "constancia" in tipo:
        return "Constancia"

    else:
        return "Autorizacion"


def convertir_area(area):
    equivalencias = {
        "Desarrollo economico": "Atencion Ciudadana",
        "Gestion de riesgos": "Obras Publicas",
        "Desarrollo urbano": "Desarrollo Urbano",
        "Catastro": "Desarrollo Urbano",
        "Registro civil": "Atencion Ciudadana",
        "Administracion tributaria": "Tributacion",
    }

    return equivalencias.get(area, "Administracion")


def preparar_entrada_modelo(entrada):
    variables_categoricas = preprocesamiento["variables_categoricas"]
    variables_numericas = preprocesamiento["variables_numericas"]
    columnas_modelo = preprocesamiento["columnas_modelo"]
    escalador = preprocesamiento["escalador"]

    datos = pd.get_dummies(
        entrada,
        columns=variables_categoricas
    )

    datos = datos.reindex(
        columns=columnas_modelo,
        fill_value=0
    )

    datos[variables_numericas] = escalador.transform(
        datos[variables_numericas]
    )

    return datos.to_numpy(dtype="float32")


def evaluar_tramite(entrada):
    datos = preparar_entrada_modelo(entrada)

    salida = modelo.predict(datos, verbose=0)

    probabilidad = float(np.asarray(salida).reshape(-1)[0])

    prediccion = int(probabilidad >= UMBRAL)

    return prediccion, probabilidad


# =====================================================
# 9. DATOS ACTUALES
# =====================================================

df = obtener_tramites()

total, pendientes, riesgo_alto, resueltos = metricas_generales(df)


# =====================================================
# 10. INICIO
# =====================================================

if pagina == "Inicio":

    st.markdown("""
    <div class="hero">
      <div style="font-size:13px;letter-spacing:2px;color:#DCE8F0;font-weight:600;">
        PORTAL DE SERVICIOS MUNICIPALES
      </div>
      <h1>Trámites municipales en línea</h1>
      <p>Registra solicitudes, consulta el avance de tus expedientes y conoce
      cómo la analítica predictiva ayuda a identificar posibles retrasos
      en la atención municipal.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Servicios digitales")
    st.write("Selecciona el servicio que necesitas.")

    c1, c2, c3 = st.columns(3)

    tarjetas = [
        (
            c1,
            "📄",
            "Registro de trámites",
            "Registra una nueva solicitud municipal.",
            "Iniciar trámite",
            "Trámites",
            "inicio_registro",
        ),
        (
            c2,
            "🔎",
            "Seguimiento",
            "Consulta el estado de tu expediente.",
            "Consultar expediente",
            "Seguimiento",
            "inicio_consulta",
        ),
        (
            c3,
            "🔔",
            "Notificaciones",
            "Revisa los avisos de tus solicitudes.",
            "Ver notificaciones",
            "Notificaciones",
            "inicio_avisos",
        ),
    ]

    for col, icono, titulo, descripcion, boton, destino, key in tarjetas:
        with col:
            st.markdown(
                f'<div class="portal-card"><div style="font-size:30px;">{icono}</div>'
                f'<h3>{titulo}</h3><p>{descripcion}</p></div>',
                unsafe_allow_html=True,
            )

            st.button(
                boton,
                key=key,
                use_container_width=True,
                on_click=cambiar_pagina,
                args=(destino,),
            )

    st.divider()

    st.subheader("Catálogo de trámites municipales")
    st.write(
        "El prototipo contempla 15 procedimientos municipales de referencia."
    )

    for inicio in range(0, len(tramites), 3):
        columnas = st.columns(3)

        for columna, (nombre, area) in zip(
            columnas,
            list(tramites.items())[inicio:inicio + 3]
        ):
            with columna:
                st.markdown(
                    f'<div class="portal-card" style="min-height:105px;padding:15px;">'
                    f'<b style="color:#19344D;">{nombre}</b>'
                    f'<p style="color:#667788;font-size:13px;margin-top:8px;">'
                    f'Área: {area}</p></div>',
                    unsafe_allow_html=True,
                )

    st.divider()

    st.subheader("Indicadores generales del sistema")

    a, b, c, d = st.columns(4)

    a.metric("Trámites registrados", total)
    b.metric("Pendientes", pendientes)
    c.metric("Riesgo alto", riesgo_alto)
    d.metric("Resueltos", resueltos)

    st.caption(
        "Los indicadores se actualizan con los expedientes guardados "
        "en la base de datos."
    )


# =====================================================
# 11. REGISTRO DE TRÁMITES
# =====================================================

elif pagina == "Trámites":

    st.title("Registro de trámites municipales")
    st.write("Ingresa los datos del ciudadano y de su solicitud.")

    with st.form("formulario_registro"):

        ciudadano = st.text_input(
            "Nombre completo del ciudadano"
        )

        tipo = st.selectbox(
            "Tipo de trámite",
            list(tramites.keys())
        )

        st.markdown("#### Información del expediente")

        col1, col2 = st.columns(2)

        with col1:

            dias = st.number_input(
                "Días transcurridos",
                min_value=1,
                max_value=365,
                value=5
            )

            documentos = st.selectbox(
                "¿Documentos completos?",
                ["Sí", "No"]
            )

            plazo_legal = st.number_input(
                "Plazo legal (días)",
                min_value=1,
                max_value=365,
                value=30
            )

            documentos_requeridos = st.number_input(
                "Documentos requeridos",
                min_value=1,
                max_value=30,
                value=5
            )

            observaciones = st.number_input(
                "Número de observaciones",
                min_value=0,
                max_value=20,
                value=0
            )

        with col2:

            carga = st.slider(
                "Carga de trabajo del área",
                1,
                10,
                5
            )

            retrasos = st.slider(
                "Retrasos históricos del área",
                0,
                8,
                2
            )

            derivaciones = st.number_input(
                "Número de derivaciones",
                min_value=0,
                max_value=20,
                value=1
            )

            personal = st.number_input(
                "Personal disponible",
                min_value=1,
                max_value=50,
                value=5
            )

            complejidad = st.slider(
                "Nivel de complejidad",
                1,
                5,
                3
            )

        enviar = st.form_submit_button(
            "Registrar y evaluar trámite",
            use_container_width=True
        )

    if enviar:

        if not ciudadano.strip():
            st.error("Ingresa el nombre del ciudadano.")

        else:

            area = tramites[tipo]
            docs = 1 if documentos == "Sí" else 0

            entrada = pd.DataFrame([{
                "tipo_tramite": convertir_tipo_tramite(tipo),
                "area_responsable": convertir_area(area),
                "dias_transcurridos": int(dias),
                "documentos_completos": int(docs),
                "carga_area": int(carga),
                "retrasos_historicos": int(retrasos),
                "plazo_legal_dias": int(plazo_legal),
                "documentos_requeridos": int(documentos_requeridos),
                "numero_observaciones": int(observaciones),
                "numero_derivaciones": int(derivaciones),
                "personal_disponible": int(personal),
                "nivel_complejidad": int(complejidad),
            }])

            try:
                prediccion, probabilidad = evaluar_tramite(entrada)

            except Exception as error:
                st.error(
                    f"No se pudo evaluar el expediente con el modelo: {error}"
                )
                st.stop()

            riesgo = "Alto" if prediccion == 1 else "Bajo"

            prioridad = (
                "Alta" if probabilidad >= 0.70
                else "Media" if probabilidad >= 0.40
                else "Baja"
            )

            with conectar() as conexion:

                cursor = conexion.cursor()

                cursor.execute("""
                    INSERT INTO tramites (
                        ciudadano,
                        tipo_tramite,
                        area_responsable,
                        dias_transcurridos,
                        documentos_completos,
                        carga_area,
                        retrasos_historicos,
                        plazo_legal_dias,
                        documentos_requeridos,
                        numero_observaciones,
                        numero_derivaciones,
                        personal_disponible,
                        nivel_complejidad,
                        riesgo,
                        probabilidad,
                        prioridad,
                        estado,
                        fecha_registro
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ciudadano.strip(),
                    tipo,
                    area,
                    int(dias),
                    docs,
                    int(carga),
                    int(retrasos),
                    int(plazo_legal),
                    int(documentos_requeridos),
                    int(observaciones),
                    int(derivaciones),
                    int(personal),
                    int(complejidad),
                    riesgo,
                    probabilidad,
                    prioridad,
                    "Pendiente",
                    datetime.now().strftime("%d/%m/%Y %H:%M"),
                ))

                codigo = cursor.lastrowid
                conexion.commit()

            crear_notificacion(
                codigo,
                f"Su trámite fue registrado. Estado: Pendiente. Riesgo: {riesgo}.",
            )

            st.success(
                f"Trámite registrado correctamente. "
                f"Código de seguimiento: {codigo}"
            )

            st.subheader("Resultado de la evaluación inteligente")

            x, y, z = st.columns(3)

            x.metric("Riesgo de retraso", riesgo)
            y.metric(
                "Probabilidad estimada",
                f"{probabilidad * 100:.2f}%"
            )
            z.metric("Prioridad sugerida", prioridad)

            if riesgo == "Alto":
                st.warning(
                    "El expediente requiere revisión y posible atención prioritaria."
                )
            else:
                st.success(
                    "El modelo no identifica un riesgo alto de retraso "
                    "para este expediente."
                )

            st.info(f"Guarda tu código de seguimiento: {codigo}")

            st.caption(
                "La predicción es una herramienta de apoyo y no reemplaza "
                "la evaluación del personal municipal."
            )


# =====================================================
# 12. SEGUIMIENTO
# =====================================================

elif pagina == "Seguimiento":

    st.title("Consulta y seguimiento de expedientes")

    st.write(
        "Ingresa el código de seguimiento entregado al registrar la solicitud."
    )

    if "codigo_consultado" not in st.session_state:
        st.session_state["codigo_consultado"] = None

    with st.form("formulario_busqueda"):

        codigo_busqueda = st.number_input(
            "Código de expediente",
            min_value=1,
            step=1,
            value=(
                int(st.session_state["codigo_consultado"])
                if st.session_state["codigo_consultado"] is not None
                else 1
            ),
            key="campo_codigo_busqueda",
        )

        buscar = st.form_submit_button(
            "Consultar expediente",
            use_container_width=True,
        )

    if buscar:
        st.session_state["codigo_consultado"] = int(codigo_busqueda)
        st.session_state.pop("mensaje_actualizacion", None)

    codigo_actual = st.session_state["codigo_consultado"]

    if codigo_actual is not None:

        with conectar() as conexion:
            resultado = pd.read_sql_query(
                "SELECT * FROM tramites WHERE id = ?",
                conexion,
                params=(codigo_actual,),
            )

        if resultado.empty:

            st.error(
                f"No se encontró el expediente N.° {codigo_actual}. "
                "Verifica el código ingresado."
            )

        else:

            tramite = resultado.iloc[0]

            st.success("Expediente encontrado.")

            st.subheader(
                f"Expediente municipal N.° {codigo_actual}"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Ciudadano:**", tramite["ciudadano"])
                st.write("**Trámite:**", tramite["tipo_tramite"])
                st.write("**Área responsable:**", tramite["area_responsable"])
                st.write("**Fecha de registro:**", tramite["fecha_registro"])

            with col2:
                st.write("**Estado actual:**", tramite["estado"])
                st.write("**Riesgo estimado:**", tramite["riesgo"])
                st.write("**Prioridad sugerida:**", tramite["prioridad"])

            st.divider()

            st.subheader("Actualización del estado")

            estados = [
                "Pendiente",
                "En revision",
                "En proceso",
                "Observado",
                "Resuelto",
            ]

            estado_actual = str(tramite["estado"])

            indice = (
                estados.index(estado_actual)
                if estado_actual in estados
                else 0
            )

            with st.form(f"formulario_estado_{codigo_actual}"):

                nuevo_estado = st.selectbox(
                    "Nuevo estado",
                    estados,
                    index=indice,
                    key=f"nuevo_estado_{codigo_actual}",
                )

                actualizar = st.form_submit_button(
                    "Guardar cambio de estado",
                    use_container_width=True,
                )

            if actualizar:

                if nuevo_estado != estado_actual:

                    with conectar() as conexion:
                        conexion.execute(
                            "UPDATE tramites SET estado = ? WHERE id = ?",
                            (nuevo_estado, codigo_actual),
                        )
                        conexion.commit()

                    crear_notificacion(
                        codigo_actual,
                        f"El estado de su trámite cambió a: {nuevo_estado}.",
                    )

                    tramite["estado"] = nuevo_estado

                    st.success(
                        f"El expediente N.° {codigo_actual} "
                        f"ahora está: {nuevo_estado}."
                    )

                else:
                    st.info("El trámite ya tiene ese estado.")


# =====================================================
# 13. NOTIFICACIONES
# =====================================================

elif pagina == "Notificaciones":

    st.title("Centro de notificaciones")

    st.write(
        "Avisos generados por el sistema sobre los expedientes registrados."
    )

    with conectar() as conexion:
        avisos = pd.read_sql_query(
            "SELECT * FROM notificaciones ORDER BY id DESC",
            conexion
        )

    if avisos.empty:

        st.info("No existen notificaciones registradas.")

    else:

        st.metric("Total de notificaciones", len(avisos))

        for _, aviso in avisos.iterrows():
            st.info(
                f"Trámite N.° {aviso['tramite_id']} | "
                f"{aviso['mensaje']} | {aviso['fecha']}"
            )

    st.caption(
        "Las notificaciones son internas del prototipo. Todavía no se envían "
        "por SMS, correo electrónico o WhatsApp."
    )


# =====================================================
# 14. PANEL ADMINISTRATIVO Y GRAFICOS
# =====================================================

elif pagina == "Administración":

    st.title("Panel administrativo municipal")

    st.write(
        "Supervisión de expedientes e indicadores para identificar posibles "
        "cuellos de botella en la atención municipal."
    )

    datos = obtener_tramites()

    total, pendientes, alto, resueltos = metricas_generales(datos)

    a, b, c, d = st.columns(4)

    a.metric("Total de trámites", total)
    b.metric("Pendientes", pendientes)
    c.metric("Riesgo alto", alto)
    d.metric("Resueltos", resueltos)

    if not datos.empty:

        st.divider()

        st.subheader("Análisis de los expedientes")

        col1, col2 = st.columns(2)

        with col1:
            mostrar_grafico_barras(
                datos["estado"].value_counts(),
                "Trámites según estado",
                "Estado",
            )

        with col2:
            mostrar_grafico_barras(
                datos["riesgo"].value_counts(),
                "Clasificación del riesgo de retraso",
                "Nivel de riesgo",
            )

        col3, col4 = st.columns(2)

        with col3:
            mostrar_grafico_barras(
                datos["area_responsable"].value_counts(),
                "Carga de trámites por área responsable",
                "Área municipal",
            )

        with col4:
            mostrar_grafico_linea(datos)

        st.divider()

        st.subheader("Expedientes con riesgo alto")

        expedientes_riesgo = datos[
            datos["riesgo"] == "Alto"
        ]

        if not expedientes_riesgo.empty:

            st.dataframe(
                expedientes_riesgo[[
                    "id",
                    "ciudadano",
                    "tipo_tramite",
                    "area_responsable",
                    "probabilidad",
                    "prioridad",
                    "estado",
                ]],
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.success(
                "No hay expedientes clasificados con riesgo alto."
            )

        st.divider()

        st.subheader("Registro general de expedientes")

        st.dataframe(
            datos[[
                "id",
                "ciudadano",
                "tipo_tramite",
                "area_responsable",
                "riesgo",
                "prioridad",
                "estado",
                "fecha_registro",
            ]],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Todavía no existen registros. Registra algunos trámites desde "
            "la sección Trámites para generar indicadores y gráficos."
        )

    st.caption(
        "Los gráficos se generan con los registros almacenados en sigtm.db. "
        "Con pocos expedientes, los indicadores son únicamente demostrativos."
    )


# =====================================================
# 15. PIE DE PAGINA
# =====================================================

st.markdown("""
<hr>
<div class="pie">
  <b>SIGTM | Sistema Inteligente de Gestión de Trámites Municipales</b><br>
  Prototipo académico desarrollado con Python, Streamlit y Machine Learning.<br>
  Tecnología al servicio de la gestión municipal.
</div>
""", unsafe_allow_html=True)