# Solemne III – Dashboard interactivo de ciencia de datos

**Asignatura:** Introducción a la Ciencia de Datos
**Grupo:** N° 16  *(semilla aleatoria = 216872711)*
**Integrantes:** Juan Pablo Salazar, Diego Ramirez, Johann Vera, Matias Bustamante.

**Dashboard en línea:** https://TU-APP.streamlit.app  *(reemplazar por la URL pública)*
**Video de presentación:** https://ENLACE-AL-VIDEO  *(reemplazar)*

---

## 1. Descripción del proyecto

Proyecto desarrollado con la metodología **CRISP-DM** sobre el conjunto de datos **Default of Credit Card Clients** del repositorio UCI (https://archive.ics.uci.edu/).

- **Pregunta analítica:** *(completar, por ejemplo: ¿es posible predecir si un cliente caerá en impago el mes siguiente a partir de su historial de pagos y datos demográficos?)*
- **Técnica:** Clasificación
- **Usuario de los resultados:** *(completar, por ejemplo: jefe de riesgo crediticio)*
- **Decisión que informa:** *(completar)*
- **Criterio de éxito:** *(completar: métrica, umbral y justificación definidos en el requisito 1.5)*

## 2. Datos

- **Fuente:** UCI Machine Learning Repository, *Default of Credit Card Clients*.
- **Archivo:** `data/default of credit card clients.xls`
- **Muestra de trabajo:** 80 % de los registros, estratificada por *(variable de estratificación)*, con semilla aleatoria igual al número del grupo.
- **Referencia:** Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480. *(verificar la cita en la página de UCI)*

## 3. Estructura del repositorio

```
├── README.md
├── requirements.txt
├── data/
│   └── default of credit card clients.xls
├── notebooks/
│   ├── 01_comprension_y_preparacion.ipynb
│   └── 02_modelado_y_evaluacion.ipynb
├── modelo/
│   └── modelo.pkl
└── app.py
```

| Elemento | Contenido |
|---|---|
| `notebooks/01_...` | Comprensión del problema y de los datos, muestra del 80 %, preparación |
| `notebooks/02_...` | Modelado, validación y evaluación técnica |
| `modelo/modelo.pkl` | Modelo entrenado que usa el dashboard |
| `app.py` | Aplicación Streamlit (dashboard) |

## 4. Requisitos

- Python 3.10 o superior
- Las dependencias están en `requirements.txt`

## 5. Ejecución local

### 5.1 Clonar el repositorio

```bash
git clone https://github.com/ArcticNose87/solemne3_grupo16.git
cd solemne3_grupo16
```

### 5.2 Crear entorno virtual e instalar dependencias

**Linux / Mac**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 5.3 Ejecutar los cuadernos

```bash
pip install jupyter
jupyter notebook
```

Abrir los cuadernos de la carpeta `notebooks/` y ejecutarlos **en orden**, de principio a fin (*Kernel → Restart & Run All*). Todos usan `SEED = X` (número del grupo).

> Si el modelo se vuelve a entrenar, el cuaderno 02 guarda un nuevo `modelo/modelo.pkl`.

### 5.4 Ejecutar el dashboard

```bash
streamlit run app.py
```

Se abre en el navegador en `http://localhost:8501`.

## 6. Uso del dashboard

1. **Resultados del modelo:** métricas sobre el conjunto de prueba y gráfico de evaluación.
2. **Controles de exploración:** *(describir los dos controles, por ejemplo: filtro por rango de edad y umbral de decisión)*.
3. **Predicción de un nuevo registro:** mediante formulario o carga de un archivo CSV. Si faltan datos o son inválidos, la aplicación muestra un mensaje explicando cómo corregirlos.

Formato esperado del CSV: *(listar las columnas y sus tipos)*.

## 7. Limitaciones

*(Resumir en 2 o 3 líneas las limitaciones principales: antigüedad de los datos, representatividad geográfica, variables ausentes, etc.)*

## 8. Uso de inteligencia artificial

Se utilizó IA como apoyo para programar, para la creación de atributos (requisito 3.4) y para la revisión crítica del proyecto (requisito 8). El detalle de las consultas y de las decisiones tomadas está en el informe y en sus anexos.

## 9. Contribuciones

El detalle de las tareas de cada integrante está en la declaración de contribuciones del informe.
