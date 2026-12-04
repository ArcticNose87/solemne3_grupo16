
# Solemne III – Dashboard interactivo de ciencia de datos

**Asignatura:** Introducción a la Ciencia de Datos  
**Grupo:** N° 16 (`SEED = 16`)  
**Integrantes:** Juan Pablo Salazar, Diego Ramirez, Johann Vera, Matias Bustamante  

**Dashboard en línea:** `https://TU-APP.streamlit.app` *(reemplazar por la URL pública)*  
**Video de presentación:** `https://ENLACE-AL-VIDEO` *(reemplazar)*  

---

## 1. Descripción del proyecto

Proyecto desarrollado bajo la metodología **CRISP-DM** sobre el conjunto de datos **Default of Credit Card Clients** del repositorio UCI (`https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients`), con el objetivo de anticipar el incumplimiento de pago en el mes siguiente (`default = 1`) mediante un modelo de clasificación binaria y un dashboard interactivo en Streamlit.

- **Pregunta analítica:** ¿Con qué desempeño es posible predecir si un cliente caerá en impago el mes siguiente (`default = 1`) a partir de su límite de crédito, variables demográficas, historial de pagos/facturación y variables derivadas del comportamiento de pago?
- **Técnica:** Clasificación binaria supervisada (`default` $\in \{0, 1\}$).
- **Usuario de los resultados:** Analista / jefe de riesgo crediticio o gestión de cartera.
- **Decisión que informa:** Priorización preventiva de clientes con mayor probabilidad de impago (monitoreo, revisión de línea o contacto temprano) frente a una gestión estándar.
- **Criterio de éxito:** *(Completar con la métrica, umbral y justificación exactos acordados en el cuaderno 01, sección 1.5, y el cuaderno 02, sección 6.1).*

---

## 2. Datos

- **Fuente:** UCI Machine Learning Repository — *Default of Credit Card Clients* (UCI ID 350).
- **Dataset original:** `30,000` registros y `25` variables (`ID`, demográficas, `LIMIT_BAL`, `PAY_0..6`, `BILL_AMT1..6`, `PAY_AMT1..6` y `default`).
- **Archivo fuente:** `data/default of credit card clients.xls`
- **Archivos generados en `data/`:** `data/muestra_80.csv`, `data/train.csv` y `data/test.csv`.
- **Particionamiento y muestra:** Muestra estratificada del **80 %** (`24,000` registros) por la variable `default` con `SEED = 16`; tras eliminar `ID` y duplicados exactos sin `ID`, se divide de forma estratificada en **70 % entrenamiento** (`16,786` filas) y **30 % prueba** (`7,194` filas), conservando ~22.1 % de casos positivos (`default = 1`).
- **Referencia:** Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, *36*(2), 2473–2480.

---

## 3. Estructura del repositorio

```text
solemne3_grupo16/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── default of credit card clients.xls
│   ├── muestra_80.csv
│   ├── train.csv
│   └── test.csv
├── modelo/
│   ├── importancias.csv
│   ├── info_modelo.json
│   ├── modelo.pkl
│   └── test_con_probabilidades.csv
└── notebook/
    ├── 01_comprension_y_preparacion.ipynb
    └── 02_modelado_y_evaluacion.ipynb

```

| Ruta | Descripción |
| --- | --- |
| `data/default of credit card clients.xls` | Conjunto de datos original descargado desde el repositorio UCI. |
| `data/muestra_80.csv` | Muestra estratificada del 80 % generada con `SEED = 16` en el cuaderno 01. |
| `data/train.csv` y `data/test.csv` | Conjuntos depurados y transformados de entrenamiento (70 %) y prueba (30 %). |
| `notebook/01_comprension_y_preparacion.ipynb` | Comprensión del negocio y de los datos, muestreo estratificado (80 %), limpieza, ingeniería de variables y partición `train`/`test` (`SEED = 16`). |
| `notebook/02_modelado_y_evaluacion.ipynb` | Entrenamiento, validación cruzada (`GridSearchCV`), revisión de fuga de información, evaluación en prueba, importancias y exportación de artefactos a `modelo/`. |
| `modelo/modelo.pkl` | Modelo final entrenado serializado y consumido por el dashboard. |
| `modelo/test_con_probabilidades.csv` | Conjunto de prueba enriquecido con las probabilidades predichas por el modelo. |
| `modelo/importancias.csv` | Importancias de variables calculadas sobre el modelo/evaluación. |
| `modelo/info_modelo.json` | Metadatos, hiperparámetros y métricas relevantes del modelo exportado. |
| `app.py` | Aplicación interactiva en Streamlit que consume los archivos de `modelo/` y `data/` para visualización y predicción. |

---

## 4. Requisitos

* **Python:** 3.10 o superior.
* **Dependencias:** Listadas en `requirements.txt` (incluyendo paquetes científicos, de modelado y Streamlit; para ejecutar los `.ipynb` localmente también se requiere `jupyter` o `ipykernel`).

---

## 5. Ejecución local

### 5.1 Clonar el repositorio

```bash
git clone [https://github.com/ArcticNose87/solemne3_grupo16.git](https://github.com/ArcticNose87/solemne3_grupo16.git)
cd solemne3_grupo16

```

### 5.2 Crear entorno virtual e instalar dependencias

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

```

### 5.3 Ejecutar los cuadernos

```bash
pip install jupyter
jupyter notebook

```

1. Abre `notebook/01_comprension_y_preparacion.ipynb` y ejecútalo completo (**Kernel → Restart & Run All**).
2. Abre `notebook/02_modelado_y_evaluacion.ipynb` y ejecútalo completo (**Kernel → Restart & Run All**).

Ambos cuadernos utilizan `SEED = 16`. Al finalizar el cuaderno 02, se actualizan los archivos dentro de `modelo/` (`modelo.pkl`, `test_con_probabilidades.csv`, `importancias.csv` e `info_modelo.json`).

### 5.4 Ejecutar el dashboard

```bash
streamlit run app.py

```

La aplicación quedará disponible en `http://localhost:8501`.

---

## 6. Uso del dashboard

1. **Resultados del modelo:** Muestra las métricas de evaluación sobre el conjunto de prueba (`7,194` registros) y los gráficos de desempeño del modelo seleccionado.
2. **Controles de exploración:** *(Completar con los dos controles implementados en `app.py`, por ejemplo: selector de umbral de clasificación para la probabilidad de impago y filtro por rango de edad o límite de crédito).*
3. **Predicción de nuevos registros:** Permite ingresar un caso mediante formulario o cargar un archivo `.csv`. Si faltan columnas requeridas, existen valores nulos/fuera de rango o tipos inválidos, la aplicación informa el problema y cómo corregirlo.

**Formato esperado del CSV:** *(Completar con la lista exacta de columnas y tipos de datos que valida `app.py`, indicando si espera las variables originales o ya transformadas).*

---

## 7. Limitaciones

El dataset proviene de una institución emisora en Taiwán con datos de 2005 y presenta desbalance de clases (~22.1 % de impago), lo que limita su extrapolación directa a contextos actuales o distintos mercados. Asimismo, existen categorías poco documentadas en variables categóricas (`EDUCATION` y `MARRIAGE`) y el desempeño operativo depende del umbral de decisión elegido.

---

## 8. Uso de inteligencia artificial

Se utilizó inteligencia artificial como apoyo para estructurar y revisar código, apoyar el diseño de variables derivadas (requisito 3.4) y realizar revisión crítica del proyecto (requisito 8). Las consultas específicas, criterios adoptados y decisiones finales se documentan en el informe y sus anexos.

---

## 9. Contribuciones

El detalle de las responsabilidades y aportes de cada integrante del grupo se encuentra en la declaración de contribuciones del informe.


