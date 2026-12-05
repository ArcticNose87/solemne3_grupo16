# Solemne III - Dashboard interactivo de ciencia de datos

**Asignatura:** Introducción a la Ciencia de Datos
**Grupo:** Nro. 16 (semilla aleatoria = 16)
**Integrantes:** Juan Pablo Salazar, Diego Ramirez, Johann Vera, Matias Bustamante.

**Dashboard en línea:** https://TU-APP.streamlit.app  *(reemplazar por la URL pública)*
**Video de presentación:** https://ENLACE-AL-VIDEO  *(reemplazar)*

---

## 1. Descripción del proyecto

Proyecto desarrollado con la metodología **CRISP-DM** sobre el conjunto de datos **Default of Credit Card Clients** del repositorio UCI (https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

- **Pregunta analítica:** ¿es posible clasificar a los clientes de tarjeta de crédito según su probabilidad de impago en el mes siguiente, a partir de su historial de pagos, montos facturados, pagos previos y variables demográficas?
- **Técnica:** clasificación binaria (1 = impago, 0 = no impago).
- **Usuario de los resultados:** Jefe de Riesgo Crediticio.
- **Decisión que informa:** priorizar qué clientes requieren revisión preventiva, ajuste de límite de crédito o contacto de cobranza temprana antes del cierre del ciclo de facturación.
- **Criterio de éxito (fijado antes de experimentar):** recall de la clase impago >= 0,60 en el conjunto de prueba, porque no detectar un impago cuesta más que una gestión preventiva innecesaria.
- **Modelo:** el elegido por mayor F1 en validación cruzada (Cuaderno 2, sección 5). El dashboard indica el modelo cargado y lo compara con una línea base (árbol de profundidad 3).

## 2. Datos

- **Fuente:** UCI Machine Learning Repository, *Default of Credit Card Clients*. Datos reales (no sintéticos) de 30.000 tarjetahabientes de un banco de Taiwán, abril a septiembre de 2005.
- **Archivo:** `data/default of credit card clients.xls`
- **Muestra de trabajo:** 80 % de los registros, estratificada por la **variable objetivo** (`default`), con semilla aleatoria 16. Se estratifica por el objetivo porque está desbalanceado (aprox. 22 % de impago) y así la muestra conserva esa proporción.
- **Partición:** sobre la muestra preparada, 70 % entrenamiento y 30 % prueba, estratificada y con la misma semilla. La prueba no se usa para ajustar nada.
- **Referencia:** Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473-2480. *(verificar la cita en la página de UCI)*

## 3. Estructura del repositorio

```
solemne3_grupo16/
|-- README.md
|-- requirements.txt
|-- app.py
|-- data/
|   |-- default of credit card clients.xls
|-- notebook/
|   |-- 01_comprension_y_preparacion.ipynb
|   |-- 02_modelado_y_evaluacion.ipynb
|-- modelo/
    |-- modelo.pkl
    |-- info_modelo.json
    |-- test_con_probabilidades.csv
    |-- importancias.csv
```

| Elemento | Contenido |
|---|---|
| `notebook/01_...` | Comprensión del problema y de los datos, muestra del 80 %, preparación y partición. Genera `data/muestra_80.csv`, `data/train.csv` y `data/test.csv` |
| `notebook/02_...` | Modelado, validación, evaluación técnica y propuesta de aplicación. Genera los 4 archivos de `modelo/` |
| `modelo/modelo.pkl` | Modelo entrenado que usa el dashboard |
| `modelo/info_modelo.json` | Modelo elegido, hiperparámetros, umbral, columnas, métricas en prueba y línea base |
| `modelo/test_con_probabilidades.csv` | Conjunto de prueba con la probabilidad estimada por el modelo |
| `modelo/importancias.csv` | Importancia por permutación de cada variable |
| `app.py` | Aplicación Streamlit (dashboard) |

## 4. Requisitos

- Python 3.11 o superior (verificar con `python --version`).
- Las dependencias están en `requirements.txt`. El archivo `.pkl` se guardó con una versión concreta de scikit-learn: si el dashboard no carga el modelo, instale esa misma versión o vuelva a ejecutar el Cuaderno 2.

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

### 5.3 Ejecutar los cuadernos (opcional)

Solo es necesario si se quiere reproducir el análisis. Los cuadernos leen `../data` y `../modelo`, por eso deben abrirse desde la carpeta `notebook/`.

```bash
pip install jupyter
cd notebook
jupyter notebook
```

Ejecutar **en orden** (01 y luego 02), cada uno de principio a fin (*Kernel -> Restart & Run All*). Ambos usan `SEED = 16`.

> Al ejecutar el cuaderno 02 se vuelven a guardar los archivos de `modelo/`. Si cambia el modelo, el dashboard cambia con él.

### 5.4 Ejecutar el dashboard

Desde la raíz del repositorio:

```bash
streamlit run app.py
```

Se abre en el navegador en `http://localhost:8501`.

## 6. Uso del dashboard

1. **Resultados del modelo:** métricas (recall, precisión, F1, AUC-ROC) sobre el conjunto de prueba, matriz de confusión, curva de recall y precisión según umbral, tasa de impago según `PAY_1`, comparación con la línea base y contraste con el criterio de éxito.
2. **Controles de exploración (barra lateral):** tres controles que actualizan los indicadores y gráficos de la pestaña 1.
   - Umbral de decisión (0,05 a 0,95): también se aplica a la pestaña 2.
   - Rango de edad.
   - Mínimo de meses con atraso.
3. **Predecir un registro nuevo:** mediante formulario o carga de un archivo CSV (hasta 5.000 filas). Si faltan datos o son inválidos, la aplicación muestra un mensaje que indica qué columna y qué filas corregir, y sigue funcionando.
4. **Hallazgo y limitaciones:** el hallazgo principal con su implicación para la decisión, y las limitaciones del análisis.

**Formato esperado del CSV** (separado por comas, UTF-8, una fila por cliente; la app ofrece una plantilla descargable):

| Columna | Tipo | Regla |
|---|---|---|
| `LIMIT_BAL` | número | mayor que 0 (NT$) |
| `SEX` | entero | 1 = hombre, 2 = mujer |
| `EDUCATION` | entero | 0 a 6 |
| `MARRIAGE` | entero | 0 a 3 |
| `AGE` | entero | 18 a 100 |
| `PAY_1` a `PAY_6` | entero | -2 a 9 (`PAY_1` es el mes más reciente; también se acepta `PAY_0`) |
| `BILL_AMT1` a `BILL_AMT6` | número | monto facturado (NT$) |
| `PAY_AMT1` a `PAY_AMT6` | número | mayor o igual a 0 (NT$) |

No se incluyen `ID` ni `default`.

## 7. Limitaciones

- **Antigüedad y representatividad:** datos de 2005 de una sola entidad en Taiwán; los patrones actuales o de otros mercados pueden diferir.
- **Códigos no documentados:** `PAY_*` incluye -2 y 0, y `EDUCATION` y `MARRIAGE` tienen categorías fuera del diccionario; se agruparon en la preparación.
- **Variables ausentes y asociación, no causalidad:** no hay ingreso ni deuda externa. Los resultados indican asociación predictiva y deben validarse con datos recientes antes de aplicarse.

## 8. Uso de inteligencia artificial

Se utilizó IA como apoyo para programar, para la creación de atributos (requisito 3.4) y para la revisión crítica del proyecto (requisito 8). La herramienta, la fecha, las consultas y las decisiones tomadas están en el informe y en sus anexos.

## 9. Contribuciones

El detalle de las tareas de cada integrante está en la declaración de contribuciones del informe.
