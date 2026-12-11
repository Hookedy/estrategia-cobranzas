# Plan de implementación — Portafolio Estrategia de Cobranzas

**Objetivo:** construir el pipeline (limpieza → variables → modelo → segmentación → estrategias), la base DuckDB, los notebooks narrados y la app Streamlit descritos en el diseño.

**Arquitectura:** la lógica vive en el paquete `src/cobranzas/` (funciones puras sobre DataFrames, con pruebas). `pipeline.py` las encadena y escribe tablas Parquet en `data/processed/` (versionadas). `base_datos.py` construye al vuelo una base DuckDB de solo lectura a partir de esos Parquet. Los notebooks importan el paquete y narran el análisis.

**Stack:** Python 3.10, pandas, numpy, scikit-learn, LightGBM, DuckDB, pyarrow, Streamlit, Plotly, pytest, Jupyter.

**Diseño:** `docs/diseno.md` (leer junto con este plan).

## Restricciones globales

- Python 3.10, Windows; rutas con `pathlib`, archivos de texto en UTF-8.
- Sin instalación del paquete: `pytest.ini` usa `pythonpath = src`; la app y los notebooks agregan `src` a `sys.path`.
- `requirements.txt` = solo lo que necesita la app (pandas, numpy, pyarrow, streamlit, plotly). `requirements-dev.txt` = `-r requirements.txt` + duckdb, scikit-learn, lightgbm, xlrd, pytest, jupyter, nbconvert, ipykernel.
- Moneda NT$, sin conversión. Fecha de corte de la cartera: septiembre 2005.
- `sexo` y `estado_civil` **no** entran al modelo (criterio de crédito justo); se usan solo en el EDA.
- Todo supuesto del simulador se rotula como "supuesto" en la interfaz.

## Contrato de datos (nombres usados por todas las tareas)

Columnas crudas (UCI): `ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2..PAY_6, BILL_AMT1..6, PAY_AMT1..6` y objetivo `default payment next month` (variante Kaggle: `default.payment.next.month`).

Cartera limpia: `id_cliente, limite_credito, sexo, educacion, estado_civil, edad, estado_m1..estado_m6, saldo_m1..saldo_m6, pago_m1..pago_m6, mora_siguiente_mes, tiene_saldo_a_favor`
(`m1` = septiembre … `m6` = abril; `estado_m1` ← `PAY_0`, `estado_m2` ← `PAY_2`, …).

Variables agregadas: `bucket_actual, meses_atraso_6m, max_atraso_6m, utilizacion, cobertura_pago, saldo_promedio_6m, pago_promedio_6m`.
Del modelo: `prob_mora, banda_score`. De la segmentación: `segmento`.

`BUCKETS = ["Al día", "1-30", "31-60", "61-90", "90+"]` · `BANDAS = ["A", "B", "C", "D", "E"]` (A = menor riesgo).

## Puntos de atención de la revisión

1. **Saldo anterior cero o negativo:** `cobertura_pago` nunca es NaN ni infinito (vale 1.0 cuando `saldo_m2 <= 0`). Prueba en la Tarea 4.
2. **Clon recién bajado (Streamlit Cloud):** el archivo `.duckdb` no existe y se construye solo desde los Parquet. Prueba en la Tarea 8.
3. **CSV de Kaggle vs. CSV de UCI:** ambas variantes del nombre del objetivo cargan igual. Prueba en la Tarea 2.

---

### Tarea 1: Esqueleto del repo

**Archivos:**
- Crear: `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `src/cobranzas/__init__.py`, `src/cobranzas/constantes.py`, `tests/test_humo.py`

**Interfaces:**
- Produce: `cobranzas.constantes` con `BUCKETS`, `BANDAS`, `RUTA_RAIZ: Path`, `DIR_CRUDOS = RUTA_RAIZ/"data"/"raw"`, `DIR_PROCESADOS = RUTA_RAIZ/"data"/"processed"`, `ARCHIVO_CRUDO = DIR_CRUDOS/"default_credit_card_clients.csv"`.

- [ ] **Paso 1:** `git init` en `estrategia-cobranzas/`, rama `main`.
- [ ] **Paso 2:** `.gitignore` con: `__pycache__/`, `.venv/`, `.ipynb_checkpoints/`, `*.duckdb`, `*.duckdb.wal`, `.env`, `data/raw/*.zip`, `data/raw/*.xls`.
- [ ] **Paso 3:** prueba `test_constantes` que verifique `BUCKETS[0] == "Al día"`, `len(BANDAS) == 5` y `DIR_PROCESADOS.name == "processed"`.
- [ ] **Paso 4:** crear el entorno `python -m venv .venv` e instalar con `.venv\Scripts\pip install -r requirements-dev.txt`.
- [ ] **Paso 5:** `.venv\Scripts\python -m pytest -q` → 1 passed.
- [ ] **Paso 6:** commit `chore: estructura inicial del proyecto` (incluye `docs/`).

### Tarea 2: Obtención y carga de datos crudos

**Archivos:**
- Crear: `scripts/descargar_datos.py`, `src/cobranzas/limpieza.py` (solo `cargar_crudo`), `tests/conftest.py`, `tests/test_carga.py`
- Datos: `data/raw/default_credit_card_clients.csv`

**Interfaces:**
- Produce: `cargar_crudo(ruta: Path) -> pd.DataFrame`, que lee el CSV y renombra cualquiera de las dos variantes del objetivo a `default payment next month`.
- Produce (en conftest): fixture `crudo_mini` (6 filas en formato UCI, descritas en la Tarea 3) y fixture `crudo_sintetico` (2000 filas en formato UCI, semilla 0; `PAY_*` en [-2, 3], con la mora más probable cuanto mayor sea `PAY_0`: `p = sigmoid(-1.5 + 1.2*PAY_0)`).

- [ ] **Paso 1:** pruebas `test_cargar_variante_uci` y `test_cargar_variante_kaggle`: escriben `crudo_mini` a `tmp_path` con cada nombre del objetivo; `cargar_crudo` devuelve una columna `default payment next month` y 6 filas.
- [ ] **Paso 2:** ejecutar → FAIL (no existe `cargar_crudo`).
- [ ] **Paso 3:** implementar `cargar_crudo`.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** `scripts/descargar_datos.py` descarga `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip`, lo extrae en `data/raw/`, lee el `.xls` con `header=1` y guarda `ARCHIVO_CRUDO`. Alternativa manual: bajar `UCI_Credit_Card.csv` de Kaggle y guardarlo con el nombre de `ARCHIVO_CRUDO`.
- [ ] **Paso 6:** verificar: `cargar_crudo(ARCHIVO_CRUDO)` → 30 000 filas, tasa de mora ≈ 0.2212.
- [ ] **Paso 7:** commit `feat: descarga y carga de datos crudos` (incluye el CSV).

### Tarea 3: Limpieza

**Archivos:**
- Modificar: `src/cobranzas/limpieza.py` · Prueba: `tests/test_limpieza.py`

**Interfaces:**
- Consume: `cargar_crudo`, fixture `crudo_mini`.
- Produce: `limpiar(crudo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]`, que devuelve `(cartera, reporte)`. `reporte` tiene las columnas `regla, filas_afectadas, accion`.

`crudo_mini`: fila 1 `EDUCATION=0, MARRIAGE=0`; fila 2 `EDUCATION=5`; fila 3 `BILL_AMT1=-500`; fila 4 = duplicado del `ID` de la fila 1; fila 5 `AGE=150`; fila 6 normal.

Reglas, en este orden: `duplicados` (elimina) → `rango_invalido` (edad fuera de 18–100 o `LIMIT_BAL <= 0`; elimina) → `educacion_no_documentada` ({0,4,5,6} → "otros") → `estado_civil_no_documentado` ({0,3} → "otros") → `saldo_a_favor` (algún `BILL_AMT* < 0` → `tiene_saldo_a_favor=True`, no elimina).
Decodificación: educación 1 "posgrado", 2 "universidad", 3 "secundaria"; estado civil 1 "casado", 2 "soltero"; sexo 1 "hombre", 2 "mujer".

- [ ] **Paso 1:** pruebas:
  - `test_limpiar_elimina_duplicados_y_rangos`: `len(cartera) == 4`.
  - `test_reporte_conteos`: `reporte.set_index("regla")["filas_afectadas"]` = {duplicados: 1, rango_invalido: 1, educacion_no_documentada: 2, estado_civil_no_documentado: 1, saldo_a_favor: 1}.
  - `test_columnas_contrato`: las columnas son exactamente las del contrato de la cartera limpia; `mora_siguiente_mes` es int en {0, 1}.
  - `test_educacion_decodificada`: el cliente de la fila 1 tiene `educacion == "otros"` y `estado_civil == "otros"`.
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar `limpiar`.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** commit `feat: reglas de limpieza con reporte`.

### Tarea 4: Variables de cobranzas y roll rates

**Archivos:**
- Crear: `src/cobranzas/variables.py` · Prueba: `tests/test_variables.py`

**Interfaces:**
- Consume: la cartera de `limpiar`.
- Produce:
  - `bucket_mora(estado: int) -> str`: ≤0 → "Al día", 1 → "1-30", 2 → "31-60", 3 → "61-90", ≥4 → "90+".
  - `agregar_variables(cartera: pd.DataFrame) -> pd.DataFrame` (copia con las 7 columnas del contrato). `bucket_actual = bucket_mora(estado_m1)`; `meses_atraso_6m` = cantidad de `estado_m* > 0`; `max_atraso_6m` = máximo de `estado_m*` acotado abajo en 0; `utilizacion = saldo_m1 / limite_credito`; `cobertura_pago = clip(pago_m1 / saldo_m2, 0, 1)`, y 1.0 si `saldo_m2 <= 0`; promedios de saldo y pago de 6 meses.
  - `matriz_roll_rates(cartera: pd.DataFrame) -> pd.DataFrame` en formato largo, con columnas `bucket_origen, bucket_destino, clientes, tasa`. Suma las 5 transiciones mensuales `estado_m{k+1} → estado_m{k}`; `tasa` se normaliza por `bucket_origen` (cada origen suma 1).

- [ ] **Paso 1:** pruebas:
  - `test_bucket_mora` con -2, -1, 0, 1, 2, 3, 4, 8 → los buckets esperados.
  - `test_cobertura_saldo_cero` (atención #1): `saldo_m2` ∈ {0, -100, 1000} con `pago_m1` ∈ {50, 0, 2500} → `[1.0, 1.0, 1.0]`, sin NaN.
  - `test_meses_atraso`: estados m1..m6 = [2, 1, 0, -1, 1, -2] → `meses_atraso_6m == 3`, `max_atraso_6m == 2`.
  - `test_roll_rates_suma_uno`: en `crudo_sintetico` limpiado, la suma de `tasa` por `bucket_origen` vale ≈1.0; además, una cartera de un solo cliente con m6..m1 = [0, 1, 2, 3, 4, 4] tiene la transición "1-30"→"31-60" con `clientes == 1`.
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar las tres funciones.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** commit `feat: variables de cobranzas y roll rates`.

### Tarea 5: Modelo predictivo

**Archivos:**
- Crear: `src/cobranzas/modelo.py` · Prueba: `tests/test_modelo.py`

**Interfaces:**
- Consume: la cartera con variables (Tarea 4).
- Produce:
  - `VARIABLES_MODELO: list[str]`: `limite_credito, edad, educacion, estado_m1..m6, saldo_m1..m6, pago_m1..m6`, las 6 numéricas agregadas y `tiene_saldo_a_favor` (sin `sexo`, `estado_civil` ni `id_cliente`).
  - `ks_estadistico(y: array, p: array) -> float` y `gini(auc: float) -> float` (`2*auc - 1`).
  - `asignar_banda(prob: pd.Series) -> pd.Series`: quintiles (`pd.qcut`, 5) → "A".."E", donde A corresponde a la menor probabilidad.
  - `@dataclass ResultadoModelo`: `metricas: dict[str, dict[str, float]]` (claves "logistica" y "lightgbm", cada una con "auc", "gini" y "ks", medidas en un test del 20 % estratificado con semilla 42), `modelo_elegido: str` (el de mayor AUC en test), `prob_oof: pd.Series` (mismo índice que la entrada, de un StratifiedKFold de 5 particiones con el modelo elegido), `deciles: pd.DataFrame` (`decil, clientes, tasa_mora, prob_media`, donde decil 1 = mayor riesgo) e `importancias: pd.DataFrame` (`variable, importancia`, descendente; LightGBM usa la media de |SHAP| vía `predict(..., pred_contrib=True)`, y la logística usa |coef| sobre variables estandarizadas).
  - `entrenar_y_evaluar(cartera: pd.DataFrame, semilla: int = 42) -> ResultadoModelo`. Preprocesamiento: one-hot de `educacion` y escalado estándar para la logística.

- [ ] **Paso 1:** pruebas:
  - `test_ks_separacion_perfecta`: `ks_estadistico([0,0,1,1], [0.1,0.2,0.8,0.9]) == 1.0`.
  - `test_gini`: `gini(0.75) == 0.5`.
  - `test_bandas_quintiles`: 1000 probabilidades uniformes → 200 por banda, y la media de prob en "A" < la de "E".
  - `test_entrenar_sintetico`: en `crudo_sintetico` → `metricas["lightgbm"]["auc"] > 0.7`; `prob_oof` tiene el mismo índice que la entrada, con valores en [0, 1]; `deciles` tiene 10 filas y la `tasa_mora` del decil 1 es mayor que la del decil 10; `"sexo"` no aparece en `importancias.variable`.
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** commit `feat: modelo de probabilidad de mora con OOF`.

### Tarea 6: Segmentación

**Archivos:**
- Crear: `src/cobranzas/segmentacion.py` · Prueba: `tests/test_segmentacion.py`

**Interfaces:**
- Consume: la cartera con `bucket_actual`, `banda_score` y `saldo_m1`.
- Produce:
  - `SEGMENTOS: list[str]` = ["Al día - bajo riesgo", "Al día - riesgo alto", "Temprana - saldo bajo", "Temprana - saldo alto", "Media - recuperable", "Media - riesgo alto", "Tardía"].
  - `umbral_saldo(cartera) -> float`: la mediana de `saldo_m1` entre los clientes con `saldo_m1 > 0`.
  - `asignar_segmento(bucket: str, banda: str, saldo: float, umbral: float) -> str`.
  - `segmentar(cartera: pd.DataFrame) -> pd.Series` (aplica la función de arriba).

Reglas de referencia: Al día + A–C → "Al día - bajo riesgo"; Al día + D–E → "Al día - riesgo alto"; 1-30 → Temprana, según saldo frente al umbral; 31-60/61-90 + A–C → "Media - recuperable"; 31-60/61-90 + D–E → "Media - riesgo alto"; 90+ → "Tardía". Si cambian las reglas, se actualizan las pruebas y `SEGMENTOS`.

- [ ] **Paso 1:** pruebas: `test_casos_segmento` con un caso por regla de referencia; `test_segmentar_sin_nulos` (en `crudo_sintetico` procesado, cada valor pertenece a `SEGMENTOS` y no hay nulos).
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar `umbral_saldo` y `segmentar` y `asignar_segmento`.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** commit `feat: segmentación por bucket, score y saldo`.

### Tarea 7: Playbook y simulador

**Archivos:**
- Crear: `src/cobranzas/estrategias.py` · Prueba: `tests/test_estrategias.py`

**Interfaces:**
- Consume: `SEGMENTOS` y una cartera con `segmento`, `saldo_m1` y `prob_mora`.
- Produce:
  - `PLAYBOOK: dict[str, dict[str, str]]`: una entrada por segmento con las claves `canal, momento, tono, oferta, prioridad`.
  - `SUPUESTOS_DEFAULT: dict[str, dict[str, float]]`: por segmento, `tasa_contacto, tasa_recupero, recupero_base, costo_por_cliente` (NT$).
  - `simular_impacto(cartera: pd.DataFrame, supuestos: dict = SUPUESTOS_DEFAULT) -> pd.DataFrame`, con una fila por segmento y las columnas `segmento, clientes, saldo_expuesto, saldo_en_riesgo, recupero_base, recupero_estrategia, costo, beneficio_neto`. Fórmulas: `saldo_expuesto = Σ max(saldo_m1, 0)`; `saldo_en_riesgo = Σ max(saldo_m1, 0)·prob_mora`; `recupero_estrategia = saldo_en_riesgo·tasa_contacto·tasa_recupero`; `recupero_base = saldo_en_riesgo·recupero_base`; `costo = clientes·costo_por_cliente`; `beneficio_neto = recupero_estrategia − recupero_base − costo`.

- [ ] **Paso 1:** pruebas: `test_playbook_completo` (las claves de `PLAYBOOK` y de `SUPUESTOS_DEFAULT` son iguales a `SEGMENTOS`); `test_simulador_a_mano`: 2 clientes del segmento "Tardía" con saldo 1000 y -200, prob 0.5 y 0.9, y supuestos {contacto 0.5, recupero 0.4, base 0.1, costo 10} → `saldo_expuesto 1000`, `saldo_en_riesgo 500`, `recupero_estrategia 100`, `recupero_base 50`, `costo 20`, `beneficio_neto 30`.
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar (el contenido del playbook sigue la sección 5.5 del diseño).
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** commit `feat: playbook por segmento y simulador de impacto`.

### Tarea 8: Pipeline y base DuckDB

**Archivos:**
- Crear: `src/cobranzas/pipeline.py`, `src/cobranzas/base_datos.py` · Prueba: `tests/test_pipeline.py`
- Datos generados (versionados): `data/processed/{cartera, roll_rates, deciles_score, importancia_variables, metricas_modelo, reporte_limpieza, playbook}.parquet`

**Interfaces:**
- Consume: todo lo de las Tareas 2 a 7.
- Produce:
  - `ejecutar(ruta_crudo: Path = ARCHIVO_CRUDO, dir_salida: Path = DIR_PROCESADOS) -> None`, que escribe los 7 Parquet. `metricas_modelo` va en formato largo (`modelo, metrica, valor`) más una fila `elegido`. Se corre con `python -m cobranzas.pipeline`.
  - `asegurar_base(dir_procesados: Path = DIR_PROCESADOS) -> Path`: si no existe `cobranzas.duckdb`, lo crea con una tabla por Parquet y la vista `v_resumen_segmentos` (`segmento, clientes, saldo_total, tasa_mora_real, prob_mora_media`).
  - `conectar(solo_lectura: bool = True) -> duckdb.DuckDBPyConnection` (llama primero a `asegurar_base`).

- [ ] **Paso 1:** pruebas: `test_pipeline_sintetico` (corre `ejecutar` sobre `crudo_sintetico` guardado en `tmp_path` y verifica que existan los 7 Parquet); `test_asegurar_base_desde_parquet` (atención #2: sin `.duckdb` → se crea, y `SELECT count(*) FROM cartera` = filas del Parquet); `test_conexion_solo_lectura` (un `CREATE TABLE x(a int)` lanza `duckdb.Error`).
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** ejecutar → PASS.
- [ ] **Paso 5:** correr el pipeline real: `.venv\Scripts\python -m cobranzas.pipeline` (con `PYTHONPATH=src`); verificar 30 000 filas en `cartera.parquet` y anotar el AUC, el Gini y el KS obtenidos.
- [ ] **Paso 6:** commit `feat: pipeline y base analítica` (incluye los Parquet).

### Tarea 9: Notebooks narrados

**Archivos:**
- Crear: `notebooks/01_limpieza.ipynb`, `02_eda.ipynb`, `03_modelo.ipynb`, `04_segmentacion.ipynb`, `05_estrategias.ipynb`

**Interfaces:**
- Consume: las funciones del paquete y los Parquet de `data/processed/`. La primera celda agrega `../src` a `sys.path`.

Contenido: 01 = reporte de limpieza explicado regla por regla. 02 = perfil de la cartera, buckets, roll rates (mapa de calor) y mora por variables demográficas. 03 = logística vs. LightGBM, KS, Gini, deciles, calibración e importancias; nota sobre por qué se excluyen `sexo` y `estado_civil`. 04 = segmentos (tamaño, saldo, mora) + K-Means complementario (k elegido por codo/silhouette sobre variables conductuales escaladas) comparado con los segmentos por reglas. 05 = playbook, simulador con supuestos default y conclusiones. Cada notebook cierra con 2 o 3 hallazgos en lenguaje de negocio.

- [ ] **Paso 1:** escribir los 5 notebooks.
- [ ] **Paso 2:** ejecutar y guardar las salidas: `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\*.ipynb`; termina sin errores.
- [ ] **Paso 3:** commit `docs: notebooks de análisis`.

### Tarea 10: App Streamlit

**Archivos:**
- Crear: `app/streamlit_app.py` (página Cartera), `app/pages/1_Segmentos.py`, `app/pages/2_Estrategias.py`, `app/pages/3_Modelo.py`, `app/datos.py`, `assets/.gitkeep`, `.streamlit/config.toml`
- Prueba: `tests/test_app.py`

**Interfaces:**
- Consume: los Parquet, `conectar`, `PLAYBOOK`, `SUPUESTOS_DEFAULT`, y `simular_impacto`.
- Produce: `app/datos.py` con `cargar_tablas() -> dict[str, pd.DataFrame]` (`st.cache_data`) y las funciones de estilo de los gráficos.

Contenido por página, según la sección 5.6 del diseño. En Estrategias, sliders por segmento para los supuestos, con la etiqueta "Supuesto".

- [ ] **Paso 1:** prueba `test_paginas_cargan`, parametrizada con los 4 archivos usando `streamlit.testing.v1.AppTest.from_file(...).run()` → `not at.exception`.
- [ ] **Paso 2:** ejecutar → FAIL.
- [ ] **Paso 3:** implementar las páginas.
- [ ] **Paso 4:** ejecutar → PASS; revisar a mano con `.venv\Scripts\streamlit run app\streamlit_app.py` y tomar capturas en `assets/`.
- [ ] **Paso 5:** commit `feat: app Streamlit de cobranzas`.

### Tarea 11: README y verificación final

**Archivos:**
- Crear: `README.md`, `LICENSE` (MIT para el código; los datos llevan su atribución CC BY 4.0 en el README)

Contenido del README: un párrafo en inglés; el problema de negocio; 3 a 5 hallazgos con cifras reales sacadas del pipeline; capturas; el link a la demo (se completa al desplegar); la arquitectura; cómo correrlo (venv, pipeline, pruebas, app); la atribución del dataset (Yeh, I. C. & Lien, C. H., 2009, UCI ML Repository); y las limitaciones (datos de 2005, supuestos del simulador).

- [ ] **Paso 1:** escribir el README con las cifras de la Tarea 8.
- [ ] **Paso 2:** `.venv\Scripts\python -m pytest -q` → todo pasa.
- [ ] **Paso 3:** commit `docs: README del proyecto`.
- [ ] **Paso 4 (manual):** crear el repo en GitHub, hacer push y desplegar en Streamlit Community Cloud.
