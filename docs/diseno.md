# Diseño — Portafolio "Estrategia de Cobranzas"

Fecha: 2026-12-11 · Estado: aprobado

## 1. Intención y porqué

Proyecto de portafolio para postular a puestos de **Estratega de Cobranzas**.
Debe demostrar, de punta a punta, que el autor sabe hacer el trabajo del puesto:
tomar una cartera real y sucia, limpiarla, entender su riesgo, segmentarla, decidir
qué hacer con cada segmento, predecir quién va a caer en mora y comunicarlo con
claridad.

El público es un reclutador o jefe de cobranzas que abre el repositorio en GitHub
o un link a la app desplegada. **Éxito = en una demo de 5 minutos (o 2 minutos
leyendo el README) entiende el diagnóstico de la cartera, la estrategia propuesta y
cuánto vale aplicarla.**

## 2. Objetivos, no-objetivos, anti-objetivos

**Objetivos**
- Pipeline reproducible: limpieza → EDA → segmentación → modelo → estrategias.
- App Streamlit pública con dashboard de cartera, segmentos, estrategias y modelo.
- README que funcione como resumen ejecutivo (hallazgos, cifras clave, capturas, cómo correrlo).
- Lenguaje de negocio de cobranzas: buckets de mora, roll rates, saldo en riesgo, score, KS/Gini, playbook por segmento.

**No-objetivos**
- No es un sistema productivo (sin usuarios, sin autenticación, sin orquestación ni MLOps).
- No hay integración con canales reales (SMS, call center, etc.).
- Power BI queda fuera del alcance inicial (posible extra: exportar la tabla final).

**Anti-objetivos (sería un fracaso aunque funcione)**
- Presentar cifras inventadas como si fueran reales. Todo lo que sea supuesto
  (por ejemplo, tasas de recupero por estrategia) se etiqueta como **supuesto** y se puede ajustar.
- Un modelo con buen AUC pero sin traducción a decisiones de negocio.
- Notebooks con toda la lógica copiada y pegada que no se pueda reutilizar en la app.

## 3. Restricciones

- Python 3.10 (instalado en la máquina), Windows.
- Todo debe vivir en un repo de GitHub y desplegarse gratis en Streamlit Community Cloud.
- Sin servicios de pago: la demo pública no depende de APIs externas ni de credenciales.
- Datos públicos con licencia que permita redistribuirlos, citando la fuente.

## 4. Enfoques considerados

| Enfoque | Trade-off | Decisión |
|---|---|---|
| **A. Python + Streamlit + DuckDB** | Un solo repo, link público, historia coherente; estética "analítica" más que corporativa | **Elegido** |
| B. Python + Power BI | Herramienta pedida en vacantes, pero el .pbix es binario y no tiene link público | Descartado (posible extra) |
| C. FastAPI + React | Parece producto, pero el esfuerzo de ingeniería no suma al perfil de estratega | Descartado |

## 5. Decisiones del cómo

### 5.1 Datos (mi decisión)
- Dataset: **Default of Credit Card Clients** (UCI / Kaggle `uciml/default-of-credit-card-clients-dataset`),
  30 000 clientes de tarjeta de crédito en Taiwán, abr–sep 2005, moneda NT$.
- Se versiona el CSV crudo en `data/raw/` (≈3 MB, licencia CC BY 4.0 en UCI) con atribución en el README,
  para que el repo sea reproducible sin credenciales de Kaggle.
- Se conserva NT$ como moneda y se aclara en la app.

**Lectura de cobranzas del dataset** (fecha de corte = septiembre 2005):
- `PAY_0` (sep) … `PAY_6` (abr): estado de pago mensual. -2 = sin consumo, -1 = pagó total, 0 = pago mínimo/revolvente, 1..9 = meses de atraso.
- Bucket actual a partir de `PAY_0`: Al día (≤0), 1–30, 31–60, 61–90, 90+.
- Saldo = `BILL_AMT1`; pago último mes = `PAY_AMT1`; cobertura de pago = `PAY_AMT1 / BILL_AMT1`.
- Roll rates: matriz de transición entre buckets mes a mes (`PAY_k` → `PAY_{k-1}`).
- Objetivo del modelo: `default.payment.next.month` (mora en octubre 2005).

### 5.2 Limpieza
Reglas documentadas, una por problema, cada una con conteo de filas afectadas:
- Códigos no documentados: `EDUCATION` ∈ {0,5,6} → "otros/desconocido"; `MARRIAGE` = 0 → "desconocido".
- `PAY_*` = -2 y -1 → interpretación documentada arriba (no se tratan como error).
- Saldos negativos (`BILL_AMT* < 0`) = saldo a favor; se marcan con bandera, no se eliminan.
- Duplicados por ID, rangos imposibles (edad, límite), renombrado de columnas a español claro.
- Salida: `data/processed/cartera.parquet` + base `data/processed/cobranzas.duckdb`.

### 5.3 Segmentación (mi decisión)
- **Segmentación principal por reglas** (explicable, es la que se usa en operación):
  bucket de mora × banda de score de riesgo (A–E, del modelo) × saldo (alto/bajo según mediana o umbral).
  Se colapsa en ~6–8 segmentos con nombre de negocio (por ejemplo, "Preventivo bajo riesgo",
  "Temprana alto saldo", "Tardía recuperable", "Castigo probable").
- **Clustering conductual (K-Means)** como análisis complementario en el notebook, para validar
  o descubrir perfiles; no gobierna el playbook.

### 5.4 Modelo predictivo
- Baseline: regresión logística (estilo scorecard). Retador: LightGBM.
- Validación: train/test estratificado + validación cruzada; métricas **AUC, Gini, KS**, curva de
  calibración, tabla de deciles (tasa de mora por decil de score).
- Explicabilidad: coeficientes (logística) y SHAP (LightGBM).
- Salida: probabilidad de mora → banda de score A–E, persistida en la tabla de cartera.
- **Orden (mi decisión):** el modelo se construye *antes* de la segmentación, porque esta usa el score.
  Los notebooks quedan: 01_limpieza → 02_eda → 03_modelo → 04_segmentacion → 05_estrategias.
- **Sin fuga (mi decisión):** el score que se asigna a toda la cartera proviene de predicciones
  *out-of-fold* (validación cruzada), para no puntuar a un cliente con un modelo que ya lo vio en entrenamiento.

### 5.5 Estrategias
- **Playbook por segmento**: canal (SMS/email, llamada, visita/agencia externa), timing,
  tono, ofertas (refinanciamiento, quita, convenio de pago), prioridad.
- **Simulador de impacto** en la app: se ajustan los supuestos de tasa de contacto y de recupero
  por estrategia, y ve el saldo recuperado esperado vs. "sin estrategia". Todo etiquetado como supuesto.

### 5.6 Presentación
App Streamlit multipágina:
1. **Cartera**: KPIs (saldo total, % en mora, saldo en riesgo), distribución por bucket, roll rates.
2. **Segmentos**: tamaño, saldo y tasa de mora por segmento, perfil.
3. **Estrategias**: playbook + simulador.
4. **Modelo**: métricas, deciles, importancia de variables.

README = resumen ejecutivo con 3–5 hallazgos, capturas y link a la app.

### 5.7 Estructura del repo (mi decisión)
```
estrategia-cobranzas/
  data/raw/  data/processed/
  notebooks/ 01_limpieza 02_eda 03_modelo 04_segmentacion 05_estrategias
  src/cobranzas/ clean.py features.py segment.py model.py strategy.py db.py
  app/ streamlit_app.py  pages/
  tests/
  docs/
  requirements.txt  README.md  .gitignore
```
La lógica vive en `src/`; los notebooks la importan y narran. Pruebas con pytest para limpieza,
variables, modelo, segmentación, simulador y app.

### 5.8 Idioma (mi decisión)
Todo en español (código con nombres en español donde aporte claridad; README en español con un
párrafo breve en inglés al inicio para reclutadores internacionales).

## 6. Lo que queda al constructor
- Umbrales exactos de saldo y cortes de bandas de score.
- Hiperparámetros del modelo.
- Nombres finales de segmentos y contenido detallado del playbook.
- Diseño visual del dashboard (paleta, layout).

## 7. Acciones manuales del autor
- Crear el repo en GitHub y hacer push.
- Desplegar en Streamlit Community Cloud con su cuenta.
