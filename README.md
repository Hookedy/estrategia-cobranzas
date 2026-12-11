# Estrategia de Cobranzas · Segmentación, modelo predictivo y playbook

> **EN:** End-to-end collections strategy project on 30,000 credit card accounts: data cleaning,
> delinquency diagnostics (buckets, roll rates), a default-probability model (LightGBM, AUC 0.774 /
> KS 0.424), risk-and-stage segmentation, a per-segment collections playbook with an impact simulator,
> and a Streamlit dashboard.

**Demo:** _(link de Streamlit Cloud)_ · **Notebooks:** [`notebooks/`](notebooks) · **Diseño:** [`docs/diseno.md`](docs/diseno.md)

---

## El problema de negocio

Una cartera de tarjetas de crédito con **NT$ 1.537 MM de saldo** y **22 % de clientes que caen en mora
el mes siguiente**. La pregunta de un estratega de cobranzas no es solo *quién va a caer en mora*, sino
**a quién contactar, por qué canal, con qué oferta y cuánto vale la pena gastar en cada caso**.

## Hallazgos principales

| # | Hallazgo | Implicancia |
|---|---|---|
| 1 | **El 77 % de los clientes está al día, pero el 13,8 % de ellos cae en mora el mes siguiente.** | El mayor alcance de la cobranza está en la **prevención**, antes del vencimiento. |
| 2 | **La mora no se cura sola:** el 58 % de los clientes en 31-60 días sigue ahí al mes siguiente; el 65 % de los de 90+ no sale de 90+. | Hay que actuar en los primeros 30 días; después, el recupero cae fuerte. |
| 3 | **El score concentra el riesgo:** el 20 % de clientes más riesgoso reúne el **51 % de los futuros morosos** (LightGBM, AUC 0,774, Gini 0,548, KS 0,424). | Priorizar la gestión por score multiplica la productividad del equipo. |
| 4 | **"Al día - riesgo alto" (5.829 clientes, 25 % de mora)** es el segmento preventivo clave: el 30 % ya tiene historial de atrasos. | Contacto preventivo de bajo costo (SMS + IVR) antes de que exista la deuda. |
| 5 | **Gestionar intensivamente a los buenos pagadores destruye valor:** en "Al día - bajo riesgo" el beneficio neto simulado es negativo. | Solo recordatorios automáticos; reasignar el presupuesto a la mora media recuperable. |

![Diagnóstico de cartera](assets/cartera.jpg)

## Qué incluye

| Etapa | Dónde | Qué se hizo |
|---|---|---|
| **Limpieza** | [`01_limpieza`](notebooks/01_limpieza.ipynb) · `src/cobranzas/limpieza.py` | Reglas auditables con conteo por regla: códigos no documentados, saldos a favor (1.930 clientes, se excluyen de cobranza) e inconsistencias de origen documentadas. |
| **Diagnóstico** | [`02_eda`](notebooks/02_eda.ipynb) · `variables.py` | Buckets de mora, **roll rates**, saldo en mora, mora por utilización y límite. |
| **Modelo** | [`03_modelo`](notebooks/03_modelo.ipynb) · `modelo.py` | Logística (scorecard) vs. LightGBM; AUC/Gini/KS, deciles, calibración, SHAP. Score *out-of-fold* (sin fuga). `sexo` y `estado_civil` excluidos por ser atributos protegidos. |
| **Segmentación** | [`04_segmentacion`](notebooks/04_segmentacion.ipynb) · `segmentacion.py` | 7 segmentos por etapa de mora × score × saldo, con score reescalado dentro de la mora media; validados con K-Means conductual. |
| **Estrategias** | [`05_estrategias`](notebooks/05_estrategias.ipynb) · `estrategias.py` | Playbook por segmento (canal, momento, tono, oferta, prioridad) y simulador de recupero neto. |
| **Presentación** | `app/` | Dashboard Streamlit de 4 páginas con supuestos editables. |

### Segmentos y estrategia

| Segmento | Clientes | Mora real | Tratamiento |
|---|---:|---:|---|
| Al día - bajo riesgo | 17.353 | 10 % | Recordatorio automático; sin gestión activa |
| Al día - riesgo alto | 5.829 | 25 % | SMS + IVR preventivo, cambio de fecha de pago |
| Temprana - saldo bajo | 2.728 | 32 % | Autogestión por SMS/WhatsApp con link de pago |
| Temprana - saldo alto | 960 | 39 % | Agente, promesa de pago, convenio corto |
| Media - recuperable | 1.793 | 65 % | Agente senior, refinanciamiento con condonación de moratorios |
| Media - riesgo alto | 1.196 | 77 % | Llamada + carta formal, quita por pago único |
| Tardía | 141 | 63 % | Agencia externa / prejudicial; evaluar venta de cartera |

![Simulador de impacto](assets/simulador.jpg)

> Las tasas de contacto, recupero y costo del simulador son **supuestos ilustrativos**, no datos del
> dataset. En operación se calibran con históricos y pruebas champion/challenger.

## Arquitectura

```
data/raw/*.csv ─► limpieza ─► variables ─► modelo (OOF) ─► segmentación ─► estrategias
                                                                              │
                                                              data/processed/*.parquet
                                                                 │                 │
                                                          app Streamlit     base DuckDB (SQL)
```

- `src/cobranzas/`: lógica en funciones puras con **58 pruebas** (pytest).
- `data/processed/`: tablas Parquet versionadas; `base_datos.py` arma con ellas una base DuckDB de solo
  lectura para consultas SQL ad hoc.

![Modelo](assets/modelo.jpg)

## Cómo correrlo

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt

# (opcional) regenerar todo desde el CSV crudo
python scripts\descargar_datos.py          # solo si falta data/raw/
$env:PYTHONPATH = "src"; .venv\Scripts\python -m cobranzas.pipeline

# pruebas
.venv\Scripts\python -m pytest -q

# app
.venv\Scripts\streamlit run app\streamlit_app.py
```

## Datos y limitaciones

- **Fuente:** Yeh, I. C. & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive
  accuracy of probability of default of credit card clients.* UCI Machine Learning Repository,
  [dataset 350](https://archive.ics.uci.edu/dataset/350) — licencia CC BY 4.0. También disponible en Kaggle.
- Cartera de Taiwán de 2005: una foto de 6 meses, sin datos de contactabilidad ni de gestiones previas.
- El código de 1-30 días casi no aparece antes de septiembre en el dataset original; los roll rates desde
  "1-30" se interpretan con cautela.
- El impacto de las estrategias se basa en supuestos explícitos, no en resultados observados.

## Licencia

Código bajo licencia MIT (ver [`LICENSE`](LICENSE)). Los datos conservan su licencia original (CC BY 4.0).
