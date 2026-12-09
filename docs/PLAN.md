# Plan de trabajo

Proyecto con tres componentes del curso: modelo de ML (XGBoost), explicabilidad (SHAP) y app
de Streamlit. Todo está hecho; queda ensayar la presentación.

## Entregables

- [x] Informe de 3 páginas en PDF (`reports/report.pdf`, fuente LaTeX en `reports/latex`).
- [x] Proyecto ejecutable en .zip, con `data/processed` y `models` dentro.
- [x] Presentación desde la app de Streamlit (pestaña **Project** + demo). Las diapositivas
  (`presentation/presentation.pptx`) quedan como plan B y llevan el canvas de la plantilla del curso.
- [ ] Ensayar la presentación y repasar el temario: al final hacen preguntas del curso.

## Reparto

Pau: datos, modelo y SHAP (`src/`, `notebooks/02_model_xai.ipynb`). Martí: EDA y app de
Streamlit (`notebooks/01_eda.ipynb`, `app/`). En el informe, Pau escribe metodología y
resultados, y Martí el dataset, el EDA y las conclusiones.

## Presentación (10 minutos)

Se presenta compartiendo la app (`python -m streamlit run app/app.py`, abrirla antes de empezar).

| Min. | Dónde | Qué | Quién |
|---|---|---|---|
| 0-1 | Project · 1 | Problema y las tres preguntas | Martí |
| 1-3 | Project · 2 | Datos, selección y EDA (figura) | Martí |
| 3-5 | Project · 3-4 | Cómo lo construimos, resultados, SHAP (figura) | Pau |
| 5-6 | How the model works | Tabla de métricas (CV y test) | Pau |
| 6-8 | Player lookup, Bargain finder | Demo: Lamine Yamal; edad 18-28 y 30 M€ | Martí |
| 8-10 | Project · 5 | Respuestas a Q1-Q3 y limitaciones | Pau |

Si la app falla, usar `presentation/presentation.pptx` (mismo orden y mismos números).

## Preguntas que pueden caer (repasar)

- Por qué el logaritmo del valor y por qué GroupKFold por jugador.
- Qué es un valor SHAP, qué significa E[f(X)] y cómo se lee un waterfall o un beeswarm.
- Diferencia entre importancia global (media de |SHAP|) y explicación local.
- MAE frente a R², y por qué el modelo se elige con validación cruzada y no con el test.
- Qué hace Random Forest frente a boosting (XGBoost).
