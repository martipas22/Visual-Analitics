# Plan de trabajo

Proyecto con tres componentes del curso: modelo de ML (XGBoost), explicabilidad (SHAP) y app
de Streamlit. Todo está hecho; queda ensayar la presentación.

## Entregables

- [x] Informe de 3 páginas en PDF (`reports/report.pdf`, fuente LaTeX en `reports/latex`).
- [x] Proyecto ejecutable en .zip, con `data/processed` y `models` dentro.
- [x] Diapositivas para la presentación online de 10 minutos (`presentation/presentation.pptx`).
- [ ] Ensayar la presentación y repasar el temario: al final hacen preguntas del curso.

## Reparto

Pau: datos, modelo y SHAP (`src/`, `notebooks/02_model_xai.ipynb`). Martí: EDA y app de
Streamlit (`notebooks/01_eda.ipynb`, `app/`). En el informe, Pau escribe metodología y
resultados, y Martí el dataset, el EDA y las conclusiones.

## Presentación (10 minutos)

| Min. | Diapositivas | Quién |
|---|---|---|
| 0-2 | Título, problema y preguntas, dataset | Martí |
| 2-4 | EDA | Martí |
| 4-7 | Modelo, validación y SHAP | Pau |
| 7-9 | Demo de la app (Lamine Yamal, Bargain finder) | Martí |
| 9-10 | Conclusiones y limitaciones | Pau |

## Preguntas que pueden caer (repasar)

- Por qué el logaritmo del valor y por qué GroupKFold por jugador.
- Qué es un valor SHAP, qué significa E[f(X)] y cómo se lee un waterfall o un beeswarm.
- Diferencia entre importancia global (media de |SHAP|) y explicación local.
- MAE frente a R², y por qué el modelo se elige con validación cruzada y no con el test.
- Qué hace Random Forest frente a boosting (XGBoost).
