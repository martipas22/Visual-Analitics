# Plan de trabajo

El código de partida ya está hecho: construye el dataset, entrena los modelos, calcula SHAP y
monta la app de Streamlit. Lo que queda es ejecutarlo con los datos reales, revisar los
resultados, hacer el Tableau, el informe y la presentación.

## Entregables (según las instrucciones)

- Informe de 3 páginas en PDF: problema, dataset con EDA, preguntas, metodología, conclusiones.
  Esquema en `reports/report_outline.md`.
- .zip con todo lo necesario para ejecutar el proyecto (incluido `data/processed` y `models`).
- Presentación online de 10 minutos. Después hacen un par de preguntas sobre el temario,
  así que los dos tenemos que entender todo el proyecto.

## Fases

1. **Datos.** Descargar el dataset de Kaggle en `data/raw` (ver `data/raw/README.md`),
   crear el entorno virtual e instalar `requirements.txt`. Ejecutar `python run_all.py`.
2. **Revisar el dataset.** Abrir `notebooks/01_eda.ipynb`, comprobar que los números tienen
   sentido (número de jugadores por temporada, valores de jugadores conocidos) y escribir las
   notas de cada gráfico.
3. **Modelo.** `notebooks/02_model_xai.ipynb`: comparar modelos con y sin el valor de la
   temporada anterior. Si hay tiempo, ajustar hiperparámetros del XGBoost con una búsqueda
   pequeña. Decidir qué versión va a la app.
4. **XAI.** Revisar los gráficos SHAP y elegir 2 o 3 jugadores conocidos para explicar en la
   presentación (uno infravalorado y uno sobrevalorado como mínimo).
5. **Streamlit.** Probar `streamlit run app/app.py` y ajustar textos, filtros y colores.
6. **Tableau.** Story de 5 puntos con `data/processed/predictions.csv` (guía en `tableau/README.md`).
   Guardar como `tableau/story.twbx`.
7. **Cierre.** Informe, README final, probar el .zip en un entorno limpio y ensayar los 10 minutos.

## Reparto propuesto

| Pau | Martí |
|---|---|
| Fases 1 a 4: datos, modelo y SHAP | Fases 5 y 6: Streamlit y Tableau |
| Metodología y resultados del informe | Dataset, EDA y conclusiones del informe |
| Presentación: modelo y XAI | Presentación: problema, Tableau y demo de la app |

Mientras no estén los datos reales, la parte de Martí puede avanzar con Tableau y la app
usando el `predictions.csv` de una primera ejecución.

## Normas para no pisarnos

- No cambiar los nombres de columnas de `predictions.csv` sin avisar: la app y Tableau leen ese archivo.
- Cada uno trabaja en su rama (`git checkout -b nombre`) y hace merge a `main` cuando funcione.
- Los CSV de `data/raw` no se suben a git (ya están en `.gitignore`).

## Enlaces

- Dataset: https://www.kaggle.com/datasets/davidcariboo/player-scores
- Documentación del dataset: https://github.com/dcaribou/transfermarkt-datasets
- SHAP: https://shap.readthedocs.io
- Streamlit: https://docs.streamlit.io
- Tableau para estudiantes: https://www.tableau.com/academic/students
- Tableau Public: https://public.tableau.com
