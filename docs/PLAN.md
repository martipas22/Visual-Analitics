# Plan de trabajo

El código ya construye el dataset, entrena los modelos, calcula SHAP y monta la app. Falta
ejecutarlo con los datos reales, revisar los resultados y hacer el Tableau, el informe y la
presentación.

## Qué hay que entregar

- Informe de 3 páginas en PDF con problema, dataset y EDA, preguntas, metodología y
  conclusiones. El esquema está en `reports/report_outline.md`.
- Un .zip que se pueda ejecutar tal cual, con `data/processed` y `models` dentro.
- Presentación online de 10 minutos. Al final preguntan sobre el temario, así que los dos
  tenemos que entender todo el proyecto.

## Fases

1. Descargar los datos en `data/raw`, instalar el entorno y ejecutar `python run_all.py`
   (pasos en el README).
2. Revisar el dataset con `notebooks/01_eda.ipynb`. Mirar si los números cuadran: jugadores
   por temporada, valores de jugadores que conozcamos. Apuntar qué dice cada gráfico.
3. Comparar los modelos en `notebooks/02_model_xai.ipynb`, con y sin el valor de la temporada
   anterior, y decidir qué versión va a la app. Si sobra tiempo, ajustar un poco el XGBoost.
4. Revisar los gráficos SHAP y elegir dos o tres jugadores conocidos para la presentación, al
   menos uno infravalorado y uno sobrevalorado.
5. Probar la app (`python -m streamlit run app/app.py`) y retocar textos, filtros y colores.
6. Hacer la story de Tableau con `data/processed/predictions.csv` (guía en `tableau/README.md`)
   y guardarla como `tableau/story.twbx`.
7. Escribir el informe, probar el .zip en un entorno limpio y ensayar la presentación.

## Reparto

Pau se encarga de las fases 1 a 4 (datos, modelo y SHAP) y Martí de la 5 y la 6 (Streamlit y
Tableau). En el informe, Pau escribe metodología y resultados, y Martí el dataset, el EDA y las
conclusiones. En la presentación, Pau explica el modelo y el XAI, y Martí el problema, el
Tableau y la demo de la app.

Martí puede empezar con Tableau y la app usando el `predictions.csv` de la primera ejecución,
sin esperar a que el modelo esté afinado.

## Para no pisarnos

- Si cambian las columnas de `predictions.csv`, se avisa antes: la app y Tableau leen ese archivo.
- Cada uno trabaja en su rama (`git checkout -b nombre`) y hace merge a `main` cuando funcione.
- Los CSV de `data/raw` no se suben a git (ya están en el `.gitignore`).

## Enlaces

- Dataset: https://www.kaggle.com/datasets/davidcariboo/player-scores
- Documentación del dataset: https://github.com/dcaribou/transfermarkt-datasets
- SHAP: https://shap.readthedocs.io
- Streamlit: https://docs.streamlit.io
- Tableau para estudiantes: https://www.tableau.com/academic/students
- Tableau Public: https://public.tableau.com
