# Predicción de readmisión hospitalaria a < 30 días

Prueba técnica (MeLi): construir un modelo que prediga si un paciente diabético
será readmitido en el hospital en menos de 30 días.

## Datos

Dataset público *Diabetes 130-US hospitals for years 1999-2008* (UCI, ~101.766
encuentros, 71.518 pacientes distintos, 50 columnas).
El CSV **no se versiona** (`*.csv` está en `.gitignore`); se descarga con:

```bash
mkdir -p data && curl -L -o data/diabetes.zip \
  "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" \
  && python3 -m zipfile -e data/diabetes.zip data/
```

Variable objetivo: `readmitted == "<30"` (1) frente a `">30"`/`"NO"` (0).
Un mismo paciente (`patient_nbr`) puede tener varios encuentros.

## Estructura

```
Notebooks/
  EDA_QA.ipynb, EDA_FE.ipynb, Nuevo_EDA_FE.ipynb   EDA, calidad y feature engineering
  model.ipynb                                       modelos (LR, RF, SVM, XGBoost) y tuning
  test_training_and_prediction.ipynb                prueba de entrenamiento/predicción
  clases/                                           DiabetesDataProcessor / DiabetesInference (borrador)
  model_and_transforms/, encoders.pkl               artefactos serializados del modelo original
src/evaluate.py                                     evaluación sin fuga, por paciente (ver abajo)
Bitacora.md                                         notas de decisiones del EDA
```

Los notebooks originales usan un `train_test_split` aleatorio por encuentro, que
mezcla encuentros del mismo paciente entre train y test (fuga). `src/evaluate.py`
corrige esto.

## Cómo correr

```bash
nix develop -c uv sync                       # entorno reproducible (o: uv sync)
nix develop -c uv run python src/evaluate.py data/diabetic_data.csv
```

Reporta AUC-PR, AUC-ROC y recall, con línea base de prevalencia, con partición
por paciente (GroupShuffleSplit y GroupKFold sobre `patient_nbr`).

## Resultados (src/evaluate.py, XGBoost, 99.343 encuentros / 69.990 pacientes)

Se excluyen altas por fallecimiento/hospicio. Prevalencia (línea base de AUC-PR): 0,114.

| Partición | AUC-PR | AUC-ROC | recall@0.5 |
|---|---|---|---|
| Aleatoria por encuentro (con fuga; 6.798 pacientes en train y test) | 0,2021 | 0,6317 | 0,4892 |
| GroupShuffleSplit 80/20 por paciente | 0,1948 | 0,6273 | 0,4810 |
| GroupKFold(5) por paciente, media (std) | 0,1971 (0,0039) | 0,6311 (0,0052) | 0,4862 (0,0058) |

El AUC-PR sin fuga (~0,20) es ~1,7x la prevalencia: señal débil pero real. La fuga
inflaba levemente las métricas. El recall usa umbral 0,5 con `scale_pos_weight`;
no se ha ajustado el umbral.
