# Nowcasting El Salvador — paquete final noviembre 2026

Datos: mensuales hasta 2026M10 (nominales hasta 2026M6, porque el IPC/IPP llega
a junio), PIB publicado hasta 2026T2. 107 indicadores.
Evaluación 2020T1–2026T2 + nowcast en tiempo real de **2026T3**.

## Lo que falta: el DFM

```
python run_all.py
```

Corre el DFM (`run_dfm.R`, re-estimación anual) y al final regenera todas las
tablas con el DFM incluido: ranking de RMSE interanual, Model Confidence Set,
comparación con NowHub y SHAP. Resultados en `Evaluation/final_nov2026/`.

- Solo el DFM: `Rscript run_dfm.R` (o abrir en RStudio → Source).
- Re-estimación: edita `REESTIMATE` al inicio de `run_dfm.R`
  (`"annual"` por defecto, `"every"` = tesis, `"once"` = prueba rápida).
- Tarda varias horas: deja la PC prendida. No lo corras la noche del 7 de
  diciembre (actualización de Python del FMI).

## Otras opciones

| Comando | Qué hace |
|---|---|
| `python run_all.py --all` | Todo desde cero: ML (original y nueva), benchmarks, MIDAS, DFM, tablas |
| `python run_all.py --no-dfm` | Solo regenera las tablas con lo ya corrido |

## Contenido

| Carpeta / archivo | Qué es |
|---|---|
| `Data/data_tf.csv`, `Data/meta_data_v2.csv` | Insumo de los modelos (107 series) |
| `Data/full_123_series/` | Panel de 123 series (crudo + transformado) |
| `Data/deflator_map.csv` | Qué serie se deflacta con IPC, con IPP o ninguna |
| `Data/external_nowhub.csv` | Nowcasts y datos oficiales de IMF NowHub |
| `Models/results/ml_v2/`, `Models/results/midas/` | Predicciones ya calculadas |
| `Data/build_panel_from_raw.py`, `Data/mask_postgap.py` | Construcción de la base desde `MAIN-RAW` |

## Requisitos

- Python ≥ 3.11 (probado en 3.13.18, pandas 3.0.5, numpy 2.5.3):
  `pip install -r requirements.txt arch shap xgboost`
- R ≥ 4.3 con `tidyverse` (el script instala `nowcastDFM` desde GitHub si falta).
