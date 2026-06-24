# Modelo treinado

Os artefatos `xgb_water_quality.json` (~626 MB) e `xgb_water_quality.joblib` (~332 MB) **não são versionados** no GitHub por excederem o limite de 100 MB por arquivo.

## Como gerar

1. Baixe `Combined_dataset.csv` em `data/` (ver [DATASET.md](../data/DATASET.md)).
2. Execute o notebook `notebooks/water_quality_pipeline.ipynb`.
3. Os arquivos serão salvos automaticamente nesta pasta.

O arquivo `best_hyperparameters.json` (hiperparâmetros do Optuna) **está versionado** como referência.
