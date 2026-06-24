# Sistema de Apoio à Decisão — Qualidade da Água

Módulo de produção do TCC que integra classificação XGBoost, explicabilidade SHAP, RAG sobre a Portaria GM/MS nº 888/2021 e geração de laudos HTML via Gemini Flash (Vertex AI).

---

## Estrutura

```
sistema_decisao_rag/
├── pipeline_principal.py      # Orquestrador principal (laudos + auditoria)
├── xai.py                     # Explicabilidade SHAP
├── gerarBD.py                 # Indexação da Portaria 888 no ChromaDB
├── db_chroma/                 # Banco vetorial (gerado localmente)
├── avaliacao_ragas/           # Pipeline de auditoria RAGAS
├── laudos_demonstracao/       # Laudos HTML de exemplo
└── recursos/                  # PDF da Portaria 888
```

O modelo XGBoost e o dataset de teste são consumidos diretamente de `treinamento_xgboost/outputs/` (sem cópias locais). Ambos derivam da base [Karim et al. (2025)](https://doi.org/10.6084/m9.figshare.27800394.v2), obtida no Figshare.

---

## Pré-requisitos

- Python 3.10+
- Conta Google Cloud com Vertex AI e Cloud Storage habilitados
- Arquivo de credenciais de conta de serviço (`seu_cracha.json`)
- Modelo treinado em `treinamento_xgboost/outputs/models/xgb_water_quality.json` (ver [README do modelo](../treinamento_xgboost/outputs/models/README.md))

---

## Configuração

### 1. Credenciais Google Cloud

```bash
copy credentials.example.json seu_cracha.json
# Edite seu_cracha.json com os dados da sua conta de serviço
```

> **Atenção:** `seu_cracha.json` está no `.gitignore` e **nunca** deve ser commitado.

### 2. Dependências

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
pip install -r avaliacao_ragas/requirements.txt
```

### 3. Banco vetorial (primeira execução)

```bash
python gerarBD.py
```

O script lê a Portaria 888 de `recursos/portaria_888.pdf` (ou do bucket GCS configurado) e popula `db_chroma/`.

> A pasta `db_chroma/` **não está no GitHub** — é recriada localmente por este script.

---

## Uso

```bash
python pipeline_principal.py
```

| Modo | Descrição |
|------|-----------|
| **1 — Laudo HTML** | Gera laudos de demonstração para classes Ruim, Marginal e Regular |
| **2 — Auditoria RAGAS** | Gera lote de laudos e executa métricas RAGAS (faithfulness, answer relevancy, context precision/recall) |

Resultados da auditoria são salvos em `avaliacao_ragas/resultados/`.

---

## Arquivo sensível (não versionar)

| Arquivo | Motivo |
|---------|--------|
| `seu_cracha.json` | Chave de conta de serviço Google Cloud |

---

## Variáveis de ambiente opcionais

Para `gerarBD.py`, é possível sobrescrever o bucket GCS:

```bash
set GCS_BUCKET=seu-bucket
set GCS_BLOB=portaria_888.pdf
```
