# TCC — Water Quality AI

Sistema híbrido de **classificação de qualidade da água** com XGBoost, explicabilidade (SHAP), RAG sobre a [Portaria GM/MS nº 888/2021](https://www.gov.br/saude) e geração automatizada de laudos técnicos via Google Cloud Vertex AI.

Trabalho de Conclusão de Curso (TCC) em Ciência da Computação.

---

## Estrutura do repositório

```
TCC-Water-Quality-AI/
├── docs/                    # Documentação e artigo
├── treinamento_xgboost/     # Pipeline de treino, modelo e dataset de teste
├── sistema_decisao_rag/     # Sistema de apoio à decisão (XGBoost + RAG + laudos)
└── resultados_publicados/   # Métricas, laudos e auditoria RAGAS consolidados
```

---

## Módulos

### `treinamento_xgboost/`

Pipeline reprodutível de classificação da potabilidade da água superficial com XGBoost, Optuna e prevenção de *data leakage*. Inclui notebook, relatórios e artefatos do modelo treinado.

→ Ver [treinamento_xgboost/README.md](treinamento_xgboost/README.md)

### `sistema_decisao_rag/`

Sistema integrado que combina:

- **XGBoost** — classificação em 4 classes (Ruim, Marginal, Regular, Boa)
- **SHAP** — explicabilidade local dos parâmetros críticos
- **RAG (ChromaDB)** — recuperação de trechos da Portaria 888/2021
- **Gemini Flash** — geração de laudos HTML técnicos
- **RAGAS** — auditoria automatizada da qualidade das respostas

→ Ver [sistema_decisao_rag/README.md](sistema_decisao_rag/README.md)

---

## Início rápido

> **Após clonar o repositório**, alguns artefatos precisam ser gerados ou baixados localmente (não estão no GitHub por limite de tamanho). Veja a seção [Arquivos fora do repositório](#arquivos-fora-do-repositório).

### 1. Treinamento do modelo

```bash
cd treinamento_xgboost

# Baixe Combined_dataset.csv conforme data/DATASET.md e coloque em data/

python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook notebooks/water_quality_pipeline.ipynb
```

O notebook gera `outputs/models/xgb_water_quality.json` (~600 MB, local apenas).

### 2. Sistema de decisão (RAG + laudos)

```bash
cd sistema_decisao_rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r avaliacao_ragas/requirements.txt

# Configure credenciais Google Cloud (ver README do módulo)
copy credentials.example.json seu_cracha.json

# Gere o banco vetorial (primeira execução)
python gerarBD.py

# Execute o pipeline principal (requer modelo treinado no passo 1)
python pipeline_principal.py
```

---

## Resultados publicados

| Pasta | Conteúdo |
|-------|----------|
| `resultados_publicados/metricas_modelo/` | Relatórios JSON/TXT, gráficos e curvas ROC |
| `resultados_publicados/exemplos_laudos/` | Laudos HTML de demonstração (Ruim, Marginal, Regular) |
| `resultados_publicados/auditoria_ragas/` | Resultados da avaliação RAGAS (CSV + HTML) |

---

## Base de dados

A base utilizada no treinamento e na inferência foi obtida do [Figshare](https://doi.org/10.6084/m9.figshare.27800394):

> Karim, Md. Rajaul; Syeed, Mahbubul; Rahman, Ashifur; Rabbani, Khondkar Ayaz; Fatema, Kaniz; Khan, Razib Hayat; et al. (2025). *A Comprehensive Surface Water Quality Monitoring Dataset (1940-2023): 2.82Million Record Resource for Empirical and ML-Based Research*. figshare. Dataset. [https://doi.org/10.6084/m9.figshare.27800394.v2](https://doi.org/10.6084/m9.figshare.27800394.v2)

Detalhes de download e colunas: [treinamento_xgboost/data/DATASET.md](treinamento_xgboost/data/DATASET.md)

---

## Arquivos fora do repositório

Estes arquivos **não são enviados ao GitHub** (`.gitignore`) por tamanho ou segurança. Você já tem backup local; após o clone, recrie-os assim:

| Arquivo / pasta | Tamanho aprox. | Como obter |
|-----------------|----------------|------------|
| `seu_cracha.json` | — | Copiar de `credentials.example.json` e preencher com credenciais GCP |
| `data/Combined_dataset.csv` | ~305 MB | Download no [Figshare](https://doi.org/10.6084/m9.figshare.27800394) — ver `DATASET.md` |
| `outputs/models/xgb_water_quality.json` | ~626 MB | Executar o notebook de treinamento |
| `outputs/models/xgb_water_quality.joblib` | ~332 MB | Executar o notebook de treinamento |
| `db_chroma/` | ~2 MB | Executar `python gerarBD.py` |
| `experiments/optuna/optuna_study.db` | ~300 KB | Gerado automaticamente pelo Optuna no notebook |

O `test_dataset.csv` (~15 MB) **está versionado** no repositório.

---

## Segurança e dados sensíveis

**Nunca versione credenciais.** O arquivo `seu_cracha.json` deve ser criado localmente a partir de `credentials.example.json`.

---

## Documentação

- Artigo completo: `docs/artigo/`

---

## Licença

Projeto acadêmico sob licença MIT. Ao reutilizar o código ou os resultados, cite o dataset original (Karim et al., 2025 — [DOI 10.6084/m9.figshare.27800394.v2](https://doi.org/10.6084/m9.figshare.27800394.v2)) e as referências metodológicas do TCC.

O modelo **não substitui** análises laboratoriais oficiais nem laudos de vigilância sanitária.
