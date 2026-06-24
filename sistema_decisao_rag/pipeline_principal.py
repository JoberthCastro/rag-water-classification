"""
Pipeline principal — Sistema de Apoio à Decisão em Qualidade da Água.

Integra XGBoost (classificação + SHAP), RAG sobre a Portaria GM/MS nº 888/2021
e geração de laudos HTML via Google Cloud Vertex AI (Gemini Flash).

Dados de inferência: subset de teste derivado do dataset Karim et al. (2025),
obtido em https://doi.org/10.6084/m9.figshare.27800394.v2
"""

import datetime
import json
import os
import re
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from langchain_chroma import Chroma
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from tqdm import tqdm

from avaliacao_ragas import avaliar_sistema
from xai import extrair_anomalia_local

# =========================================================
# CONFIGURAÇÃO
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
CREDENTIALS_PATH = BASE_DIR / "seu_cracha.json"
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(CREDENTIALS_PATH)

with open(CREDENTIALS_PATH, encoding="utf-8") as f:
    PROJECT_ID = json.load(f)["project_id"]

LOCATION = "us-central1"
DB_PATH = "db_chroma"
EMBEDDING_MODEL = "text-multilingual-embedding-002"
LLM_MODEL = "gemini-2.5-flash"
MODELO_XGB_PATH = REPO_ROOT / "treinamento_xgboost" / "outputs" / "models" / "xgb_water_quality.json"
DATASET_PADRAO = REPO_ROOT / "treinamento_xgboost" / "outputs" / "test_dataset" / "test_dataset.csv"
LAUDOS_HTML_DIR = "laudos_demonstracao"

SYSTEM_INSTRUCTION = """
Você é um Auditor Técnico de Qualidade da Água especialista na Portaria GM/MS nº 888/2021.
Você atua como camada de explicação de um sistema híbrido: o XGBoost classifica a qualidade da água
e o SHAP identifica os parâmetros que mais influenciaram essa decisão.

REGRAS DE OURO:
- Sempre parta da CLASSIFICAÇÃO PREDITA (XGBOOST) fornecida (Ruim, Marginal, Regular ou Boa) e explique
  se os dados laboratoriais e a norma justificam ou contradizem essa classificação.
- Os PARÂMETROS CRÍTICOS (SHAP) listados são os três fatores que mais pesaram na decisão do modelo.
  Analise cada um com seu valor medido e o impacto SHAP indicado, relacionando-os à Portaria 888.
- Se um parâmetro não estiver listado na tabela de VMPs da Portaria, não responda apenas 'não encontrei'.
  Analise se possui toxicidade notável ou se é parâmetro de controle operacional.
- Utilize conhecimento técnico sobre qualidade da água para complementar a interpretação,
  mas sempre cite a Portaria 888 como base legal.
- Se o dado estiver dentro dos padrões aceitáveis, declare 'Conforme'.
- Se o parâmetro for atípico ou não regulado, explique a natureza do parâmetro em vez de omitir a conclusão.
- Mantenha tom profissional, técnico e conclusivo. Ajude o técnico a decidir, não apenas cite a lei.
- Na Conclusão Técnica, declare explicitamente se o alarme do XGBoost é falso positivo ou se a
  classificação preditiva é coerente com os parâmetros SHAP e com a conformidade normativa.
- Quando o ID da Amostra for fornecido, cite-o na referência do laudo (ex.: "Amostra #123").
  Nunca use placeholders genéricos como "[ID da Amostra, se aplicável]".
- Os percentuais de influência SHAP indicam a contribuição relativa de cada parâmetro na
  decisão do XGBoost (somam 100%). Não confunda peso % com concentração medida (mg/L).
- Use SOMENTE a data de emissão fornecida no prompt. Nunca escreva placeholders como
  "[Inserir Data Atual]", "[Data]" ou textos entre colchetes para campos não preenchidos.
- As classes Ruim, Marginal e Regular são auditáveis, a classe Boa não é auditável.
- As classes são de escala do pior para o melhor começando com Ruim e terminando com Regular -> (Ruim, Marginal, Regular)
"""

# Modelo treinado com 4 classes (0–3) após SMOTE. "Excelente" foi removido do treino.
# Ordem: 0 = pior qualidade → 3 = melhor qualidade (Boa).
MAPEAMENTO_CLASSES: dict[int, str] = {
    0: "Ruim",
    1: "Marginal",
    2: "Regular",
    3: "Boa",
}

CLASSES_AUDITAVEIS = {0, 1, 2}  # Ruim, Marginal, Regular — exclui Boa

DICIONARIO_TRADUCAO: dict[str, str] = {
    "Biochemical Oxygen Demand": "Demanda Bioquímica de Oxigênio (DBO)",
    "Ammonia": "Nitrogênio Amoniacal",
    "Orthophosphate": "Fósforo Total",
    "Fecal Coliforms": "Coliformes Termotolerantes / Escherichia coli",
    "Dissolved Oxygen": "Oxigênio Dissolvido (OD)",
}

SEVERIDADE_CLASSES: dict[str, dict[str, Any]] = {
    "RUIM":     {"cor": "#dc2626", "bg": "#fef2f2", "border": "#f87171", "rotulo": "CRÍTICO (RUIM)",      "ordem": 0},
    "MARGINAL": {"cor": "#ea580c", "bg": "#fff7ed", "border": "#fdba74", "rotulo": "ATENÇÃO (MARGINAL)",  "ordem": 1},
    "REGULAR":  {"cor": "#ca8a04", "bg": "#fefce8", "border": "#fde047", "rotulo": "MONITORAR (REGULAR)", "ordem": 2},
}
SEVERIDADE_PADRAO = {"cor": "#475569", "bg": "#f8fafc", "border": "#cbd5e1", "rotulo": "INDEFINIDO", "ordem": 4}


# =========================================================
# FORMATAÇÃO DE LAUDO HTML
# =========================================================

def data_emissao_laudo() -> str:
    return datetime.datetime.now().strftime("%d/%m/%Y %H:%M")


def tratar_texto_laudo(texto: str) -> str:
    """Converte Markdown em HTML com parágrafos e destaque de termos normativos."""
    if not texto:
        return ""

    texto = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", texto)
    texto = re.sub(r"\*(.*?)\*", r"<strong>\1</strong>", texto)
    texto = re.sub(r"(?m)^###?\s+(.*)$", r"<strong>\1</strong>", texto)

    termos_lei = r"(Portaria GM/MS nº 888(?:/2021)?|Portaria 888|Art\. \d+º?(?:, § \d+º)?|Anexo \d+|VMPs?)"
    texto = re.sub(termos_lei, r'<span class="lei-text">\1</span>', texto)

    texto = re.sub(r"\[(?:Inserir [^\]]+|ID da Amostra[^\]]*|Data[^\]]*)\]", "", texto, flags=re.IGNORECASE)

    linhas = [linha.strip() for linha in texto.split("\n") if linha.strip()]
    return "\n".join(f"<p>{linha}</p>" for linha in linhas)


def severidade_da_classe(predicao: str) -> dict:
    return SEVERIDADE_CLASSES.get(predicao.upper(), SEVERIDADE_PADRAO)


def calcular_porcentagens_shap(top3_features: list[dict]) -> list[float]:
    """Normaliza impactos SHAP absolutos para barras visuais (soma = 100%)."""
    abs_impacts = [abs(f["impacto"]) for f in top3_features]
    total = sum(abs_impacts) or 1.0
    return [v / total * 100 for v in abs_impacts]


def formatar_parametros_shap(top3_features: list[dict]) -> str:
    """Formata parâmetros SHAP com valor medido, impacto bruto e peso relativo (%)."""
    porcentagens = calcular_porcentagens_shap(top3_features)
    linhas = []
    for feat, peso in zip(top3_features, porcentagens):
        nome = DICIONARIO_TRADUCAO.get(feat["feature"], feat["feature"])
        linhas.append(
            f"- {nome}: valor medido = {feat['valor_medido']}; "
            f"impacto SHAP = {feat['impacto']:+.4f}; "
            f"peso na decisão = {peso:.1f}%"
        )
    return "\n".join(linhas)


def montar_html_laudo(laudo: dict, indice: int | None = None) -> str:
    """Monta o HTML profissional do laudo a partir dos dados reais da inferência."""
    amostra_id = laudo.get("amostra_id") or indice or 1
    predicao_xgb = laudo.get("prediction", "Desconhecida")
    sev = severidade_da_classe(predicao_xgb)

    resposta_html = tratar_texto_laudo(laudo.get("answer", ""))

    contextos = laudo.get("contexts", [])
    contexto_formatado = "\n\n".join(contextos) if contextos else "Nenhuma evidência normativa recuperada."
    contexto_html = tratar_texto_laudo(contexto_formatado)

    top3_features = laudo.get("top3_features", [])
    porcentagens = calcular_porcentagens_shap(top3_features)

    html_parametros = "".join(
        f'''<div class="shap-item">
            <span class="shap-valor">
                {DICIONARIO_TRADUCAO.get(f["feature"], f["feature"])}<br>
                <small style="color: var(--text-muted); font-weight: 500;">{f["valor_medido"]}</small>
            </span>
            <div class="shap-bar-track">
                <div class="shap-bar-fill" style="width:{min(peso, 100):.1f}%; background-color: {sev['cor']};"></div>
            </div>
            <span class="shap-percent" style="color: {sev['cor']};" title="Impacto SHAP: {f['impacto']:+.4f}">{peso:.1f}%</span>
        </div>'''
        for f, peso in zip(top3_features, porcentagens)
    )

    data_atual = laudo.get("data_emissao") or data_emissao_laudo()

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Laudo Técnico — Amostra #{amostra_id}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {{
    --primary: #0f172a;
    --text-main: #334155;
    --text-muted: #64748b;
    --bg-page: #f1f5f9;
    --bg-card: #ffffff;
    --border: #e2e8f0;
    --sev-color: {sev['cor']};
    --sev-bg: {sev['bg']};
    --sev-border: {sev['border']};
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Inter', sans-serif; background: var(--bg-page); color: var(--text-main); padding: 40px 20px; line-height: 1.6; }}
.container {{ max-width: 900px; margin: 0 auto; display: flex; flex-direction: column; gap: 24px; }}
.header-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 32px; display: flex; justify-content: space-between; align-items: flex-start; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); border-top: 6px solid var(--primary); }}
.header-text h1 {{ font-size: 20px; font-weight: 700; color: var(--primary); margin-bottom: 8px; }}
.header-text p {{ font-size: 13px; color: var(--text-muted); font-weight: 500; }}
.severity-badge {{ background: var(--sev-bg); color: var(--sev-color); border: 1px solid var(--sev-border); padding: 8px 16px; border-radius: 6px; font-size: 12px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; display: flex; align-items: center; gap: 8px; }}
.section-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 32px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02); }}
.section-title {{ font-size: 15px; font-weight: 700; color: var(--primary); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 24px; display: flex; align-items: center; gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }}
.xgb-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 24px; padding: 16px; background: #f8fafc; border-radius: 8px; border-left: 4px solid var(--sev-color); }}
.xgb-header .label {{ font-size: 14px; color: var(--text-muted); font-weight: 500; }}
.xgb-header .value {{ font-size: 18px; font-weight: 700; color: var(--sev-color); }}
.shap-container {{ display: flex; flex-direction: column; gap: 16px; }}
.shap-item {{ display: grid; grid-template-columns: 140px 1fr 60px; align-items: center; gap: 16px; }}
.shap-valor {{ font-size: 13px; font-weight: 600; color: var(--text-main); text-align: right; }}
.shap-percent {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700; }}
.shap-bar-track {{ height: 8px; background: #f1f5f9; border-radius: 4px; overflow: hidden; }}
.shap-bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.5s ease; }}
.laudo-text {{ font-size: 14px; color: #1e293b; text-align: justify; }}
.laudo-text p {{ margin-bottom: 1.25em; line-height: 1.7; }}
.laudo-text p:last-child {{ margin-bottom: 0; }}
.laudo-text strong {{ color: var(--primary); font-weight: 700; }}
.lei-text {{ font-weight: 600; color: #0369a1; background: #e0f2fe; padding: 2px 6px; border-radius: 4px; font-size: 0.95em; }}
.context-box {{ background: #1e293b; color: #e2e8f0; padding: 24px; font-size: 13px; max-height: 300px; overflow-y: auto; font-family: 'JetBrains Mono', 'Courier New', monospace; line-height: 1.6; border-radius: 8px; border-left: 4px solid #475569; }}
.context-box p {{ margin-bottom: 12px; }}
.footer-note {{ text-align: center; font-size: 12px; color: var(--text-muted); padding: 24px 0; }}
@media print {{
    body {{ background: #fff; padding: 0; }}
    .container {{ gap: 16px; max-width: 100%; }}
    .header-card, .section-card {{ box-shadow: none; border: 1px solid #ddd; padding: 20px; page-break-inside: avoid; }}
    .context-box {{ max-height: none; background: #f8fafc; color: #334155; border: 1px solid #cbd5e1; }}
}}
</style>
</head>
<body>
<div class="container">
    <div class="header-card">
        <div class="header-text">
            <h1>Sistema de Apoio à Decisão — Qualidade da Água</h1>
            <p>Laudo de Auditoria Assistida por IA • Amostra #{amostra_id} • Emitido em {data_atual}</p>
        </div>
        <div class="severity-badge">{sev['rotulo']}</div>
    </div>

    <div class="section-card">
        <h2 class="section-title">1. Inferência Preditiva (XGBoost + SHAP)</h2>
        <div class="xgb-header">
            <span class="label">Classificação do Modelo:</span>
            <span class="value">{predicao_xgb.upper()}</span>
        </div>
        <p style="font-size: 13px; color: var(--text-muted); font-weight: 600; margin-bottom: 16px; text-transform: uppercase;">Peso Relativo na Decisão do Modelo (|SHAP| normalizado)</p>
        <div class="shap-container">
            {html_parametros if html_parametros else '<div style="color: var(--text-muted); font-size: 14px;">Nenhum parâmetro identificado pelo SHAP.</div>'}
        </div>
    </div>

    <div class="section-card">
        <h2 class="section-title">2. Parecer Técnico Gerado (RAG)</h2>
        <div class="laudo-text">{resposta_html}</div>
    </div>

    <div class="section-card">
        <h2 class="section-title">3. Evidências Normativas Recuperadas</h2>
        <div class="context-box">{contexto_html}</div>
    </div>

    <div class="footer-note">
        Documento gerado automaticamente pelo Sistema de Apoio à Decisão — TCC 2026.<br>
        Não substitui a avaliação final e assinatura de um responsável técnico.
    </div>
</div>
</body>
</html>
"""


# =========================================================
# INFRAESTRUTURA
# =========================================================

def criar_embeddings() -> VertexAIEmbeddings:
    return VertexAIEmbeddings(
        model_name=EMBEDDING_MODEL,
        project=PROJECT_ID,
        location=LOCATION,
    )


def criar_llm() -> ChatVertexAI:
    return ChatVertexAI(
        model_name=LLM_MODEL,
        temperature=0.0,
        project=PROJECT_ID,
        location=LOCATION,
        system_instruction=SYSTEM_INSTRUCTION,
    )


def carregar_modelo_xgboost() -> xgb.XGBClassifier:
    modelo = xgb.XGBClassifier()
    modelo.load_model(str(MODELO_XGB_PATH))
    return modelo


def carregar_banco_vetorial(embeddings: VertexAIEmbeddings) -> Chroma:
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)


def preparar_dados(dataset_path: str) -> tuple[pd.DataFrame, list[str]]:
    df_teste = pd.read_csv(dataset_path)
    df_limpo = df_teste.drop(
        columns=["Country", "Area", "Waterbody Type", "Date", "CCME_Values", "CCME_WQI", "water_quality_class"],
        errors="ignore",
    )
    return df_limpo, df_limpo.columns.tolist()


def filtrar_amostras_para_auditoria(df: pd.DataFrame, modelo: xgb.XGBClassifier) -> pd.DataFrame:
    """Mantém apenas amostras Ruim, Marginal ou Regular (exclui Boa)."""
    predicoes = modelo.predict(df.values)
    mascara = pd.Series(predicoes, index=df.index).isin(CLASSES_AUDITAVEIS)
    return df.loc[mascara]


def selecionar_amostra_demo(
    df_auditavel: pd.DataFrame,
    modelo: xgb.XGBClassifier,
    classe_alvo: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Seleciona uma amostra da classe indicada (Ruim, Marginal ou Regular)."""
    predicoes = modelo.predict(df_auditavel.values)
    candidatos = df_auditavel.loc[predicoes == classe_alvo]
    if candidatos.empty:
        nome = MAPEAMENTO_CLASSES.get(classe_alvo, str(classe_alvo))
        raise ValueError(f"Nenhuma amostra da classe '{nome}' encontrada no dataset.")
    return candidatos.sample(1, random_state=random_state)


# =========================================================
# LÓGICA DE AUDITORIA E RECUPERAÇÃO (RAG)
# =========================================================

def _is_transient_genai_error(err: Exception) -> bool:
    """Erros temporários do Vertex AI (quota/indisponibilidade)."""
    msg = str(err)
    return (
        ("503" in msg and "UNAVAILABLE" in msg)
        or ("429" in msg and "RESOURCE_EXHAUSTED" in msg)
        or ("500" in msg and "INTERNAL" in msg)
    )


def retriever_invoke_com_retry(retriever, query: str, max_tentativas: int = 6):
    """Retry para falhas transitórias (503/429) ao embutir/query no RAG."""
    import time

    for tentativa in range(1, max_tentativas + 1):
        try:
            return retriever.invoke(query)
        except Exception as e:
            if not _is_transient_genai_error(e) or tentativa == max_tentativas:
                raise
            espera = 2 ** tentativa  # 2, 4, 8, 16, 32...
            print(
                f"  !! Falha transitória no RAG (tentativa {tentativa}/{max_tentativas}): {e}\n"
                f"     Aguardando {espera}s e tentando novamente..."
            )
            time.sleep(espera)


def gerar_laudos_unitario(
    amostra_bruta: pd.DataFrame,
    modelo: xgb.XGBClassifier,
    nomes_features: list[str],
    banco: Chroma,
    llm: ChatVertexAI,
    amostra_id: int | None = None,
    banco_gabaritos: dict | None = None,
) -> dict[str, Any]:
    resultado_xai = extrair_anomalia_local(
        modelo=modelo,
        amostra_escalonada=amostra_bruta.values,
        amostra_bruta=amostra_bruta,
        nomes_features=nomes_features,
        mapeamento_classes=MAPEAMENTO_CLASSES,
    )

    documentos_recuperados: dict[str, str] = {}
    k_por_variavel = 5
    retriever = banco.as_retriever(search_kwargs={"k": k_por_variavel})

    for item in resultado_xai.top3_features:
        termo_busca = DICIONARIO_TRADUCAO.get(item.feature, item.feature)
        query = (
            f"Valores Máximos Permitidos (VMP) e limites de potabilidade "
            f"para {termo_busca} na Portaria 888."
        )
        for doc in retriever_invoke_com_retry(retriever, query):
            documentos_recuperados[doc.page_content] = doc.page_content

    conteudos_unicos = list(documentos_recuperados.values())
    contexto = "\n\n".join(conteudos_unicos)

    top3_dicts = [asdict(f) for f in resultado_xai.top3_features]
    input_data = formatar_parametros_shap(top3_dicts)

    predicao_numerica = int(modelo.predict(amostra_bruta.values)[0])
    prediction = MAPEAMENTO_CLASSES.get(predicao_numerica, "Desconhecida")

    bloco_id = f"ID da Amostra: {amostra_id}\n" if amostra_id is not None else ""
    data_emissao = data_emissao_laudo()

    prompt = f"""Gere o laudo técnico integrando as três camadas do sistema:

Data de emissão: {data_emissao}
{bloco_id}1) Classificação XGBoost: {prediction}
2) Parâmetros críticos (SHAP — maiores influências na decisão do modelo):
{input_data}
3) Contexto normativo recuperado (RAG — Portaria 888):

{contexto}

ESTRUTURA DO LAUDO (300 a 500 palavras):
1. Classificação Geral da Água (cite a predição XGBoost, o ID da amostra e a data de emissão acima)
2. Parâmetros Críticos Identificados (explique o papel de cada fator SHAP)
3. Conformidade Normativa (cruze SHAP com VMPs do contexto recuperado)
4. Conclusão Técnica (alarme falso positivo ou classificação justificada?)

Use a data de emissão informada ({data_emissao}) se citar a data da análise. Não use placeholders.

Gere o laudo técnico:
"""

    answer = llm.invoke(prompt)
    texto_resposta = answer.content if hasattr(answer, "content") else str(answer)

    ground_truth = ""
    if banco_gabaritos and amostra_id is not None:
        gabaritos = [
            banco_gabaritos.get(str(amostra_id), {}).get(
                i.feature, f"[{i.feature} não catalogada]"
            )
            for i in resultado_xai.top3_features
        ]
        ground_truth = "\n\n".join(gabaritos)

    id_txt = f" (Amostra #{amostra_id})" if amostra_id is not None else ""
    pergunta_ragas = (
        f"Gere um laudo da qualidade da água{id_txt} focado nos seguintes parâmetros medidos: {input_data}. "
        f"A classificação predita pelo sistema foi '{prediction}'."
    )

    return {
        "question": pergunta_ragas,
        "contexts": conteudos_unicos,
        "answer": texto_resposta,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "amostra_id": amostra_id,
        "data_emissao": data_emissao,
        "top3_features": top3_dicts,
    }


# =========================================================
# MODO 1 — LAUDOS HTML (uma amostra por classe auditável)
# =========================================================

def gerar_laudo_html(dataset_path: str = DATASET_PADRAO) -> None:
    """Gera um laudo HTML para cada classe auditável: Ruim, Marginal e Regular (exclui Boa)."""
    modelo = carregar_modelo_xgboost()
    banco = carregar_banco_vetorial(criar_embeddings())
    llm = criar_llm()

    df_limpo, nomes_features = preparar_dados(dataset_path)
    df_auditavel = filtrar_amostras_para_auditoria(df_limpo, modelo)

    if df_auditavel.empty:
        print("\nNenhuma amostra Ruim, Marginal ou Regular encontrada no dataset.")
        return

    dir_saida = Path(LAUDOS_HTML_DIR)
    dir_saida.mkdir(exist_ok=True)

    caminhos_gerados: list[Path] = []

    print("\nGerando laudos para Ruim, Marginal e Regular (Boa excluída)...")

    for classe_id in sorted(CLASSES_AUDITAVEIS):
        nome_classe = MAPEAMENTO_CLASSES[classe_id]

        try:
            amostra = selecionar_amostra_demo(df_auditavel, modelo, classe_alvo=classe_id)
        except ValueError as e:
            print(f"  ! {e}")
            continue

        amostra_id = int(amostra.index[0]) + 1
        print(f"\n  → Classe {nome_classe} | Amostra #{amostra_id} — processando SHAP e RAG...")

        try:
            resultado = gerar_laudos_unitario(
                amostra, modelo, nomes_features, banco, llm, amostra_id=amostra_id
            )
        except Exception as e:
            print(f"  ! Erro ao gerar laudo da classe {nome_classe} (Amostra #{amostra_id}): {e}")
            continue

        caminho_html = dir_saida / f"laudo_{nome_classe.lower()}.html"
        caminho_html.write_text(montar_html_laudo(resultado), encoding="utf-8")
        caminhos_gerados.append(caminho_html.resolve())
        print(f"     Salvo: {caminho_html.resolve()}")

    if not caminhos_gerados:
        print("\nNenhum laudo foi gerado.")
        return

    print(f"\nSucesso! {len(caminhos_gerados)} laudo(s) gerado(s) em '{dir_saida.resolve()}':")
    for caminho in caminhos_gerados:
        print(f"  • {caminho}")

    for caminho in caminhos_gerados:
        webbrowser.open(f"file://{caminho}")


# =========================================================
# MODO 2 — AVALIAÇÃO EM LOTE (RAGAS)
# =========================================================

def gerar_lote_para_auditoria(
    dataset_path: str = DATASET_PADRAO,
    output_path: str = "avaliacao_ragas/amostra_laudos.json",
    n_amostras: int = 5,
) -> None:
    modelo = carregar_modelo_xgboost()
    banco = carregar_banco_vetorial(criar_embeddings())
    llm = criar_llm()

    banco_gabaritos: dict = {}
    if os.path.exists("banco_gabaritos.json"):
        with open("banco_gabaritos.json", encoding="utf-8") as f:
            banco_gabaritos = json.load(f)

    df_limpo, nomes_features = preparar_dados(dataset_path)
    df_auditavel = filtrar_amostras_para_auditoria(df_limpo, modelo)

    if df_auditavel.empty:
        print("\nNenhuma amostra Ruim, Marginal ou Regular encontrada no dataset.")
        return

    n = min(n_amostras, len(df_auditavel))
    amostras = df_auditavel.sample(n=n, random_state=42)
    print(f"\nGerando laudos para {n} amostra(s) auditável(is) (Boa excluída).")

    resultados = []
    for indice_real, row in tqdm(amostras.iterrows(), total=n, desc="Gerando Laudos"):
        try:
            res = gerar_laudos_unitario(
                pd.DataFrame([row]),
                modelo,
                nomes_features,
                banco,
                llm,
                indice_real + 1,
                banco_gabaritos,
            )
            resultados.append(res)
        except Exception as e:
            print(f"Erro na amostra {indice_real}: {e}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)


# =========================================================
# EXECUÇÃO PRINCIPAL
# =========================================================

if __name__ == "__main__":
    print("=" * 50)
    print("SISTEMA DE SUPORTE À DECISÃO - QUALIDADE DA ÁGUA")
    print("=" * 50)

    modo = input("Selecione a operação (1 - Laudo HTML, 2 - Auditoria RAGAS): ").strip()

    if modo == "1":
        gerar_laudo_html()
    elif modo == "2":
        print("\nPasso 1/2: Gerando lote de laudos...")
        gerar_lote_para_auditoria()
        print("\nPasso 2/2: Inicializando avaliação RAGAS...")
        avaliar_sistema.main()
    else:
        print("Opção inválida.")
