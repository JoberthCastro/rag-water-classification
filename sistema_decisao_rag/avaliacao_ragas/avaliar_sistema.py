"""
Pipeline de auditoria automatizada para sistema RAG com métricas supervisionadas.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

# Bibliotecas oficiais
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from ragas import evaluate

# Importação direta (ESTRITAMENTE as 4 métricas para evitar custos excedentes)
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

# =========================================================
# CONFIGURAÇÃO
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(BASE_DIR / "seu_cracha.json")

with open(BASE_DIR / "seu_cracha.json", encoding="utf-8") as f:
    PROJECT_ID = json.load(f)["project_id"]
LOCATION = "us-central1"

ARQUIVO_AMOSTRA = BASE_DIR / "avaliacao_ragas" / "amostra_laudos.json"
ARQUIVO_RESULTADOS_CSV = BASE_DIR / "avaliacao_ragas" / "resultados" / "resultados_auditoria_ragas.csv"
ARQUIVO_RESULTADOS_HTML = BASE_DIR / "avaliacao_ragas" / "resultados" / "relatorio_auditoria.html"

# =========================================================
# FUNÇÕES DE APOIO
# =========================================================

def carregar_registros() -> list[dict[str, Any]]:
    with open(ARQUIVO_AMOSTRA, "r", encoding="utf-8") as f:
        return json.load(f)

def converter_para_dataset(registros: list[dict[str, Any]]) -> Dataset:
    return Dataset.from_dict({
        "question":     [r["question"] for r in registros],
        "answer":       [r["answer"] for r in registros],
        "contexts":     [r["contexts"] for r in registros],
        "ground_truth": [r["ground_truth"] for r in registros],
    })

def executar_avaliacao(dataset: Dataset) -> Any:
    # LLM Juiz: gemini-2.5-flash mantido
    llm = ChatVertexAI(
        model_name="gemini-2.5-flash", 
        temperature=0.0,
        project=PROJECT_ID,
        location=LOCATION
    )
    
    # EMBEDDING MULTILÍNGUE (Essencial para corrigir a Relevância da Resposta)
    embeddings = VertexAIEmbeddings(
        model_name="text-multilingual-embedding-002",
        project=PROJECT_ID,
        location=LOCATION
    )

    print("\n[CONFIGURANDO MÉTRICAS]")
    # Apenas as 4 métricas exigidas para o documento
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]

    print("[EXECUTANDO AVALIAÇÃO RAGAS]")
    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings
    )

def exportar_resultados(resultado: Any) -> pd.DataFrame:
    df = resultado.to_pandas()
    
    # Salvar CSV
    df.to_csv(ARQUIVO_RESULTADOS_CSV, index=False, encoding="utf-8-sig")
    
    # Salvar HTML
    html_content = f"""
    <html>
    <head>
        <title>Relatório de Auditoria RAGAS</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            h1 {{ color: #2c3e50; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #dddddd; text-align: left; padding: 8px; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h1>Relatório de Auditoria - Pipeline RAG + XGBoost</h1>
        {df.to_html(classes='table table-striped', index=False)}
    </body>
    </html>
    """
    with open(ARQUIVO_RESULTADOS_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    return df

# =========================================================
# MAIN
# =========================================================

def main():
    print("=" * 70)
    print("AUDITORIA RAGAS — PIPELINE RAG + XGBOOST")
    print("=" * 70)

    try:
        registros = carregar_registros()
        dataset = converter_para_dataset(registros)
        
        print(f"\n[1/3] Registros carregados: {len(registros)}")
        
        resultado = executar_avaliacao(dataset)
        df = exportar_resultados(resultado)
        
        print(f"\n[3/3] Resultados exportados para CSV e HTML em avaliacao_ragas/resultados/")
        
        print("\nResumo das métricas:")
        metricas = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        for metrica in metricas:
            if metrica in df.columns:
                print(f"  {metrica.replace('_', ' ').title()}: {df[metrica].mean():.4f}")
                
    except Exception as e:
        print(f"\nErro fatal: {e}")

if __name__ == "__main__":
    main()