import json
import os
import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_community import GCSFileLoader
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =========================================================
# CONFIGURAÇÃO — Google Cloud (Vertex AI + Cloud Storage)
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = BASE_DIR / "seu_cracha.json"
PDF_LOCAL = BASE_DIR / "recursos" / "portaria_888.pdf"

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(CREDENTIALS_PATH)

with open(CREDENTIALS_PATH, encoding="utf-8") as f:
    PROJECT_ID = json.load(f)["project_id"]

LOCATION = "us-central1"
DB_PATH = "db_chroma"
EMBEDDING_MODEL = "text-multilingual-embedding-002"

# Portaria 888 no bucket do Cloud Storage (API Cloud Storage)
GCS_BUCKET = os.environ.get("GCS_BUCKET", "tcc-qualidade-agua")
GCS_BLOB = os.environ.get(
    "GCS_BLOB",
    "PORTARIA GM_MS No 888- DE 4 DE MAIO DE 2021.pdf",
)

TAMANHO_LOTE = 10
PAUSA_ENTRE_LOTES = 3
MAX_TENTATIVAS = 6


def carregar_documentos_pdf() -> list:
    """Lê a Portaria 888 do bucket GCS; usa PDF local como fallback."""
    print(f"\n[1/4] Lendo PDF do bucket gs://{GCS_BUCKET}/{GCS_BLOB}")
    try:
        loader = GCSFileLoader(
            project_name=PROJECT_ID,
            bucket=GCS_BUCKET,
            blob=GCS_BLOB,
        )
        documentos = loader.load()
        print("       -> Arquivo carregado do Cloud Storage.")
        return documentos
    except Exception as e:
        print(f"       !! Falha no GCS: {e}")

    if not PDF_LOCAL.exists():
        raise FileNotFoundError(
            f"PDF não encontrado no bucket nem localmente em '{PDF_LOCAL}'."
        )

    print(f"       -> Usando cópia local: {PDF_LOCAL.name}")
    return PyPDFLoader(str(PDF_LOCAL)).load()


def adicionar_lote_com_retry(banco: Chroma, lote, indice_lote: int, total_lotes: int) -> None:
    for tentativa in range(1, MAX_TENTATIVAS + 1):
        try:
            banco.add_documents(lote)
            print(f"  -> Lote {indice_lote}/{total_lotes} salvo com sucesso...")
            return
        except Exception as e:
            if "429" not in str(e) or tentativa == MAX_TENTATIVAS:
                raise
            espera = PAUSA_ENTRE_LOTES * (2 ** (tentativa - 1))
            print(
                f"  !! Limite de quota atingido no lote {indice_lote}. "
                f"Tentativa {tentativa}/{MAX_TENTATIVAS}. Aguardando {espera}s..."
            )
            time.sleep(espera)


def main():
    print("=" * 50)
    print("CRIANDO BANCO VETORIAL — VERTEX AI + CLOUD STORAGE")
    print("=" * 50)

    try:
        documentos = carregar_documentos_pdf()
    except Exception as e:
        print(f"\nErro ao ler o PDF: {e}")
        return

    print(f"[2/4] Dividindo o texto ({len(documentos)} páginas lidas)...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    chunks = text_splitter.split_documents(documentos)
    print(f"       -> {len(chunks)} fragmentos gerados.")

    db_dir = BASE_DIR / DB_PATH
    if db_dir.exists():
        print(f"[3/4] Removendo banco antigo em '{DB_PATH}'...")
        shutil.rmtree(db_dir)

    print("[4/4] Gerando vetores matemáticos em lotes (Vertex AI Embedding)...")
    embeddings = VertexAIEmbeddings(
        model_name=EMBEDDING_MODEL,
        project=PROJECT_ID,
        location=LOCATION,
    )

    banco = Chroma(
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )

    tamanho_lote = TAMANHO_LOTE
    total_lotes = (len(chunks) + tamanho_lote - 1) // tamanho_lote
    for i in range(0, len(chunks), tamanho_lote):
        lote = chunks[i : i + tamanho_lote]
        adicionar_lote_com_retry(banco, lote, i // tamanho_lote + 1, total_lotes)
        time.sleep(PAUSA_ENTRE_LOTES)

    print(
        f"\nSUCESSO! Banco vetorial criado em '{DB_PATH}' "
        f"com {len(chunks)} fragmentos ({EMBEDDING_MODEL})."
    )


if __name__ == "__main__":
    main()
