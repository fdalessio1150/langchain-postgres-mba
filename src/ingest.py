import os
import time

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from search import get_embeddings

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")

# Insere os chunks em lotes pequenos para respeitar o limite de tokens/minuto
# dos planos gratuitos (ex.: Gemini free tier).
BATCH_SIZE = 20


def _add_with_retry(store, batch, max_retries=5, wait=60):
    """Insere um lote; se bater no rate limit (429), aguarda e tenta de novo."""
    for attempt in range(1, max_retries + 1):
        try:
            store.add_documents(batch)
            return
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "quota" in msg or "rate" in msg
            if is_rate_limit and attempt < max_retries:
                print(f"    rate limit atingido; aguardando {wait}s "
                      f"(tentativa {attempt}/{max_retries})...")
                time.sleep(wait)
                continue
            raise


def ingest_pdf(limit=None):
    print(f"  Iniciando leitura do PDF: {PDF_PATH}")
    # 1. Lê o PDF.
    docs = PyPDFLoader(PDF_PATH).load()

    # 2. Divide em chunks de 1000 caracteres com overlap de 150.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    # Sem limit (padrão) ingere o PDF inteiro; os testes passam um valor
    # pequeno para uma ingestão rápida.
    if limit is not None:
        chunks = chunks[:limit]

    # 3. Conecta no banco vetorial; pre_delete_collection=True recria a coleção,
    #    deixando a ingestão idempotente (sem duplicar dados ao reexecutar).
    store = PGVector(
        embeddings=get_embeddings(),
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
        pre_delete_collection=True,
    )

    # 4. Gera os embeddings e grava em lotes.
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        _add_with_retry(store, batch)
        print(f"  {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")

    print(f"Ingestão concluída: {len(chunks)} chunks armazenados.")


if __name__ == "__main__":
    ingest_pdf()
