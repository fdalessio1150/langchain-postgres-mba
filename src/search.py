import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_postgres import PGVector

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def get_embeddings():
    """Escolhe o provedor de embeddings conforme a API key preenchida no .env."""
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"))

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

    raise RuntimeError("Defina GOOGLE_API_KEY ou OPENAI_API_KEY no arquivo .env")


def get_llm():
    """Escolhe o LLM conforme a API key preenchida no .env."""
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-5-nano")

    raise RuntimeError("Defina GOOGLE_API_KEY ou OPENAI_API_KEY no arquivo .env")


def get_vector_store():
    """Conecta no PostgreSQL/pgVector usando o mesmo embedding da ingestão."""
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
    )


def search_prompt(question=None):
    """Monta a 'chain' de busca: recebe uma pergunta e devolve a resposta da LLM."""
    store = get_vector_store()
    llm = get_llm()
    prompt = PromptTemplate(
        input_variables=["contexto", "pergunta"],
        template=PROMPT_TEMPLATE,
    )

    def answer(pergunta):
        # 1. Vetoriza a pergunta e busca os 10 trechos mais relevantes.
        results = store.similarity_search_with_score(pergunta, k=10)
        # 2. Concatena o conteúdo dos resultados para formar o CONTEXTO.
        contexto = "\n\n".join(doc.page_content for doc, _score in results)
        # 3. Monta o prompt e chama a LLM.
        message = prompt.format(contexto=contexto, pergunta=pergunta)
        # 4. Retorna a resposta em texto.
        return llm.invoke(message).content.strip()

    # Se chamado com uma pergunta direta, já responde; senão devolve a chain.
    if question is not None:
        return answer(question)
    return answer
