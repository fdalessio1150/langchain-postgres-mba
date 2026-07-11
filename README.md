# Desafio MBA Engenharia de Software com IA - Full Cycle

Ingestão e busca semântica sobre um PDF usando **LangChain**, **PostgreSQL + pgVector** e um LLM (Gemini ou OpenAI).

O sistema lê um PDF, quebra em chunks, gera embeddings e armazena no banco vetorial. Depois, via CLI, você faz perguntas e recebe respostas baseadas **apenas** no conteúdo do PDF.

## Provedores suportados

O código detecta o provedor automaticamente pela chave preenchida no `.env`:

- **Gemini (Google):** basta preencher `GOOGLE_API_KEY` → embeddings `models/gemini-embedding-001` + LLM `gemini-3.1-flash-lite`.
- **OpenAI:** basta preencher `OPENAI_API_KEY` → embeddings `text-embedding-3-small` + LLM `gpt-5-nano`.

Se as duas chaves estiverem preenchidas, o **Gemini** tem prioridade. O modelo de LLM é fixo no código; os modelos de embedding vêm das variáveis `GOOGLE_EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL`.

## Pré-requisitos

- Python 3.10+
- Docker e Docker Compose

## 1. Configurar variáveis de ambiente

Copie o template e preencha a sua chave:

```bash
cp .env.example .env
```

Edite o `.env` e preencha **apenas** a chave do provedor que você vai usar (ex.: `GOOGLE_API_KEY`).

## 2. Criar o ambiente virtual e instalar dependências

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Subir o banco de dados

```bash
docker compose up -d
```

Isso sobe o PostgreSQL com a extensão pgVector já habilitada.

## 4. Executar a ingestão do PDF

```bash
python src/ingest.py
```

Lê o `document.pdf`, divide em chunks de **1000** caracteres com overlap de **150**, gera os embeddings e grava no banco.
Pode ser executado novamente — a coleção é recriada a cada ingestão (sem duplicar dados).

## 5. Rodar o chat

```bash
python src/chat.py
```

Faça perguntas no terminal. Exemplo:

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento da empresa SuperTechIABrazil é de R$ 10.000.000,00.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

Digite `sair` para encerrar.

## Testes (opcional)

Há uma suíte de testes de integração que roda o fluxo completo (ingestão → busca → LLM)
contra o banco real e a API do provedor. Ela cobre perguntas **dentro** e **fora** do
contexto, além de edge cases (pedido de opinião e injeção de prompt), e é executada para
cada provedor cuja chave estiver válida no `.env` (os demais são pulados automaticamente).

Com o banco no ar (`docker compose up -d`) e a chave configurada:

```bash
pip install -r requirements-dev.txt
pytest -v
```

## Estrutura do projeto

```
├── docker-compose.yml
├── requirements.txt      # Dependências
├── requirements-dev.txt  # Dependências de teste (pytest)
├── .env.example          # Template das variáveis de ambiente
├── src/
│   ├── ingest.py         # Script de ingestão do PDF
│   ├── search.py         # Provedores, vector store e montagem do prompt/chain
│   ├── chat.py           # CLI para interação com o usuário
├── tests/
│   └── test_integration.py  # Testes de integração (dentro/fora do contexto + edge cases)
├── document.pdf          # PDF para ingestão
└── README.md
```
