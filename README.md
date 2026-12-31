# TechnicalDoc AI Assistant

Asistente **RAG técnico** local e intercambiable para documentación (`.md`, `.txt`, `.pdf`) con aislamiento estricto **Multi-Knowledge Base**, streaming SSE en tiempo real, validación determinista de citas `[n]` y un **Modo Profesor** con verificación simbólica/exacta.

Construido con **FastAPI**, **LangChain**, **ChromaDB**, **SQLite**, **Playwright** y un frontend propio en **ES Modules** (sin build step y con assets vendoreados para funcionar offline).

---

## Características principales

- **Multi-Knowledge Base con aislamiento estricto:** catálogo SQLite (`data/catalog.sqlite3`), almacenamiento separado por base (`data/docs/{kb_id}/`) y filtrado obligatorio por `knowledge_base_id` en ChromaDB. Si no hay evidencia en la base activa, se abstiene sin contaminar resultados con otras bases.
- **Citas verificables y abstención controlada:** validación determinista de marcadores `[n]` contra los fragmentos recuperados, reintento guiado cuando el modelo omite citas, supresión de referencias inexistentes y paridad de contrato entre `POST /query` y `POST /query/stream`.
- **Modo Profesor extensible (`ToolRegistry`):** modos pedagógicos (`auto`, `explain`, `solve`, `hint`, `check`), modo estricto y detección enchufable de herramientas deterministas por dominio (IEEE 754, Ca1/Ca2/Signo y Magnitud, conversión de bases y calculadora segura por AST).
- **Generación de ejercicios verificados:** pipeline híbrido (`generate`) con variación numérica, filtro anti-duplicados, verificación con herramientas deterministas y soluciones desplegables (o compilables en guía PDF).
- **Circuitos lógicos vía MCP:** servidor MCP integrado (`schemdraw` + `matplotlib`) para generar esquemas gráficos y tablas de verdad adjuntas directamente al chat o a PDFs.
- **Visión multimodal bajo perfil compatible:** análisis de imágenes adjuntas (clic, `Ctrl+V`, drag & drop) con extracción para RAG y fallback visual directo en el perfil `opencode`.
- **Exportación a PDF con KaTeX:** compilación de Markdown + fórmulas LaTeX + diagramas embebidos a PDF A4 mediante Playwright Chromium y assets locales offline.
- **Selector bajo demanda `Solo KB` / `KB + LLM`:** cuando una consulta no alcanza respaldo completo en la KB (y el Modo Estricto está desactivado), permite solicitar bajo demanda una segunda respuesta asistida por el LLM sin perder trazabilidad.
- **Hardening para demo pública:** `READ_ONLY_MODE`, rate limiting por minuto, uploads por streaming con rollback atómico en ChromaDB y sondas `/health/live` y `/health/ready`.

---

## Arquitectura

```mermaid
flowchart LR
    UI["Frontend Web (ES Modules + Assets locales)"] -->|REST / SSE| API["FastAPI (app/api/routes/)"]
    API --> KB["KnowledgeBaseService (SQLite)"]
    API --> Conv["ConversationService (SQLite + imágenes/PDFs)"]
    API --> Doc["DocumentService (Upload streaming + rollback)"]
    Doc --> Ing["Loaders -> Limpieza NFKC -> Chunking -> E5"]
    Ing --> Chroma[("ChromaDB (knowledge_base_id)")]

    API --> RAG["RAGService (orquestador modular)"]
    RAG --> Ret["RetrievalOrchestrator + Step-Back"]
    Ret --> Chroma
    RAG --> Tools["ToolRegistry (IEEE 754, Ca2, Bases, Calc)"]
    RAG --> MCP["MCPFlow (server logic_circuits)"]
    RAG --> Vis["VisionFlow (análisis visual)"]
    RAG --> PDF["PDFFlow (Playwright + KaTeX offline)"]
    RAG --> Gen["GenerationFlow (citas, abstención, fallback LLM)"]
    Gen --> LLM["LM Studio / Ollama / OpenAI-compat / OpenCode"]
```

---

## Resultados de evaluación RAG

Medidos con `scripts/evaluate.py` (`eval/reports/latest_report.md`):

- **Configuración:** `intfloat/multilingual-e5-small`, `chunk_size=650`, `chunk_overlap=100`, `top_k=4`, `min_relevance=0.80`, `LLM=qwen2.5-14b-instruct` (end-to-end).

| Métrica | Conjunto de desarrollo (45 casos) | Held-out test set (15 casos) |
|---|---|---|
| **Recall@k (Hit@k)** | `100.00%` | `90.00%` |
| **MRR** | `1.0000` | `0.9000` |
| **Refusal Accuracy** | `100.00%` | `100.00%` |
| **Aislamiento entre KBs** | `100.00%` | `100.00%` |
| **Exactitud de respuesta** | `100.00%` | `90.00%` |
| **Validez de citas (`[n]`)** | `100.00%` | `90.00%` |
| **Índice End-to-End ponderado** | `1.0000` | `0.9200` |
| **Latencia recuperación (media / p95)** | `15.90 ms` / `24.20 ms` | — |
| **Latencia generación (media)** | `2291.27 ms` | — |

### Limitaciones conocidas

- **PDFs escaneados:** la ingesta usa `pypdf` y extrae texto seleccionable; **no incluye OCR**.
- **Calibración del umbral:** `MIN_RELEVANCE=0.80` está calibrado empíricamente para `intfloat/multilingual-e5-small` (espacio anisotrópico). Al cambiar de modelo de embeddings debe recalibrarse con `scripts/evaluate.py`.
- **Evaluación del Modo Profesor:** el reporte actual en `eval/reports/professor_report.md` corresponde a una corrida sin LLM (solo recuperación), por lo que los casos `missing_premise` quedan pendientes de corrida con `--with-llm`.
- **Verificación semántica de citas:** se valida que cada cita `[n]` exista y pertenezca al contexto recuperado; la verificación de fidelidad por afirmación (faithfulness) es una mejora futura planificada.

---

## Inicio rápido

### Requisitos

- Python 3.12+ y [`uv`](https://github.com/astral-sh/uv)
- LLM local ([LM Studio](https://lmstudio.ai/) / [Ollama](https://ollama.com/)) o endpoint compatible con OpenAI.

### Instalación y ejecución local

```powershell
# 1. Instalar dependencias y navegador para exportación a PDF
uv sync
uv run playwright install chromium
copy .env.example .env

# 2. (Opcional) Cargar documentos de demostración iniciales
uv run python scripts/download_demo_docs.py --offline --ingest

# 3. Iniciar la aplicación
uv run uvicorn app.main:app --reload
```

- **Interfaz Web:** http://localhost:8000/
- **API Docs (Swagger):** http://localhost:8000/docs
- **Health checks:** `/health/live` y `/health/ready`

---

## Docker

```powershell
# Construir imagen (incluye Chromium para PDFs y configuración MCP)
docker build -t technicaldoc-ai-assistant .

# Ejecutar con persistencia de datos
docker run --rm -p 8000:8000 -v "${PWD}/data:/app/data" --env-file .env technicaldoc-ai-assistant
```

> **Nota para LM Studio / Ollama en el host:** dentro de Docker, `localhost` apunta al contenedor, no a tu máquina. Usá `OPENAI_BASE_URL=http://host.docker.internal:1234/v1` (LM Studio) u `OLLAMA_BASE_URL=http://host.docker.internal:11434` (Ollama).

---

## Variables de entorno principales

Ver la lista completa comentada en [`.env.example`](.env.example).

| Variable | Default | Descripción |
|---|---|---|
| `LLM_PROVIDER` | `openai` | Proveedor por defecto (`openai` compatible con OpenAI/LM Studio, u `ollama`). |
| `OPENAI_BASE_URL` / `OPENAI_MODEL` | `http://localhost:1234/v1` / `qwen/qwen3.5-9b` | Endpoint y modelo para perfil local compatible OpenAI. |
| `OPENCODE_API_KEY` / `OPENCODE_MODEL` | vacío / `deepseek-v4.1-flash` | Habilita perfil remoto `opencode` y funciones de visión. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modelo local de embeddings (con lazy loading y warmup opcional). |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `650` / `100` | Parámetros de fragmentación. |
| `TOP_K` / `MIN_RELEVANCE` | `4` / `0.80` | Recuperación y umbral mínimo de relevancia. |
| `ENABLE_PROFESSOR` / `DEFAULT_STRICT_MODE` | `true` / `false` | Activa Modo Profesor y modo estricto por defecto. |
| `ENABLE_MCP` / `MCP_CONFIG_PATH` | `true` / `mcp_servers.json` | Activa el cliente MCP y los servidores configurados. |
| `READ_ONLY_MODE` | `false` | Deshabilita mutaciones (demo pública de solo lectura). |
| `RATE_LIMIT_PER_MINUTE` | `60` | Límite de consultas por minuto en endpoints `/query*`. |

---

## Pruebas, linting y evaluación

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -W ignore

# Evaluación determinista (sin LLM)
uv run python scripts/evaluate.py

# Evaluación end-to-end con LLM configurado
uv run python scripts/evaluate.py --with-llm
```
