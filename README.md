# 🧠 AI Resume Analyzer

A full-stack AI app that analyzes your resume against a job description using LLMs, RAG, and vector search.

## Tech Stack
| Layer | Tech |
|---|---|
| LLM | OpenAI GPT-3.5-turbo |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | ChromaDB (local persistent) |
| RAG | LangChain RetrievalChain |
| Frontend | Streamlit |
| PDF parsing | PyPDF2 |
| DOCX parsing | python-docx |

## Features
- ✅ Upload PDF or DOCX resume
- ✅ Skill extraction (technical / tools / soft)
- ✅ ATS score with keyword coverage breakdown
- ✅ Job matching with match % and reasoning
- ✅ AI suggestions with categories
- ✅ ChromaDB vector search (RAG over resume chunks)
- ✅ Plotly charts (bar, donut)

## Setup

```bash
# 1. Clone / download the project
cd ai_resume_analyzer

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your OpenAI API key
cp .env.example .env
# Edit .env and paste your key: OPENAI_API_KEY=sk-...

# 5. Run
streamlit run app.py
```

## Project Structure
```
ai_resume_analyzer/
├── app.py                  # Streamlit UI
├── requirements.txt
├── .env.example
├── chroma_db/              # Auto-created on first run
└── utils/
    ├── parser.py           # PDF + DOCX text extraction
    ├── embedder.py         # ChromaDB embed + retrieve
    └── analyzer.py         # LangChain chains (4 features)
```

## Keywords (for JD matching)
`LLM` · `RAG` · `Embeddings` · `Vector Search` · `Prompt Engineering` · `LangChain` · `ChromaDB` · `OpenAI API`
