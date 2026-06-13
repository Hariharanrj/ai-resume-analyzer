import json
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate


def _get_llm(api_key: str):
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        groq_api_key=api_key,
    )


def _run(prompt_template: str, variables: dict, api_key: str) -> str:
    prompt = PromptTemplate(input_variables=list(variables.keys()), template=prompt_template)
    llm = _get_llm(api_key)
    chain = prompt | llm
    result = chain.invoke(variables)
    return result.content.strip().replace("```json", "").replace("```", "").strip()


# ── 1. Skill Extraction ───────────────────────────────────────────────────────

SKILL_PROMPT = """You are a technical recruiter. Extract skills from the resume excerpt below.

Resume:
{resume_context}

Return ONLY valid JSON — no markdown, no explanation:
{{
  "technical_skills": ["skill1", "skill2"],
  "tools_and_platforms": ["tool1"],
  "soft_skills": ["skill1"]
}}"""


def extract_skills(context: str, api_key: str) -> dict:
    raw = _run(SKILL_PROMPT, {"resume_context": context}, api_key)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"technical_skills": [], "tools_and_platforms": [], "soft_skills": []}


# ── 2. ATS Score ──────────────────────────────────────────────────────────────

ATS_PROMPT = """You are an ATS expert. Score this resume against the job description.

Resume excerpt:
{resume_context}

Job Description:
{job_description}

Return ONLY valid JSON:
{{
  "ats_score": 75,
  "grade": "Good",
  "verdict": "One sentence summary.",
  "keyword_coverage": [
    {{"category": "ML Frameworks", "score": 80}},
    {{"category": "Cloud & DevOps", "score": 55}},
    {{"category": "Data Engineering", "score": 70}},
    {{"category": "NLP & LLMs", "score": 60}}
  ],
  "matched_keywords": ["kw1", "kw2"],
  "missing_keywords": ["kw1", "kw2"]
}}

grade must be one of: Excellent, Good, Needs Work, Poor
keyword_coverage must have exactly 4 categories."""


def compute_ats_score(context: str, jd: str, api_key: str) -> dict:
    raw = _run(ATS_PROMPT, {"resume_context": context, "job_description": jd}, api_key)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "ats_score": 0, "grade": "Error", "verdict": "Could not parse response.",
            "keyword_coverage": [], "matched_keywords": [], "missing_keywords": [],
        }


# ── 3. Job Matching ───────────────────────────────────────────────────────────

JOB_MATCH_PROMPT = """You are a career advisor for fresher AI/ML graduates in India.

Resume excerpt:
{resume_context}

Suggest 5 best-fit job roles. Return ONLY valid JSON:
{{
  "job_matches": [
    {{
      "title": "AI Engineer",
      "company_type": "startup",
      "match_percent": 85,
      "why": "One sentence reason."
    }}
  ]
}}"""


def match_jobs(context: str, api_key: str) -> dict:
    raw = _run(JOB_MATCH_PROMPT, {"resume_context": context}, api_key)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"job_matches": []}


# ── 4. AI Suggestions ─────────────────────────────────────────────────────────

SUGGESTIONS_PROMPT = """You are an expert resume coach for fresher AI/ML graduates in India.

Resume excerpt:
{resume_context}

Target Job Description:
{job_description}

Missing keywords:
{missing_keywords}

Give 5 specific actionable suggestions. Return ONLY valid JSON:
{{
  "suggestions": [
    {{
      "category": "Keywords",
      "tip": "Specific actionable advice in 1-2 sentences."
    }}
  ]
}}

category must be one of: Formatting, Keywords, Projects, Skills, Impact"""


def generate_suggestions(context: str, jd: str, missing: list, api_key: str) -> dict:
    raw = _run(
        SUGGESTIONS_PROMPT,
        {
            "resume_context": context,
            "job_description": jd,
            "missing_keywords": ", ".join(missing) if missing else "None",
        },
        api_key,
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"suggestions": []}
