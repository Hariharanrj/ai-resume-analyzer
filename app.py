import streamlit as st
import os
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv

from utils.parser import extract_text
from utils.embedder import chunk_and_embed, retrieve_relevant_chunks
from utils.analyzer import (
    extract_skills,
    compute_ats_score,
    match_jobs,
    generate_suggestions,
)

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0A0F1E; }
  [data-testid="stSidebar"] { background: #0D1424; border-right: 1px solid #1E2A45; }
  h1, h2, h3 { color: #F8FAFC !important; }
  p, label, .stMarkdown { color: #94A3B8 !important; }
  .metric-card {
    background: #111827; border: 1px solid #1E2A45; border-radius: 12px;
    padding: 1.2rem 1.4rem; margin-bottom: 1rem;
  }
  .metric-card h3 { font-size: 13px; color: #64748B !important; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }
  .metric-card .big { font-size: 36px; font-weight: 600; color: #6366F1 !important; line-height: 1; }
  .skill-pill {
    display: inline-block; padding: 3px 12px; border-radius: 99px;
    font-size: 12px; font-family: monospace; margin: 3px;
  }
  .pill-match { background: #064E3B; color: #34D399; border: 1px solid #059669; }
  .pill-miss  { background: #450A0A; color: #FCA5A5; border: 1px solid #991B1B; }
  .pill-other { background: #1E2A45; color: #94A3B8; border: 1px solid #2D3F5E; }
  .sug-card {
    background: #111827; border-left: 3px solid #6366F1;
    border-radius: 0 8px 8px 0; padding: 0.9rem 1rem; margin-bottom: 0.6rem;
  }
  .sug-cat { font-size: 11px; color: #6366F1 !important; text-transform: uppercase; letter-spacing: 0.06em; }
  .sug-tip { font-size: 14px; color: #E2E8F0 !important; margin-top: 4px; line-height: 1.5; }
  .grade-excellent { color: #22D3EE !important; }
  .grade-good      { color: #6366F1 !important; }
  .grade-needs     { color: #F59E0B !important; }
  .grade-poor      { color: #EF4444 !important; }
  div[data-testid="stButton"] button {
    background: #6366F1; color: white; border: none; border-radius: 8px;
    font-weight: 500; padding: 0.5rem 1.5rem; width: 100%;
  }
  div[data-testid="stButton"] button:hover { background: #4F46E5; }
  [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
    background: #111827 !important; color: #F8FAFC !important;
    border: 1px solid #1E2A45 !important; border-radius: 8px !important;
  }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 AI Resume Analyzer")
    st.markdown("---")

    api_key = st.text_input(
        "Groq API Key (Free)",
        type="password",
        placeholder="gsk_...",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Your key stays local — Get a free key at console.groq.com — no card needed.",
    )

    st.markdown("---")
    st.markdown("**Stack**")
    stack_items = [
        "🔗 LangChain chains",
        "🗄️ ChromaDB + cosine search",
        "🧩 OpenAI embeddings",
        "📐 RAG retrieval",
        "⚡ Streamlit UI",
    ]
    for item in stack_items:
        st.markdown(f"<p style='font-size:13px;margin:2px 0'>{item}</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<p style='font-size:11px;color:#374151'>Built by Hariharan · github.com/Hariharanrj</p>",
        unsafe_allow_html=True,
    )


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown("# AI Resume Analyzer")
st.markdown("Upload your resume + paste a JD → get ATS score, skill gaps, job matches & improvement tips.")
st.markdown("---")

col_upload, col_jd = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📄 Upload Resume")
    uploaded = st.file_uploader("PDF or DOCX", type=["pdf", "docx"], label_visibility="collapsed")

with col_jd:
    st.markdown("### 🎯 Target Job Description")
    jd_text = st.text_area(
        "Paste the JD here",
        height=180,
        placeholder="e.g. We are looking for an AI Engineer with LangChain, RAG, OpenAI APIs, GCP, vector databases...",
        label_visibility="collapsed",
    )

st.markdown("---")
analyze_btn = st.button("✨ Analyze Resume", use_container_width=True)


# ── Analysis ──────────────────────────────────────────────────────────────────
if analyze_btn:
    if not api_key:
        st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        st.stop()
    if not uploaded:
        st.error("⚠️ Please upload a resume file.")
        st.stop()
    if not jd_text.strip():
        st.warning("💡 No JD provided — running general analysis for AI/ML roles.")
        jd_text = "AI/ML Engineer with Python, machine learning, deep learning, data analysis, model deployment."

    # Step 1 — Parse
    with st.spinner("📑 Extracting resume text…"):
        try:
            resume_text = extract_text(uploaded)
        except Exception as e:
            st.error(f"Failed to parse resume: {e}")
            st.stop()

    # Step 2 — Embed into ChromaDB
    with st.spinner("🧩 Embedding resume into ChromaDB…"):
        doc_id = chunk_and_embed(resume_text, api_key)

    # Step 3 — RAG retrieval
    with st.spinner("🔍 Running vector search…"):
        skills_context  = retrieve_relevant_chunks("technical skills tools frameworks", doc_id, api_key)
        ats_context     = retrieve_relevant_chunks(jd_text[:300], doc_id, api_key)
        jobs_context    = retrieve_relevant_chunks("projects experience education", doc_id, api_key)

    # Step 4 — Run all chains in parallel-ish with status
    with st.spinner("⚡ Running LangChain analysis chains…"):
        skills_data  = extract_skills(skills_context, api_key)
        ats_data     = compute_ats_score(ats_context, jd_text, api_key)
        jobs_data    = match_jobs(jobs_context, api_key)
        missing      = ats_data.get("missing_keywords", [])
        tips_data    = generate_suggestions(ats_context, jd_text, missing, api_key)

    st.success("✅ Analysis complete!")
    st.markdown("---")

    # ── Results ────────────────────────────────────────────────────────────────
    tab_overview, tab_skills, tab_jobs, tab_tips = st.tabs(
        ["📊 Overview", "🛠️ Skills", "💼 Job Matches", "💡 Suggestions"]
    )

    # ── TAB 1: Overview ────────────────────────────────────────────────────────
    with tab_overview:
        score = ats_data.get("ats_score", 0)
        grade = ats_data.get("grade", "—")
        verdict = ats_data.get("verdict", "—")

        grade_class = {
            "Excellent": "grade-excellent",
            "Good": "grade-good",
            "Needs Work": "grade-needs",
            "Poor": "grade-poor",
        }.get(grade, "grade-good")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class='metric-card'>
              <h3>ATS Score</h3>
              <div class='big'>{score}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class='metric-card'>
              <h3>Grade</h3>
              <div class='big {grade_class}' style='font-size:28px'>{grade}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            matched_count = len(ats_data.get("matched_keywords", []))
            st.markdown(f"""
            <div class='metric-card'>
              <h3>Keywords Matched</h3>
              <div class='big'>{matched_count}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"> **Verdict:** {verdict}")
        st.markdown("---")

        # Keyword coverage radar / bar
        kw_data = ats_data.get("keyword_coverage", [])
        if kw_data:
            categories = [k["category"] for k in kw_data]
            scores = [k["score"] for k in kw_data]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=scores, y=categories, orientation='h',
                marker=dict(
                    color=scores,
                    colorscale=[[0, '#1E2A45'], [0.5, '#6366F1'], [1, '#22D3EE']],
                    showscale=False,
                ),
                text=[f"{s}%" for s in scores],
                textposition='outside',
                textfont=dict(color='#94A3B8', size=12),
            ))
            fig.update_layout(
                title="Keyword Coverage by Category",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                xaxis=dict(range=[0, 115], gridcolor='#1E2A45', tickfont=dict(color='#64748B')),
                yaxis=dict(gridcolor='#1E2A45', tickfont=dict(color='#94A3B8')),
                height=280,
                margin=dict(l=10, r=40, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Matched vs missing donut
        matched = len(ats_data.get("matched_keywords", []))
        missing_count = len(ats_data.get("missing_keywords", []))
        if matched + missing_count > 0:
            fig2 = go.Figure(go.Pie(
                labels=["Matched", "Missing"],
                values=[matched, missing_count],
                hole=0.6,
                marker_colors=["#6366F1", "#1E2A45"],
                textfont=dict(color='white'),
            ))
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                legend=dict(font=dict(color='#94A3B8')),
                height=260,
                margin=dict(l=10, r=10, t=20, b=10),
                annotations=[dict(text=f"{score}%", x=0.5, y=0.5, font_size=22, showarrow=False, font_color='#6366F1')]
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 2: Skills ─────────────────────────────────────────────────────────
    with tab_skills:
        tech = skills_data.get("technical_skills", [])
        tools = skills_data.get("tools_and_platforms", [])
        soft = skills_data.get("soft_skills", [])
        matched_kw = set(k.lower() for k in ats_data.get("matched_keywords", []))
        missing_kw = set(k.lower() for k in ats_data.get("missing_keywords", []))

        def pill(skill, matched_set, missing_set):
            sl = skill.lower()
            if sl in matched_set:
                cls = "pill-match"
            elif sl in missing_set:
                cls = "pill-miss"
            else:
                cls = "pill-other"
            return f"<span class='skill-pill {cls}'>{skill}</span>"

        st.markdown("#### 🔧 Technical Skills")
        if tech:
            st.markdown("".join(pill(s, matched_kw, missing_kw) for s in tech), unsafe_allow_html=True)
        else:
            st.caption("None detected.")

        st.markdown("#### 🛠️ Tools & Platforms")
        if tools:
            st.markdown("".join(pill(s, matched_kw, missing_kw) for s in tools), unsafe_allow_html=True)
        else:
            st.caption("None detected.")

        st.markdown("#### 🤝 Soft Skills")
        if soft:
            st.markdown("".join(f"<span class='skill-pill pill-other'>{s}</span>" for s in soft), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(
            "<span class='skill-pill pill-match'>Green</span> = matched JD &nbsp;"
            "<span class='skill-pill pill-miss'>Red</span> = missing from JD &nbsp;"
            "<span class='skill-pill pill-other'>Gray</span> = not in JD",
            unsafe_allow_html=True,
        )

        st.markdown("#### ❌ Missing Keywords (add these!)")
        if missing_kw:
            st.markdown("".join(f"<span class='skill-pill pill-miss'>{k}</span>" for k in ats_data.get("missing_keywords", [])), unsafe_allow_html=True)
        else:
            st.success("No critical keywords missing!")

    # ── TAB 3: Job Matches ────────────────────────────────────────────────────
    with tab_jobs:
        matches = jobs_data.get("job_matches", [])
        if not matches:
            st.info("No job matches returned.")
        else:
            titles = [m["title"] for m in matches]
            pcts   = [m["match_percent"] for m in matches]

            fig3 = go.Figure(go.Bar(
                x=pcts, y=titles, orientation='h',
                marker=dict(
                    color=pcts,
                    colorscale=[[0,'#1E2A45'],[0.5,'#6366F1'],[1,'#22D3EE']],
                    showscale=False,
                ),
                text=[f"{p}%" for p in pcts],
                textposition='outside',
                textfont=dict(color='#94A3B8'),
            ))
            fig3.update_layout(
                title="Job Match Scores",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'),
                xaxis=dict(range=[0, 115], gridcolor='#1E2A45'),
                yaxis=dict(gridcolor='#1E2A45', tickfont=dict(color='#F8FAFC')),
                height=300,
                margin=dict(l=10, r=60, t=40, b=10),
            )
            st.plotly_chart(fig3, use_container_width=True)

            st.markdown("---")
            for m in matches:
                with st.expander(f"**{m['title']}** — {m.get('company_type','').title()} · {m['match_percent']}% match"):
                    st.markdown(f"**Why:** {m.get('why', '—')}")

    # ── TAB 4: Suggestions ────────────────────────────────────────────────────
    with tab_tips:
        suggestions = tips_data.get("suggestions", [])
        if not suggestions:
            st.info("No suggestions generated.")
        else:
            for s in suggestions:
                cat = s.get("category", "Tip")
                tip = s.get("tip", "")
                st.markdown(f"""
                <div class='sug-card'>
                  <div class='sug-cat'>{cat}</div>
                  <div class='sug-tip'>{tip}</div>
                </div>""", unsafe_allow_html=True)
