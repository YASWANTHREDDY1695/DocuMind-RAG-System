import os
import streamlit as st
import requests
import uuid
import re

from core.citations import CITATION

# Set page configuration with custom title and layout (MUST be the first Streamlit command)
st.set_page_config(
    page_title="DocuMind RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api")

# Check Streamlit Cloud vs Local Secrets
is_cloud = os.getenv("STREAMLIT_RUNTIME_SHARING_MODE") is not None or os.getenv("STREAMLIT_SHARING_ERR_LOG_LEVEL") is not None
local_secrets_exist = os.path.exists(".streamlit/secrets.toml") or os.path.exists(os.path.expanduser("~/.streamlit/secrets.toml"))

if is_cloud or local_secrets_exist:
    try:
        if "API_BASE_URL" in st.secrets:
            API_BASE_URL = st.secrets["API_BASE_URL"]
        elif "api_base_url" in st.secrets:
            API_BASE_URL = st.secrets["api_base_url"]
    except Exception:
        pass

API_KEY = os.getenv("DOCUMIND_API_KEY", "")
http = requests.Session()
if API_KEY:
    http.headers["X-API-Key"] = API_KEY

BADGES = {
    "supported": ("green", "✓"),
    "weak": ("orange", "check this"),
    "missing": ("red", "not in sources"),
}

def highlight_citations(text: str, checks: list = None) -> str:
    """Turns each citation into a badge, coloured by whether the retrieved text backs it."""
    checks = iter(checks or [])
    def repl(match):
        badges = []
        for page in re.findall(r"\d+", match["pages"]):
            check = next(checks, None)
            colour, mark = BADGES[check["status"]] if check else ("blue", "")
            badges.append(f":{colour}[**{match['file'].strip()}, p. {page}{' ' + mark if mark else ''}**]")
        return " " + " ".join(badges)
    return CITATION.sub(repl, text)

def show_evidence(data: dict):
    """Lists the checks and the retrieved passages under an answer."""
    checks, sources = data.get("citations", []), data.get("sources", [])
    if checks:
        good = sum(c["status"] == "supported" for c in checks)
        st.caption(f"{good} of {len(checks)} citations match the text on the cited page.")
    elif sources:
        st.caption("This answer cites no pages, so check it against the passages below.")
    if sources:
        with st.expander("View the passages used"):
            for src in sources:
                st.markdown(f"**{src['filename']}, page {src['page'] + 1}**")
                st.text(src["content"])

# Inject custom CSS for premium dark-mode / glassmorphism aesthetic
st.markdown("""
    <style>
    /* Main Background and Fonts */
    .stApp {
        background-color: #0d0f12;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #151922 !important;
        border-right: 1px solid #2d3748;
    }
    
    /* Header/Title styling */
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    
    .sub-header {
        font-size: 1.05rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    
    /* Card containers */
    .status-card {
        background: rgba(30, 41, 59, 0.4);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    
    .metric-badge {
        display: inline-block;
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.3);
        color: #60a5fa;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    
    .limit-warning {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.3);
        color: #fbbf24;
        padding: 8px 12px;
        border-radius: 8px;
        font-size: 0.85rem;
        margin-bottom: 12px;
    }
    
    /* Custom buttons */
    .stButton>button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.3rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.4);
    }
    
    /* Chat bubbles styling */
    div[data-testid="chatAvatarIcon-user"] {
        background-color: #4f46e5 !important;
    }
    div[data-testid="chatAvatarIcon-assistant"] {
        background-color: #8b5cf6 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------- BACKEND CONNECTIVITY & STATS CHECK -----------------
def check_backend_running():
    try:
        response = http.get(f"{API_BASE_URL}/documents", timeout=15)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False

def fetch_system_stats():
    try:
        res = http.get(f"{API_BASE_URL}/stats", timeout=15)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return {
        "document_count": 0,
        "total_chunks": 0,
        "embedding_model": "all-MiniLM-L6-v2",
        "llm_model": "qwen/qwen3.8-27b",
        "max_file_size_mb": 200,
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "top_k": 6,
        "max_query_length": 500
    }

backend_online = check_backend_running()

if not backend_online:
    st.markdown("<h1 class='main-header'>🧠 DocuMind</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>System Offline</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class='status-card' style='border: 1px solid #ef4444; background: rgba(239, 68, 68, 0.05);'>
            <h3 style='color: #ef4444;'>❌ Backend API Server is Offline</h3>
            <p>The Streamlit frontend cannot communicate with the RAG pipeline because the FastAPI backend is not running.</p>
            <p><b>Please run the following command in a separate terminal:</b></p>
            <pre style='background: #1e1e1e; padding: 10px; border-radius: 6px;'>python main.py</pre>
            <p>Once started, refresh this page to connect.</p>
        </div>
    """, unsafe_allow_html=True)
    st.stop()

# ----------------- SESSION STATE INIT -----------------

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"

if "evidence" not in st.session_state:
    st.session_state.evidence = {}  # answer text -> its sources and citation checks

# Fetch files list and system stats from backend
try:
    ingested_files = http.get(f"{API_BASE_URL}/documents").json()
except Exception:
    ingested_files = []

db_exists = len(ingested_files) > 0
stats = fetch_system_stats()

# ----------------- SIDEBAR -----------------

with st.sidebar:
    st.markdown("### 🛠️ Control Panel")
    
    st.markdown("#### 1. Ingest Documents")
    uploaded_file = st.file_uploader(f"Upload a PDF document (up to {stats['max_file_size_mb']} MB)", type="pdf")
    
    if uploaded_file is not None:
        if st.button("Index Document"):
            with st.spinner("Uploading & processing PDF on backend..."):
                ingest_success = False
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    res = http.post(f"{API_BASE_URL}/ingest", files=files)
                    if res.status_code == 200:
                        st.success("Successfully ingested!")
                        ingest_success = True
                    else:
                        st.error(f"Failed: {res.json().get('detail')}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")
                if ingest_success:
                    st.rerun()
                    
    st.markdown("---")
    st.markdown("#### 2. Managed Documents")
    
    if db_exists:
        for idx, doc_name in enumerate(ingested_files):
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"📄 `{doc_name}`", help=doc_name)
            if col2.button("🗑️", key=f"del_{idx}"):
                with st.spinner("Deleting..."):
                    delete_success = False
                    try:
                        res = http.delete(f"{API_BASE_URL}/documents/{doc_name}")
                        if res.status_code == 200:
                            st.success("Deleted!")
                            delete_success = True
                        else:
                            st.error("Delete failed")
                    except Exception as e:
                        st.error(f"Error: {e}")
                    if delete_success:
                        st.rerun()
    else:
        st.info("No documents uploaded yet.")
        
    st.markdown("---")
    st.markdown("#### 3. Operational Limits & Badges")
    st.markdown(f"""
        <div class='metric-badge'>📁 Docs Indexed: <b>{stats['document_count']}</b></div>
        <div class='metric-badge'>🧩 Total Chunks: <b>{stats['total_chunks']}</b></div>
        <div class='metric-badge'>🔍 Top-K Retrieval: <b>{stats['top_k']}</b></div>
        <div class='metric-badge'>✂️ Chunk Size: <b>{stats['chunk_size']} chars</b></div>
        <div class='metric-badge'>⚙️ Model: <b>{stats['llm_model'].split('/')[-1]}</b></div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
        <div class='limit-warning'>
            ⚡ <b>System Limits:</b><br/>
            • Max File Size: <b>{stats['max_file_size_mb']} MB</b><br/>
            • Max Query Length: <b>500 chars</b><br/>
            • Chunk Overlap: <b>200 chars</b>
        </div>
    """, unsafe_allow_html=True)
    
    st.success("Vector Store: Connected (FastAPI)")
    st.info(f"Session ID: `{st.session_state.session_id}`")
    
    if st.button("🧹 Clear Chat History"):
        clear_success = False
        try:
            res = http.delete(f"{API_BASE_URL}/sessions/{st.session_state.session_id}")
            if res.status_code == 200:
                st.success("Chat history cleared!")
                clear_success = True
        except Exception as e:
            st.error(f"Failed to clear history: {e}")
        if clear_success:
            st.rerun()

# ----------------- MAIN UI -----------------

st.markdown("<h1 class='main-header'>🧠 DocuMind</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Ask your PDFs. Every citation is checked against the page.</p>", unsafe_allow_html=True)

# Top Bar Badges
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric(label="Documents", value=f"{stats['document_count']}")
with col_m2:
    st.metric(label="Text chunks", value=f"{stats['total_chunks']}")
with col_m3:
    st.metric(label="Passages used", value=f"{stats['top_k']}")
with col_m4:
    st.metric(label="Largest upload", value=f"{stats['max_file_size_mb']} MB")

st.markdown("---")

if not db_exists:
    st.markdown("""
        <div class='status-card'>
            <h3>Welcome to DocuMind!</h3>
            <p>To get started, upload a PDF document in the sidebar and click <b>Index Document</b>.</p>
        </div>
    """, unsafe_allow_html=True)
else:
    # ----------------- CHAT INTERFACE -----------------
    
    # Load and display chat messages directly from persistent backend history
    try:
        messages = http.get(f"{API_BASE_URL}/sessions/{st.session_state.session_id}").json()
    except Exception:
        messages = []
    
    for message in messages:
        with st.chat_message(message["role"]):
            evidence = st.session_state.evidence.get(message["content"], {})
            st.markdown(highlight_citations(message["content"], evidence.get("citations")))
            show_evidence(evidence)
            
    # Handle user query input
    if prompt := st.chat_input("Ask a question about the document..."):
        # Enforce query length warning
        if len(prompt) > 500:
            st.warning("⚠️ Warning: Query exceeds recommended 500 character limit. Truncating for optimal retrieval precision...")
            prompt = prompt[:500]
            
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("Searching vector index & generating cited answer..."):
                try:
                    payload = {
                        "question": prompt,
                        "session_id": st.session_state.session_id
                    }
                    res = http.post(f"{API_BASE_URL}/query", json=payload)
                    
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state.evidence[data["answer"]] = data
                        st.markdown(highlight_citations(data["answer"], data["citations"]))
                        show_evidence(data)
                    else:
                        st.error(f"Error: {res.json().get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Error querying backend pipeline: {e}")
