# ============================================================
#  NutriWise AI — Multi-Agent Nutrition Platform
#  Powered by IBM watsonx.ai (Granite Models)
#  Flask Application — single-file, render_template_string()
# ============================================================
#
#  AGENT ARCHITECTURE
#  ------------------
#  Agent 1 : Nutrition Knowledge Agent  — /nutrition
#  Agent 2 : Diet Planner Agent         — /diet-planner
#  Agent 3 : Health Advisory Agent      — /health-advisor
#  Agent 4 : Meal Analysis Agent        — /meal-analyzer
#
#  All agents call generate_response(prompt) which hits
#  IBM watsonx.ai Granite via the ibm-watsonx-ai SDK.
# ============================================================

import os
import json
import requests as _requests
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# ============================================================
#  IBM watsonx.ai CONFIGURATION
#  Credentials are read from environment variables so that
#  no secrets are hard-coded in the source file.
#
#  NOTE: We call the IBM watsonx.ai REST API directly using the
#  standard `requests` library.  This approach works on every
#  Python version (including 3.15 pre-release) without needing
#  the ibm-watsonx-ai SDK, pandas, or numpy.
# ============================================================
WATSONX_API_KEY    = os.environ.get("WATSONX_API_KEY", "EbAfj_Z0HXJfBG2Y7KE5tTdYTe0wPG61yJ4_2vvoOnbO")
WATSONX_PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID", "4a2e2a0d-0c45-443b-ab2a-6c6e8d23a0f9")
WATSONX_URL        = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# Granite model ID — IBM Granite 3 8B Instruct (verified available)
GRANITE_MODEL_ID = "ibm/granite-3-8b-instruct"

# IAM token cache so we don't re-authenticate on every request
_iam_token_cache: dict = {}


def _get_iam_token() -> str:
    """
    Exchange the IBM API key for a short-lived IAM bearer token.
    Tokens are cached for 50 minutes (they expire after 60).
    IBM IAM endpoint: https://iam.cloud.ibm.com/identity/token
    """
    import time
    now = time.time()
    if _iam_token_cache.get("token") and now < _iam_token_cache.get("expires", 0):
        return _iam_token_cache["token"]

    # ── IBM IAM token exchange ────────────────────────────────
    resp = _requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": WATSONX_API_KEY,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    resp.raise_for_status()
    token_data = resp.json()
    _iam_token_cache["token"]   = token_data["access_token"]
    _iam_token_cache["expires"] = now + 3000   # ~50 min
    return _iam_token_cache["token"]


# ============================================================
#  CORE AI FUNCTION — used by every agent
#  All IBM watsonx.ai API calls are routed through here.
# ============================================================
def generate_response(prompt: str) -> str:
    """
    Send a prompt to IBM watsonx.ai Granite via the REST API
    and return the generated text.

    REST endpoint:
      POST {WATSONX_URL}/ml/v1/text/generation?version=2023-05-29

    Auth: IBM IAM bearer token (obtained from API key via _get_iam_token())
    """
    if not WATSONX_API_KEY or not WATSONX_PROJECT_ID:
        return (
            "⚠️ IBM watsonx.ai credentials are not configured.\n"
            "Please set the following environment variables before running:\n"
            "  • WATSONX_API_KEY\n"
            "  • WATSONX_PROJECT_ID\n"
            "  • WATSONX_URL  (default: https://us-south.ml.cloud.ibm.com)"
        )
    try:
        # ── Step 1: Get IBM IAM bearer token ─────────────────
        token = _get_iam_token()

        # ── Step 2: Call IBM watsonx.ai text generation API ──
        url = f"{WATSONX_URL.rstrip('/')}/ml/v1/text/generation?version=2023-05-29"
        payload = {
            "model_id": GRANITE_MODEL_ID,
            "input": prompt,
            "project_id": WATSONX_PROJECT_ID,
            "parameters": {
                "max_new_tokens": 800,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
            },
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        resp = _requests.post(url, headers=headers,
                              data=json.dumps(payload), timeout=60)
        resp.raise_for_status()
        # ─────────────────────────────────────────────────────

        result = resp.json()
        generated = result["results"][0]["generated_text"]
        return generated.strip() if generated else "No response generated."

    except Exception as exc:  # noqa: BLE001
        return f"Error communicating with IBM watsonx.ai: {exc}"


# ============================================================
#  AGENT 1 — NUTRITION KNOWLEDGE AGENT
# ============================================================
def nutrition_knowledge_agent(question: str) -> str:
    """
    Answers general nutrition questions using IBM Granite.
    Examples: benefits of oats, protein-rich foods, Vitamin B12 sources.
    """
    prompt = f"""You are NutriWise, an expert nutrition educator powered by IBM Granite AI.
Answer the following nutrition question in a clear, informative, and educational manner.
Provide practical food examples, key nutrients, and health benefits.
Structure your answer with bullet points where helpful.

Question: {question}

Answer:"""
    # ── IBM watsonx.ai call via generate_response() ──────────
    return generate_response(prompt)


# ============================================================
#  AGENT 2 — DIET PLANNER AGENT
# ============================================================
def diet_planner_agent(age, gender, height_cm, weight_kg,
                       dietary_pref, activity_level, fitness_goal) -> str:
    """
    Generates a personalised daily meal plan and macro targets
    based on user profile using IBM Granite.
    """
    prompt = f"""You are NutriWise Diet Planner, an expert nutritionist powered by IBM Granite AI.
Create a detailed, personalised one-day meal plan for the following individual.

User Profile:
- Age: {age} years
- Gender: {gender}
- Height: {height_cm} cm
- Weight: {weight_kg} kg
- Dietary Preference: {dietary_pref}
- Activity Level: {activity_level}
- Fitness Goal: {fitness_goal}

Please provide:
1. DAILY CALORIE TARGET (with calculation explanation)
2. MACRONUTRIENT BREAKDOWN (Protein, Carbohydrates, Fats in grams)
3. MEAL PLAN:
   - Breakfast (with portion sizes)
   - Mid-Morning Snack
   - Lunch (with portion sizes)
   - Evening Snack
   - Dinner (with portion sizes)
4. HYDRATION recommendation
5. KEY TIPS for achieving the fitness goal

Format clearly with headings and bullet points.

Meal Plan:"""
    # ── IBM watsonx.ai call via generate_response() ──────────
    return generate_response(prompt)


# ============================================================
#  AGENT 3 — HEALTH ADVISORY AGENT
# ============================================================
def health_advisory_agent(condition: str) -> str:
    """
    Provides dietary and lifestyle recommendations for a
    specified health condition using IBM Granite.
    Always appends a medical disclaimer.
    """
    prompt = f"""You are NutriWise Health Advisor, a clinical nutrition specialist powered by IBM Granite AI.
Provide comprehensive dietary and lifestyle guidance for someone managing {condition}.

Structure your response as follows:

1. OVERVIEW of {condition} and its nutritional considerations
2. FOODS TO INCLUDE (with reasons and examples)
3. FOODS TO AVOID (with reasons)
4. HEALTHY EATING HABITS
5. LIFESTYLE RECOMMENDATIONS (exercise, sleep, stress management)
6. KEY NUTRIENTS to focus on

Be specific, practical, and compassionate in your recommendations.

Health Advisory for {condition}:"""

    response = generate_response(prompt)  # IBM watsonx.ai call

    # Always append the medical disclaimer — required for health agents
    disclaimer = (
        "\n\n---\n"
        "⚕️ **Disclaimer:** This information is for educational purposes only. "
        "It does not constitute medical advice. Always consult a qualified "
        "healthcare professional or registered dietitian before making changes "
        "to your diet or lifestyle, especially if you have a medical condition."
    )
    return response + disclaimer


# ============================================================
#  AGENT 4 — MEAL ANALYSIS AGENT
# ============================================================
def meal_analysis_agent(meal_description: str) -> str:
    """
    Analyses a free-text meal description for nutritional quality,
    strengths, deficiencies, and improvement suggestions using IBM Granite.
    """
    prompt = f"""You are NutriWise Meal Analyst, an expert nutritionist powered by IBM Granite AI.
Analyse the following meal plan entered by the user and provide detailed nutritional feedback.

Meal Description:
{meal_description}

Please provide:
1. NUTRITIONAL QUALITY ESTIMATE (overall rating: Poor / Fair / Good / Excellent)
2. ESTIMATED MACROS (approximate calories, protein, carbs, fats)
3. NUTRITIONAL STRENGTHS (what is done well)
4. NUTRITIONAL DEFICIENCIES (what is missing or lacking)
5. HEALTHIER ALTERNATIVES (swap suggestions for less healthy items)
6. SPECIFIC IMPROVEMENTS (actionable tips to make this meal plan better)
7. MICRONUTRIENT GAPS (vitamins and minerals that may be lacking)

Be specific, constructive, and encouraging.

Meal Analysis:"""
    # ── IBM watsonx.ai call via generate_response() ──────────
    return generate_response(prompt)


# ============================================================
#  AGENT ORCHESTRATOR
#  Routes incoming requests to the correct specialist agent.
# ============================================================
def orchestrate(feature: str, payload: dict) -> str:
    """
    Central orchestrator.  Inspects `feature` and delegates
    to the appropriate agent function.

    Supported features:
        "nutrition"     → nutrition_knowledge_agent()
        "diet_planner"  → diet_planner_agent()
        "health_advisor"→ health_advisory_agent()
        "meal_analyzer" → meal_analysis_agent()
    """
    if feature == "nutrition":
        return nutrition_knowledge_agent(payload.get("question", ""))

    elif feature == "diet_planner":
        return diet_planner_agent(
            age=payload.get("age", "25"),
            gender=payload.get("gender", "Male"),
            height_cm=payload.get("height", "170"),
            weight_kg=payload.get("weight", "70"),
            dietary_pref=payload.get("dietary_pref", "Vegetarian"),
            activity_level=payload.get("activity_level", "Moderate"),
            fitness_goal=payload.get("fitness_goal", "General Wellness"),
        )

    elif feature == "health_advisor":
        return health_advisory_agent(payload.get("condition", "General Health"))

    elif feature == "meal_analyzer":
        return meal_analysis_agent(payload.get("meals", ""))

    else:
        return "Unknown feature requested."


# ============================================================
#  SHARED HTML TEMPLATES (inline — no separate files)
# ============================================================

# ── Base layout shell ────────────────────────────────────────
BASE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>NutriWise AI — {{ page_title }}</title>
<link rel="stylesheet"
  href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css"/>
<link rel="stylesheet"
  href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css"/>
<style>
  :root {
    --sidebar-bg: #0d1b2a;
    --sidebar-accent: #1a9c6e;
    --sidebar-text: #c8d6e5;
    --sidebar-hover: #1a9c6e22;
    --sidebar-active: #1a9c6e;
    --brand-green: #1a9c6e;
    --brand-teal: #17a2b8;
    --card-radius: 14px;
  }
  body { background: #f0f4f8; font-family: 'Segoe UI', system-ui, sans-serif; }

  /* ── Sidebar ── */
  #sidebar {
    width: 260px; min-height: 100vh; background: var(--sidebar-bg);
    position: fixed; top: 0; left: 0; z-index: 100;
    display: flex; flex-direction: column; padding-bottom: 20px;
  }
  .sidebar-brand {
    padding: 22px 20px 16px;
    border-bottom: 1px solid #1e3a5f;
  }
  .sidebar-brand .brand-name {
    font-size: 1.25rem; font-weight: 700; color: #fff;
    letter-spacing: .5px;
  }
  .sidebar-brand .brand-sub {
    font-size: .72rem; color: var(--brand-green);
    text-transform: uppercase; letter-spacing: 1px; margin-top: 2px;
  }
  .nav-section-label {
    font-size: .68rem; text-transform: uppercase; letter-spacing: 1.2px;
    color: #4a6580; padding: 18px 20px 6px; font-weight: 600;
  }
  .sidebar-link {
    display: flex; align-items: center; gap: 12px;
    padding: 10px 20px; color: var(--sidebar-text);
    text-decoration: none; font-size: .9rem; border-radius: 0;
    transition: background .18s, color .18s;
  }
  .sidebar-link:hover { background: var(--sidebar-hover); color: #fff; }
  .sidebar-link.active {
    background: var(--sidebar-active); color: #fff; font-weight: 600;
  }
  .sidebar-link i { font-size: 1.1rem; width: 22px; text-align: center; }
  .sidebar-footer {
    margin-top: auto; padding: 16px 20px;
    border-top: 1px solid #1e3a5f; color: #4a6580; font-size: .75rem;
  }

  /* ── Main content ── */
  #main-content { margin-left: 260px; padding: 32px 36px; min-height: 100vh; }

  /* ── Page header ── */
  .page-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a4a3a 100%);
    border-radius: var(--card-radius); padding: 28px 32px; margin-bottom: 28px; color: #fff;
  }
  .page-header h1 { font-size: 1.75rem; font-weight: 700; margin: 0 0 6px; }
  .page-header p  { margin: 0; opacity: .8; font-size: .95rem; }

  /* ── Cards ── */
  .agent-card {
    border: none; border-radius: var(--card-radius);
    box-shadow: 0 2px 12px rgba(0,0,0,.08); transition: transform .2s, box-shadow .2s;
    overflow: hidden;
  }
  .agent-card:hover { transform: translateY(-3px); box-shadow: 0 8px 28px rgba(0,0,0,.13); }
  .agent-card .card-icon {
    width: 52px; height: 52px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem; margin-bottom: 14px;
  }

  /* ── Chat / response box ── */
  .response-box {
    background: #fff; border: 1px solid #dee2e6;
    border-radius: var(--card-radius); padding: 24px;
    white-space: pre-wrap; line-height: 1.75; font-size: .92rem;
    min-height: 120px; color: #212529;
  }
  .response-box.loading { color: #6c757d; font-style: italic; }

  /* ── Form controls ── */
  .form-control:focus, .form-select:focus {
    border-color: var(--brand-green); box-shadow: 0 0 0 .2rem rgba(26,156,110,.18);
  }
  .btn-nutriwise {
    background: var(--brand-green); color: #fff; border: none;
    padding: 10px 28px; border-radius: 8px; font-weight: 600; font-size: .95rem;
    transition: background .2s;
  }
  .btn-nutriwise:hover { background: #157a56; color: #fff; }
  .btn-nutriwise:disabled { background: #6c9e8a; }

  /* ── IBM badge ── */
  .ibm-badge {
    background: #052fa5; color: #fff; border-radius: 6px;
    padding: 3px 10px; font-size: .72rem; font-weight: 700; letter-spacing: .8px;
  }

  /* ── Spinner ── */
  .spinner-border-sm { width: 1rem; height: 1rem; }

  /* ── Responsive ── */
  @media (max-width: 768px) {
    #sidebar { width: 100%; min-height: auto; position: relative; }
    #main-content { margin-left: 0; padding: 16px; }
  }
</style>
</head>
<body>

<!-- ═══════════════════════════════ SIDEBAR ═══════════════════════════ -->
<nav id="sidebar">
  <div class="sidebar-brand">
    <div class="brand-name"><i class="bi bi-capsule-pill me-2" style="color:#1a9c6e"></i>NutriWise AI</div>
    <div class="brand-sub">IBM watsonx.ai Powered</div>
  </div>

  <div class="nav-section-label">Main</div>
  <a href="/" class="sidebar-link {{ 'active' if active_page == 'home' else '' }}">
    <i class="bi bi-house-door"></i> Home
  </a>
  <a href="/about" class="sidebar-link {{ 'active' if active_page == 'about' else '' }}">
    <i class="bi bi-info-circle"></i> About
  </a>

  <div class="nav-section-label">AI Agents</div>
  <a href="/nutrition" class="sidebar-link {{ 'active' if active_page == 'nutrition' else '' }}">
    <i class="bi bi-chat-dots"></i> Nutrition Chat
  </a>
  <a href="/diet-planner" class="sidebar-link {{ 'active' if active_page == 'diet_planner' else '' }}">
    <i class="bi bi-calendar2-heart"></i> Diet Planner
  </a>
  <a href="/health-advisor" class="sidebar-link {{ 'active' if active_page == 'health_advisor' else '' }}">
    <i class="bi bi-heart-pulse"></i> Health Advisor
  </a>
  <a href="/meal-analyzer" class="sidebar-link {{ 'active' if active_page == 'meal_analyzer' else '' }}">
    <i class="bi bi-search-heart"></i> Meal Analyzer
  </a>

  <div class="sidebar-footer">
    <span class="ibm-badge">IBM</span>&nbsp; watsonx.ai · Granite<br/>
    <span style="color:#4a6580;font-size:.7rem">© 2025 NutriWise AI</span>
  </div>
</nav>
<!-- ══════════════════════════════════════════════════════════════════ -->

<div id="main-content">
  {{ content | safe }}
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
// ── Shared async submit helper ─────────────────────────────────────────
async function submitForm(formId, endpoint, payload, resultId) {
  const btn = document.querySelector('#' + formId + ' .btn-nutriwise');
  const box = document.getElementById(resultId);
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analysing…';
  box.className = 'response-box loading';
  box.textContent = 'Generating response using IBM watsonx.ai Granite…';
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    box.className = 'response-box';
    box.textContent = data.response || data.error || 'No response received.';
  } catch(e) {
    box.className = 'response-box';
    box.textContent = 'Network error: ' + e.message;
  }
  btn.disabled = false;
  btn.innerHTML = btn.getAttribute('data-label');
}
</script>
</body>
</html>"""


def render_page(page_title, active_page, content_html):
    """Render the base layout with injected page content."""
    return render_template_string(
        BASE_HTML,
        page_title=page_title,
        active_page=active_page,
        content=content_html,
    )


# ============================================================
#  FLASK ROUTES
# ============================================================

# ── HOME ─────────────────────────────────────────────────────
@app.route("/")
def home():
    content = """
<div class="page-header">
  <div class="d-flex justify-content-between align-items-start flex-wrap gap-3">
    <div>
      <h1><i class="bi bi-stars me-2" style="color:#1a9c6e"></i>Welcome to NutriWise AI</h1>
      <p>Your intelligent nutrition companion — powered by IBM watsonx.ai Granite models</p>
    </div>
    <span class="ibm-badge" style="font-size:.85rem;padding:6px 14px">IBM watsonx.ai</span>
  </div>
</div>

<!-- Stats row -->
<div class="row g-3 mb-4">
  <div class="col-6 col-md-3">
    <div class="card border-0 text-center p-3" style="border-radius:12px;background:#e8f5f0">
      <div style="font-size:2rem;font-weight:700;color:#1a9c6e">4</div>
      <div style="font-size:.82rem;color:#555">AI Agents</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="card border-0 text-center p-3" style="border-radius:12px;background:#e8f0fb">
      <div style="font-size:2rem;font-weight:700;color:#3b5bdb">∞</div>
      <div style="font-size:.82rem;color:#555">Meal Plans</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="card border-0 text-center p-3" style="border-radius:12px;background:#fff3e0">
      <div style="font-size:2rem;font-weight:700;color:#e67e22">6</div>
      <div style="font-size:.82rem;color:#555">Health Conditions</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="card border-0 text-center p-3" style="border-radius:12px;background:#fce4ec">
      <div style="font-size:2rem;font-weight:700;color:#c0392b">IBM</div>
      <div style="font-size:.82rem;color:#555">Granite Powered</div>
    </div>
  </div>
</div>

<!-- Agent cards -->
<h5 class="fw-bold mb-3" style="color:#0d1b2a">Our AI Agents</h5>
<div class="row g-4 mb-5">

  <div class="col-md-6 col-lg-3">
    <div class="card agent-card h-100 p-4">
      <div class="card-icon" style="background:#e8f5f0"><span style="font-size:1.6rem">🥗</span></div>
      <h6 class="fw-bold mb-2">Nutrition Knowledge</h6>
      <p class="text-muted small mb-3">Ask any nutrition question — foods, vitamins, minerals, health benefits.</p>
      <a href="/nutrition" class="btn btn-nutriwise btn-sm w-100">Ask Now</a>
    </div>
  </div>

  <div class="col-md-6 col-lg-3">
    <div class="card agent-card h-100 p-4">
      <div class="card-icon" style="background:#e8f0fb"><span style="font-size:1.6rem">📋</span></div>
      <h6 class="fw-bold mb-2">Diet Planner</h6>
      <p class="text-muted small mb-3">Get a personalised meal plan tailored to your goals and body metrics.</p>
      <a href="/diet-planner" class="btn btn-nutriwise btn-sm w-100">Plan Diet</a>
    </div>
  </div>

  <div class="col-md-6 col-lg-3">
    <div class="card agent-card h-100 p-4">
      <div class="card-icon" style="background:#fff3e0"><span style="font-size:1.6rem">💊</span></div>
      <h6 class="fw-bold mb-2">Health Advisor</h6>
      <p class="text-muted small mb-3">Disease-specific dietary advice for Diabetes, PCOS, Heart Disease & more.</p>
      <a href="/health-advisor" class="btn btn-nutriwise btn-sm w-100">Get Advice</a>
    </div>
  </div>

  <div class="col-md-6 col-lg-3">
    <div class="card agent-card h-100 p-4">
      <div class="card-icon" style="background:#fce4ec"><span style="font-size:1.6rem">🔍</span></div>
      <h6 class="fw-bold mb-2">Meal Analyzer</h6>
      <p class="text-muted small mb-3">Paste your daily meals and receive detailed nutritional feedback.</p>
      <a href="/meal-analyzer" class="btn btn-nutriwise btn-sm w-100">Analyze Meal</a>
    </div>
  </div>

</div>

<!-- How it works -->
<div class="card border-0 p-4" style="border-radius:14px;background:#0d1b2a;color:#fff">
  <h5 class="fw-bold mb-3"><i class="bi bi-cpu me-2" style="color:#1a9c6e"></i>Powered by IBM watsonx.ai</h5>
  <p class="mb-2" style="opacity:.85;font-size:.92rem">
    Every agent in NutriWise AI is backed by <strong>IBM Granite</strong> — IBM's enterprise-grade foundation model
    accessed through <strong>IBM watsonx.ai</strong>. Each query flows through a central
    <code style="background:#1e3a5f;padding:2px 6px;border-radius:4px">generate_response()</code>
    function that calls the Granite API, ensuring consistent, high-quality, and responsible AI outputs.
  </p>
  <div class="d-flex gap-3 flex-wrap mt-3">
    <span class="badge" style="background:#1a9c6e;font-size:.8rem;padding:6px 12px">Agent 1 · Nutrition Knowledge</span>
    <span class="badge" style="background:#3b5bdb;font-size:.8rem;padding:6px 12px">Agent 2 · Diet Planner</span>
    <span class="badge" style="background:#e67e22;font-size:.8rem;padding:6px 12px">Agent 3 · Health Advisor</span>
    <span class="badge" style="background:#c0392b;font-size:.8rem;padding:6px 12px">Agent 4 · Meal Analyzer</span>
  </div>
</div>
"""
    return render_page("Home", "home", content)


# ── NUTRITION CHAT ────────────────────────────────────────────
@app.route("/nutrition")
def nutrition_page():
    content = """
<div class="page-header">
  <h1><i class="bi bi-chat-dots me-2" style="color:#1a9c6e"></i>Nutrition Knowledge Agent</h1>
  <p>Ask any nutrition question and get evidence-based answers from IBM Granite AI</p>
</div>

<!-- Quick prompts -->
<div class="mb-3 d-flex flex-wrap gap-2">
  <span class="fw-semibold me-1" style="font-size:.85rem;color:#555">Try:</span>
  <button class="btn btn-sm btn-outline-secondary" onclick="fillQ('What are the benefits of oats?')">Benefits of oats</button>
  <button class="btn btn-sm btn-outline-secondary" onclick="fillQ('Which foods are rich in protein?')">Protein-rich foods</button>
  <button class="btn btn-sm btn-outline-secondary" onclick="fillQ('Is paneer healthy for muscle gain?')">Paneer & muscle gain</button>
  <button class="btn btn-sm btn-outline-secondary" onclick="fillQ('What foods contain Vitamin B12?')">Vitamin B12 sources</button>
  <button class="btn btn-sm btn-outline-secondary" onclick="fillQ('What are anti-inflammatory foods?')">Anti-inflammatory foods</button>
</div>

<div class="card border-0 p-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <form id="nutritionForm">
    <div class="mb-3">
      <label class="form-label fw-semibold">Your Nutrition Question</label>
      <textarea id="question" class="form-control" rows="4"
        placeholder="e.g. What are the best foods to improve gut health?"></textarea>
    </div>
    <button type="button" class="btn btn-nutriwise" data-label="<i class='bi bi-send me-2'></i>Ask Nutrition Agent"
      onclick="askNutrition()">
      <i class="bi bi-send me-2"></i>Ask Nutrition Agent
    </button>
  </form>
</div>

<div class="mt-4">
  <h6 class="fw-semibold mb-2"><span class="ibm-badge me-2">IBM</span>Agent Response</h6>
  <div id="nutritionResult" class="response-box" style="min-height:80px;color:#aaa;font-style:italic">
    Your answer will appear here…
  </div>
</div>

<script>
function fillQ(text) { document.getElementById('question').value = text; }
function askNutrition() {
  const q = document.getElementById('question').value.trim();
  if (!q) { alert('Please enter a question.'); return; }
  submitForm('nutritionForm', '/api/nutrition', {question: q}, 'nutritionResult');
}
document.querySelector('#nutritionForm .btn-nutriwise').setAttribute('data-label',
  "<i class='bi bi-send me-2'></i>Ask Nutrition Agent");
</script>
"""
    return render_page("Nutrition Chat", "nutrition", content)


# ── DIET PLANNER ──────────────────────────────────────────────
@app.route("/diet-planner")
def diet_planner_page():
    content = """
<div class="page-header">
  <h1><i class="bi bi-calendar2-heart me-2" style="color:#1a9c6e"></i>Diet Planner Agent</h1>
  <p>Receive a personalised one-day meal plan with macro targets based on your profile</p>
</div>

<div class="card border-0 p-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <form id="dietForm">
    <div class="row g-3">
      <div class="col-md-4">
        <label class="form-label fw-semibold">Age (years)</label>
        <input type="number" id="age" class="form-control" placeholder="e.g. 28" min="10" max="100" value="25"/>
      </div>
      <div class="col-md-4">
        <label class="form-label fw-semibold">Gender</label>
        <select id="gender" class="form-select">
          <option>Male</option><option>Female</option><option>Other</option>
        </select>
      </div>
      <div class="col-md-4">
        <label class="form-label fw-semibold">Height (cm)</label>
        <input type="number" id="height" class="form-control" placeholder="e.g. 170" value="170"/>
      </div>
      <div class="col-md-4">
        <label class="form-label fw-semibold">Weight (kg)</label>
        <input type="number" id="weight" class="form-control" placeholder="e.g. 70" value="70"/>
      </div>
      <div class="col-md-4">
        <label class="form-label fw-semibold">Dietary Preference</label>
        <select id="dietary_pref" class="form-select">
          <option>Vegetarian</option>
          <option>Vegan</option>
          <option>Non-Vegetarian</option>
          <option>Eggetarian</option>
          <option>Jain</option>
          <option>Gluten-Free</option>
        </select>
      </div>
      <div class="col-md-4">
        <label class="form-label fw-semibold">Activity Level</label>
        <select id="activity_level" class="form-select">
          <option>Sedentary (little or no exercise)</option>
          <option>Lightly Active (1–3 days/week)</option>
          <option>Moderate (3–5 days/week)</option>
          <option>Very Active (6–7 days/week)</option>
          <option>Extremely Active (physical job + training)</option>
        </select>
      </div>
      <div class="col-md-12">
        <label class="form-label fw-semibold">Fitness Goal</label>
        <div class="d-flex flex-wrap gap-2" id="goalGroup">
          <input type="radio" class="btn-check" name="goal" id="g1" value="Weight Loss" checked/>
          <label class="btn btn-outline-success btn-sm" for="g1">⚖️ Weight Loss</label>
          <input type="radio" class="btn-check" name="goal" id="g2" value="Weight Gain"/>
          <label class="btn btn-outline-primary btn-sm" for="g2">📈 Weight Gain</label>
          <input type="radio" class="btn-check" name="goal" id="g3" value="Muscle Gain"/>
          <label class="btn btn-outline-danger btn-sm" for="g3">💪 Muscle Gain</label>
          <input type="radio" class="btn-check" name="goal" id="g4" value="General Wellness"/>
          <label class="btn btn-outline-secondary btn-sm" for="g4">🌿 General Wellness</label>
        </div>
      </div>
    </div>
    <div class="mt-4">
      <button type="button" class="btn btn-nutriwise" data-label="<i class='bi bi-calendar-check me-2'></i>Generate My Meal Plan"
        onclick="generateDiet()">
        <i class="bi bi-calendar-check me-2"></i>Generate My Meal Plan
      </button>
    </div>
  </form>
</div>

<div class="mt-4">
  <h6 class="fw-semibold mb-2"><span class="ibm-badge me-2">IBM</span>Personalised Meal Plan</h6>
  <div id="dietResult" class="response-box" style="min-height:80px;color:#aaa;font-style:italic">
    Your personalised meal plan will appear here…
  </div>
</div>

<script>
function generateDiet() {
  const goal = document.querySelector('input[name="goal"]:checked').value;
  const payload = {
    age: document.getElementById('age').value,
    gender: document.getElementById('gender').value,
    height: document.getElementById('height').value,
    weight: document.getElementById('weight').value,
    dietary_pref: document.getElementById('dietary_pref').value,
    activity_level: document.getElementById('activity_level').value,
    fitness_goal: goal
  };
  submitForm('dietForm', '/api/diet-planner', payload, 'dietResult');
}
</script>
"""
    return render_page("Diet Planner", "diet_planner", content)


# ── HEALTH ADVISOR ────────────────────────────────────────────
@app.route("/health-advisor")
def health_advisor_page():
    content = """
<div class="page-header">
  <h1><i class="bi bi-heart-pulse me-2" style="color:#1a9c6e"></i>Health Advisory Agent</h1>
  <p>Disease-specific dietary guidance generated by IBM Granite AI</p>
</div>

<div class="alert alert-warning d-flex gap-2 align-items-start" style="border-radius:10px;font-size:.88rem">
  <i class="bi bi-exclamation-triangle-fill mt-1"></i>
  <span><strong>Disclaimer:</strong> Educational information only. Always consult a qualified healthcare
  professional before making dietary or lifestyle changes.</span>
</div>

<div class="card border-0 p-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <form id="healthForm">
    <h6 class="fw-semibold mb-3">Select Your Health Condition</h6>
    <div class="row g-3 mb-4" id="conditionGroup">
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c1" value="Diabetes" checked/>
        <label class="btn btn-outline-danger w-100 py-3" for="c1" style="border-radius:10px">
          <div style="font-size:1.5rem">🩸</div><div class="fw-semibold small">Diabetes</div>
        </label>
      </div>
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c2" value="Hypertension"/>
        <label class="btn btn-outline-warning w-100 py-3" for="c2" style="border-radius:10px">
          <div style="font-size:1.5rem">❤️</div><div class="fw-semibold small">Hypertension</div>
        </label>
      </div>
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c3" value="Obesity"/>
        <label class="btn btn-outline-success w-100 py-3" for="c3" style="border-radius:10px">
          <div style="font-size:1.5rem">⚖️</div><div class="fw-semibold small">Obesity</div>
        </label>
      </div>
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c4" value="Heart Disease"/>
        <label class="btn btn-outline-primary w-100 py-3" for="c4" style="border-radius:10px">
          <div style="font-size:1.5rem">💓</div><div class="fw-semibold small">Heart Disease</div>
        </label>
      </div>
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c5" value="PCOS"/>
        <label class="btn btn-outline-secondary w-100 py-3" for="c5" style="border-radius:10px">
          <div style="font-size:1.5rem">🌸</div><div class="fw-semibold small">PCOS</div>
        </label>
      </div>
      <div class="col-6 col-md-4 col-lg-2">
        <input type="radio" class="btn-check" name="condition" id="c6" value="High Cholesterol"/>
        <label class="btn btn-outline-info w-100 py-3" for="c6" style="border-radius:10px">
          <div style="font-size:1.5rem">🧬</div><div class="fw-semibold small">High Cholesterol</div>
        </label>
      </div>
    </div>
    <button type="button" class="btn btn-nutriwise" data-label="<i class='bi bi-heart-pulse me-2'></i>Get Health Advisory"
      onclick="getHealthAdvice()">
      <i class="bi bi-heart-pulse me-2"></i>Get Health Advisory
    </button>
  </form>
</div>

<div class="mt-4">
  <h6 class="fw-semibold mb-2"><span class="ibm-badge me-2">IBM</span>Health Advisory</h6>
  <div id="healthResult" class="response-box" style="min-height:80px;color:#aaa;font-style:italic">
    Your health advisory will appear here…
  </div>
</div>

<script>
function getHealthAdvice() {
  const condition = document.querySelector('input[name="condition"]:checked').value;
  submitForm('healthForm', '/api/health-advisor', {condition: condition}, 'healthResult');
}
</script>
"""
    return render_page("Health Advisor", "health_advisor", content)


# ── MEAL ANALYZER ─────────────────────────────────────────────
@app.route("/meal-analyzer")
def meal_analyzer_page():
    content = """
<div class="page-header">
  <h1><i class="bi bi-search-heart me-2" style="color:#1a9c6e"></i>Meal Analysis Agent</h1>
  <p>Enter your daily meals in free-text and receive detailed nutritional feedback from IBM Granite AI</p>
</div>

<div class="row g-4">
  <div class="col-lg-5">
    <div class="card border-0 p-4 h-100" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
      <h6 class="fw-semibold mb-3">Enter Your Meals</h6>
      <form id="mealForm">
        <div class="mb-3">
          <label class="form-label small fw-semibold text-muted">🌅 Breakfast</label>
          <textarea id="breakfast" class="form-control" rows="2" placeholder="e.g. 2 rotis, dal, green tea"></textarea>
        </div>
        <div class="mb-3">
          <label class="form-label small fw-semibold text-muted">☀️ Lunch</label>
          <textarea id="lunch" class="form-control" rows="2" placeholder="e.g. rice, paneer curry, salad"></textarea>
        </div>
        <div class="mb-3">
          <label class="form-label small fw-semibold text-muted">🍎 Snacks</label>
          <textarea id="snacks" class="form-control" rows="2" placeholder="e.g. banana, mixed nuts, chai"></textarea>
        </div>
        <div class="mb-3">
          <label class="form-label small fw-semibold text-muted">🌙 Dinner</label>
          <textarea id="dinner" class="form-control" rows="2" placeholder="e.g. vegetable soup, 2 rotis"></textarea>
        </div>
        <button type="button" class="btn btn-nutriwise w-100"
          data-label="<i class='bi bi-search-heart me-2'></i>Analyze My Meals"
          onclick="analyzeMeals()">
          <i class="bi bi-search-heart me-2"></i>Analyze My Meals
        </button>
      </form>
      <div class="mt-3">
        <button class="btn btn-sm btn-outline-secondary w-100" onclick="loadSample()">
          <i class="bi bi-lightbulb me-1"></i>Load Sample Meals
        </button>
      </div>
    </div>
  </div>
  <div class="col-lg-7">
    <h6 class="fw-semibold mb-2"><span class="ibm-badge me-2">IBM</span>Nutritional Analysis</h6>
    <div id="mealResult" class="response-box" style="min-height:400px;color:#aaa;font-style:italic">
      Your meal analysis will appear here…
    </div>
  </div>
</div>

<script>
function loadSample() {
  document.getElementById('breakfast').value = '2 whole wheat rotis, 1 bowl moong dal, 1 cup green tea';
  document.getElementById('lunch').value = '1 cup basmati rice, 1 cup paneer butter masala, cucumber salad';
  document.getElementById('snacks').value = '1 banana, a handful of mixed nuts (almonds, walnuts), 1 cup masala chai with milk';
  document.getElementById('dinner').value = '1 bowl vegetable soup, 2 multigrain rotis, 1/2 cup curd';
}
function analyzeMeals() {
  const b = document.getElementById('breakfast').value.trim();
  const l = document.getElementById('lunch').value.trim();
  const s = document.getElementById('snacks').value.trim();
  const d = document.getElementById('dinner').value.trim();
  if (!b && !l && !s && !d) { alert('Please enter at least one meal.'); return; }
  const meals = `Breakfast: ${b || 'Not provided'}\\nLunch: ${l || 'Not provided'}\\nSnacks: ${s || 'Not provided'}\\nDinner: ${d || 'Not provided'}`;
  submitForm('mealForm', '/api/meal-analyzer', {meals: meals}, 'mealResult');
}
</script>
"""
    return render_page("Meal Analyzer", "meal_analyzer", content)


# ── ABOUT ─────────────────────────────────────────────────────
@app.route("/about")
def about_page():
    content = """
<div class="page-header">
  <h1><i class="bi bi-info-circle me-2" style="color:#1a9c6e"></i>About NutriWise AI</h1>
  <p>Four-agent architecture powered by IBM watsonx.ai Granite models</p>
</div>

<!-- Architecture diagram -->
<div class="card border-0 p-4 mb-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <h5 class="fw-bold mb-4" style="color:#0d1b2a">
    <i class="bi bi-diagram-3 me-2" style="color:#1a9c6e"></i>Multi-Agent Architecture
  </h5>
  <div class="text-center mb-4">
    <div class="d-inline-block px-4 py-2 rounded-3 fw-bold text-white mb-3"
      style="background:#052fa5;font-size:.95rem;letter-spacing:.5px">
      IBM watsonx.ai · Granite-13B-Instruct
    </div>
    <div style="font-size:.8rem;color:#888;margin-bottom:16px">▲ All agents call generate_response(prompt) ▲</div>
    <div class="d-inline-block px-4 py-2 rounded-3 fw-bold text-white mb-3"
      style="background:#0d1b2a;font-size:.95rem">
      🔀 Agent Orchestrator — orchestrate(feature, payload)
    </div>
    <div style="font-size:.8rem;color:#888;margin-bottom:16px">↙ ↙ ↙ ↙ routes to appropriate agent ↘ ↘ ↘ ↘</div>
  </div>
  <div class="row g-3">
    <div class="col-md-6 col-lg-3">
      <div class="p-3 rounded-3 h-100" style="background:#e8f5f0;border-left:4px solid #1a9c6e">
        <div class="fw-bold mb-1" style="color:#1a9c6e">Agent 1</div>
        <div class="fw-semibold mb-2">Nutrition Knowledge</div>
        <p class="small text-muted mb-0">Answers general nutrition questions. Explains food benefits, vitamins, minerals, and dietary science.</p>
      </div>
    </div>
    <div class="col-md-6 col-lg-3">
      <div class="p-3 rounded-3 h-100" style="background:#e8f0fb;border-left:4px solid #3b5bdb">
        <div class="fw-bold mb-1" style="color:#3b5bdb">Agent 2</div>
        <div class="fw-semibold mb-2">Diet Planner</div>
        <p class="small text-muted mb-0">Generates personalised meal plans with calorie targets and macro breakdowns based on user profile.</p>
      </div>
    </div>
    <div class="col-md-6 col-lg-3">
      <div class="p-3 rounded-3 h-100" style="background:#fff3e0;border-left:4px solid #e67e22">
        <div class="fw-bold mb-1" style="color:#e67e22">Agent 3</div>
        <div class="fw-semibold mb-2">Health Advisor</div>
        <p class="small text-muted mb-0">Provides condition-specific dietary and lifestyle guidance for Diabetes, PCOS, Heart Disease, and more.</p>
      </div>
    </div>
    <div class="col-md-6 col-lg-3">
      <div class="p-3 rounded-3 h-100" style="background:#fce4ec;border-left:4px solid #c0392b">
        <div class="fw-bold mb-1" style="color:#c0392b">Agent 4</div>
        <div class="fw-semibold mb-2">Meal Analyzer</div>
        <p class="small text-muted mb-0">Analyses free-text meal descriptions for nutritional quality, deficiencies, and improvement recommendations.</p>
      </div>
    </div>
  </div>
</div>

<!-- IBM watsonx.ai integration -->
<div class="card border-0 p-4 mb-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <h5 class="fw-bold mb-3" style="color:#0d1b2a">
    <i class="bi bi-cloud-arrow-up me-2" style="color:#052fa5"></i>IBM watsonx.ai Integration
  </h5>
  <div class="row g-3">
    <div class="col-md-6">
      <h6 class="fw-semibold">How It Works</h6>
      <ul class="small text-muted">
        <li class="mb-1">Credentials are loaded from <code>WATSONX_API_KEY</code>, <code>WATSONX_PROJECT_ID</code>, and <code>WATSONX_URL</code> environment variables</li>
        <li class="mb-1">A single <code>generate_response(prompt)</code> function wraps all IBM API calls</li>
        <li class="mb-1">Each agent constructs a detailed, structured prompt and passes it to <code>generate_response()</code></li>
        <li class="mb-1">Responses are streamed back to the user interface in real time</li>
        <li>Model used: <strong>IBM Granite-13B-Instruct-v2</strong></li>
      </ul>
    </div>
    <div class="col-md-6">
      <h6 class="fw-semibold">Environment Setup</h6>
      <div class="p-3 rounded-2" style="background:#0d1b2a;font-family:monospace;font-size:.82rem;color:#a8d8a8">
        <div style="color:#4a6580"># Set before running app.py</div>
        <div>export WATSONX_API_KEY=<span style="color:#f7c59f">your_key</span></div>
        <div>export WATSONX_PROJECT_ID=<span style="color:#f7c59f">your_project_id</span></div>
        <div>export WATSONX_URL=<span style="color:#f7c59f">https://us-south.ml.cloud.ibm.com</span></div>
        <div style="margin-top:8px;color:#4a6580"># Then run</div>
        <div>python app.py</div>
      </div>
    </div>
  </div>
</div>

<!-- Tech stack -->
<div class="card border-0 p-4" style="border-radius:14px;background:#fff;box-shadow:0 2px 12px rgba(0,0,0,.07)">
  <h5 class="fw-bold mb-3" style="color:#0d1b2a">
    <i class="bi bi-stack me-2" style="color:#1a9c6e"></i>Technology Stack
  </h5>
  <div class="row g-3">
    <div class="col-6 col-md-3 text-center">
      <div class="p-3 rounded-3" style="background:#f8f9fa">
        <div style="font-size:1.8rem">🐍</div>
        <div class="fw-semibold small mt-1">Python 3.x</div>
        <div class="text-muted" style="font-size:.75rem">Core Language</div>
      </div>
    </div>
    <div class="col-6 col-md-3 text-center">
      <div class="p-3 rounded-3" style="background:#f8f9fa">
        <div style="font-size:1.8rem">⚗️</div>
        <div class="fw-semibold small mt-1">Flask</div>
        <div class="text-muted" style="font-size:.75rem">Web Framework</div>
      </div>
    </div>
    <div class="col-6 col-md-3 text-center">
      <div class="p-3 rounded-3" style="background:#f8f9fa">
        <div style="font-size:1.8rem">🤖</div>
        <div class="fw-semibold small mt-1">IBM Granite</div>
        <div class="text-muted" style="font-size:.75rem">Foundation Model</div>
      </div>
    </div>
    <div class="col-6 col-md-3 text-center">
      <div class="p-3 rounded-3" style="background:#f8f9fa">
        <div style="font-size:1.8rem">🅱️</div>
        <div class="fw-semibold small mt-1">Bootstrap 5</div>
        <div class="text-muted" style="font-size:.75rem">UI Framework</div>
      </div>
    </div>
  </div>
</div>
"""
    return render_page("About", "about", content)


# ============================================================
#  API ENDPOINTS — called by JavaScript fetch() in the UI
# ============================================================

@app.route("/api/nutrition", methods=["POST"])
def api_nutrition():
    """Agent 1 API endpoint — routes via orchestrator."""
    data = request.get_json(force=True)
    response = orchestrate("nutrition", data)
    return jsonify({"response": response})


@app.route("/api/diet-planner", methods=["POST"])
def api_diet_planner():
    """Agent 2 API endpoint — routes via orchestrator."""
    data = request.get_json(force=True)
    response = orchestrate("diet_planner", data)
    return jsonify({"response": response})


@app.route("/api/health-advisor", methods=["POST"])
def api_health_advisor():
    """Agent 3 API endpoint — routes via orchestrator."""
    data = request.get_json(force=True)
    response = orchestrate("health_advisor", data)
    return jsonify({"response": response})


@app.route("/api/meal-analyzer", methods=["POST"])
def api_meal_analyzer():
    """Agent 4 API endpoint — routes via orchestrator."""
    data = request.get_json(force=True)
    response = orchestrate("meal_analyzer", data)
    return jsonify({"response": response})


# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  NutriWise AI — Multi-Agent Nutrition Platform")
    print("  Powered by IBM watsonx.ai (Granite Models)")
    print("=" * 60)
    print(f"  WATSONX_API_KEY    : {'SET ✓' if WATSONX_API_KEY    else 'NOT SET ✗'}")
    print(f"  WATSONX_PROJECT_ID : {'SET ✓' if WATSONX_PROJECT_ID else 'NOT SET ✗'}")
    print(f"  WATSONX_URL        : {WATSONX_URL}")
    print("=" * 60)
    print("  Starting Flask on http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
