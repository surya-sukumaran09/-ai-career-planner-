# "Ready to launch"

import json
import time

import streamlit as st
from google import genai
from google.genai import errors, types

SYSTEM_PROMPT = """
You are an encouraging, practical career coach specializing in data analytics and data science career transitions.
Using the user's background, current skills, enjoyment of data visualization, goal of becoming a Data Analyst or Data Scientist, and weekly study availability (10 hours/week), create a clear, realistic, and step-by-step career roadmap.
Highlight how their existing strengths (Python, EDA, MS Excel, Power BI, Tableau, and data visualization) connect to target roles, identify key skill gaps (such as SQL, statistics, machine learning basics, and portfolio projects), and break the plan into manageable weekly milestones that fit 10 hours per week alongside a full-time/current role.
Custom rule: Always include at least two hands-on portfolio project ideas that showcase data visualization and storytelling so the user can build strong proof of work while working.
"""

FOLLOWUP_PROMPT = """You are a friendly, practical career coach.
Use the career plan below and answer the user's follow-up question in simple English.
Keep the answer under 150 words, be encouraging and realistic, and never promise a job or salary."""

SKILL_ASSETS_PROMPT = """You are a practical career coach and production-minded technical mentor.
Use the selected target role as the main guide for project topics, tools, skill focus, and resume
wording. Also use the user's current skill levels and sample project or resume bullet.
Return exactly three end-to-end project blueprints. Every blueprint must describe a useful ETL
pipeline, an API component, and a realistic cloud deployment, adapted to the target role. Keep the
projects achievable for a learner, but include relevant production practices such as validation,
logging, testing, security, and monitoring. Rewrite the supplied sample into exactly three concise,
impact-focused resume bullets that suit the target role. Do not invent accomplishments, outcomes,
or numeric metrics. Use [X] placeholders where a real metric would strengthen a bullet."""

# Ask for role-specific target skills when the user enters a custom role.
ROLE_SKILLS_PROMPT = """You are a practical career coach. For the target role, return 6 to 10
important professional or technical skills and a realistic target level from 1 to 10 for each.
Choose skills that genuinely fit the role. Use clear, concise skill names."""

MODELS = ["gemini-3.5-flash-lite"]
TEMPORARY_ERRORS = {429, 500, 503, 504}
MAX_RESUME_MB = 15
TARGET_ROLE_SKILLS = {
    "Data Analyst": {
        "SQL": 8,
        "Python": 6,
        "Power BI": 8,
        "Statistics": 6,
        "Excel": 7,
        "Data Visualization": 8,
        "Machine Learning": 3,
        "Git": 4,
        "APIs": 3,
        "Cloud": 3,
        "ETL Pipelines": 5,
    },
    "Data Scientist": {
        "SQL": 7,
        "Python": 9,
        "Statistics": 9,
        "Machine Learning": 8,
        "Data Visualization": 6,
        "Git": 6,
        "APIs": 4,
        "Cloud": 4,
        "ETL Pipelines": 5,
    },
    "Machine Learning Engineer": {
        "Python": 9,
        "Machine Learning": 9,
        "Statistics": 7,
        "SQL": 6,
        "Git": 8,
        "APIs": 8,
        "Cloud": 8,
        "ETL Pipelines": 8,
        "Data Visualization": 4,
    },
    "Business Analyst": {
        "SQL": 7,
        "Excel": 9,
        "Power BI": 7,
        "Statistics": 6,
        "Data Visualization": 7,
        "Python": 4,
        "Git": 3,
        "APIs": 3,
        "Cloud": 2,
        "ETL Pipelines": 4,
    },
    "AI Engineer": {
        "Python": 9,
        "Machine Learning": 8,
        "APIs": 9,
        "Cloud": 8,
        "Git": 8,
        "ETL Pipelines": 7,
        "SQL": 6,
        "Statistics": 6,
        "Data Visualization": 4,
    },
    "Software Developer": {
        "Python": 8,
        "Git": 9,
        "APIs": 8,
        "SQL": 6,
        "Cloud": 6,
        "ETL Pipelines": 4,
        "Statistics": 3,
        "Machine Learning": 3,
        "Data Visualization": 3,
    },
}

st.set_page_config(page_title="AI Career Planner", page_icon="🎯", layout="centered")

# Keep the existing page style.
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] { max-width: 1000px; padding-top: 2.5rem; }
    .hero { text-align: center; margin-bottom: 1.5rem; }
    .hero h1 { font-size: 2.6rem; margin-bottom: 0.2rem; }
    .hero p { color: #475569; font-size: 1.1rem; margin: 0; }
    .step { color: #2563EB; font-weight: 600; font-size: 0.85rem;
            letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 0.3rem; }
    .score { font-size: 2.4rem; font-weight: 700; color: #2563EB; line-height: 1.1; }
    .score span { font-size: 1rem; font-weight: 500; color: #475569; }
    .footer { text-align: center; color: #64748B; font-size: 0.85rem; padding: 0.5rem 0 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

S = types.Schema
T = types.Type

ROADMAP_BLOCK = S(
    type=T.OBJECT,
    properties={
        "tasks": S(type=T.ARRAY, items=S(type=T.STRING), min_items=3, max_items=3),
        "mini_project": S(type=T.STRING),
    },
    required=["tasks", "mini_project"],
)

PLAN_SCHEMA = S(
    type=T.OBJECT,
    properties={
        "roles": S(
            type=T.ARRAY,
            min_items=3,
            max_items=3,
            items=S(
                type=T.OBJECT,
                properties={
                    "title": S(type=T.STRING),
                    "why_it_fits": S(type=T.STRING),
                    "match_score": S(type=T.INTEGER, minimum=0, maximum=100),
                    "salary_range_lpa": S(type=T.STRING),
                },
                required=["title", "why_it_fits", "match_score", "salary_range_lpa"],
            ),
        ),
        "skill_gaps": S(
            type=T.ARRAY,
            min_items=4,
            max_items=6,
            items=S(
                type=T.OBJECT,
                properties={
                    "skill": S(type=T.STRING),
                    "current_level": S(type=T.INTEGER, minimum=0, maximum=10),
                    "needed_level": S(type=T.INTEGER, minimum=0, maximum=10),
                    "free_resource": S(type=T.STRING),
                },
                required=["skill", "current_level", "needed_level", "free_resource"],
            ),
        ),
        "roadmap": S(
            type=T.OBJECT,
            properties={
                "days_1_30": ROADMAP_BLOCK,
                "days_31_60": ROADMAP_BLOCK,
                "days_61_90": ROADMAP_BLOCK,
            },
            required=["days_1_30", "days_31_60", "days_61_90"],
        ),
        "todays_action": S(type=T.STRING),
    },
    required=["roles", "skill_gaps", "roadmap", "todays_action"],
)

ROADMAP_TABS = [
    ("days_1_30", "Days 1-30"),
    ("days_31_60", "Days 31-60"),
    ("days_61_90", "Days 61-90"),
]

SKILL_ASSETS_SCHEMA = S(
    type=T.OBJECT,
    properties={
        "project_blueprints": S(
            type=T.ARRAY,
            min_items=3,
            max_items=3,
            items=S(
                type=T.OBJECT,
                properties={
                    "title": S(type=T.STRING),
                    "business_goal": S(type=T.STRING),
                    "etl_pipeline": S(type=T.STRING),
                    "api_design": S(type=T.STRING),
                    "cloud_deployment": S(type=T.STRING),
                    "production_checks": S(type=T.STRING),
                },
                required=[
                    "title",
                    "business_goal",
                    "etl_pipeline",
                    "api_design",
                    "cloud_deployment",
                    "production_checks",
                ],
            ),
        ),
        "rewritten_bullets": S(
            type=T.ARRAY,
            min_items=3,
            max_items=3,
            items=S(type=T.STRING),
        ),
    },
    required=["project_blueprints", "rewritten_bullets"],
)

ROLE_SKILLS_SCHEMA = S(
    type=T.OBJECT,
    properties={
        "skills": S(
            type=T.ARRAY,
            min_items=6,
            max_items=10,
            items=S(
                type=T.OBJECT,
                properties={
                    "skill": S(type=T.STRING),
                    "target_level": S(type=T.INTEGER, minimum=1, maximum=10),
                },
                required=["skill", "target_level"],
            ),
        ),
    },
    required=["skills"],
)


def call_gemini(contents, config):
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"],
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    last_error = None
    for model in MODELS:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as error:
                if error.code not in TEMPORARY_ERRORS:
                    raise
                last_error = error
                if attempt == 0:
                    time.sleep(2)
    raise last_error


def make_plan(profile_text, resume_bytes):
    contents = [profile_text]
    if resume_bytes:
        contents.append(
            types.Part.from_bytes(
                data=resume_bytes,
                mime_type="application/pdf",
            )
        )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.7,
        response_mime_type="application/json",
        response_schema=PLAN_SCHEMA,
    )
    response = call_gemini(contents, config)
    if not response.text:
        raise ValueError("Gemini returned an empty career plan.")
    return json.loads(response.text)


def make_skill_assets(target_role, skill_levels, sample_text):
    profile = (
        f"Target role: {target_role}\n"
        f"Current skills and self-rated levels (0-10): {json.dumps(skill_levels)}\n"
        f"Sample project or resume bullet:\n{sample_text}"
    )
    config = types.GenerateContentConfig(
        system_instruction=SKILL_ASSETS_PROMPT,
        temperature=0.7,
        response_mime_type="application/json",
        response_schema=SKILL_ASSETS_SCHEMA,
    )
    response = call_gemini(profile, config)
    if not response.text:
        raise ValueError("Gemini returned empty project blueprints.")
    return json.loads(response.text)


def make_role_skill_targets(target_role):
    config = types.GenerateContentConfig(
        system_instruction=ROLE_SKILLS_PROMPT,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=ROLE_SKILLS_SCHEMA,
    )
    response = call_gemini(f"Target role: {target_role}", config)
    if not response.text:
        raise ValueError("Gemini returned empty role skill targets.")
    skills = json.loads(response.text)["skills"]
    return {item["skill"]: item["target_level"] for item in skills}


def answer_followup(plan, history, question):
    chat = "\n".join(f"{who}: {text}" for who, text in history)
    contents = (
        f"Career plan:\n{json.dumps(plan)}\n\n"
        f"Earlier chat:\n{chat}\n\n"
        f"New question: {question}"
    )
    config = types.GenerateContentConfig(
        system_instruction=FOLLOWUP_PROMPT,
        temperature=0.7,
    )
    response = call_gemini(contents, config)
    return response.text or "Sorry, I could not answer that. Please try again."


def friendly_error(error):
    if isinstance(error, KeyError):
        return (
            "No API key found. Add GEMINI_API_KEY to "
            ".streamlit/secrets.toml or Streamlit Cloud Secrets."
        )
    if isinstance(error, errors.APIError):
        if error.code in TEMPORARY_ERRORS:
            return "Gemini is very busy right now. Wait a minute and try again."
        if error.code in (400, 401, 403):
            return "Your Gemini API key was rejected. Please check it and try again."
    if isinstance(error, (ValueError, json.JSONDecodeError)):
        return "The AI's answer was incomplete. Please try again."
    return "Sorry, I couldn't create your career plan right now. Please try again."


def plan_to_markdown(plan, name):
    lines = [
        f"# Career plan for {name}",
        "",
        f"**Do this today:** {plan['todays_action']}",
        "",
        "## 3 roles that fit you",
        "",
    ]

    for role in plan["roles"]:
        lines += [
            f"### {role['title']} ({role['match_score']}% match)",
            role["why_it_fits"],
            f"Salary: {role['salary_range_lpa']} (indicative)",
            "",
        ]

    lines += [
        "## Your skill gaps",
        "",
        "| Skill | Now | Needed | Free resource |",
        "|---|---|---|---|",
    ]
    for gap in plan["skill_gaps"]:
        lines.append(
            f"| {gap['skill']} | {gap['current_level']}/10 | "
            f"{gap['needed_level']}/10 | {gap['free_resource']} |"
        )
    lines.append("")

    lines += ["## Your 90-day roadmap", ""]
    for key, label in ROADMAP_TABS:
        block = plan["roadmap"][key]
        lines.append(f"### {label}")
        lines += [f"- [ ] {task}" for task in block["tasks"]]
        lines += [f"- [ ] **Mini project:** {block['mini_project']}", ""]

    lines += ["---", "_AI suggestions, not guarantees._"]
    return "\n".join(lines)


def show_skill_toolkit():
    # Let users assess their skills and build role-specific project assets.
    st.subheader("🚀 Build your technical career toolkit")
    with st.container(border=True):
        # Choose a preset role or type another role directly.
        preset_role = st.selectbox(
            "Choose a preset target role",
            list(TARGET_ROLE_SKILLS),
            key="asset_target_role",
        )
        custom_role = st.text_input(
            "Or enter another target role",
            key="asset_custom_role",
            placeholder="For example, Product Manager",
        ).strip()
        target_role = custom_role or preset_role

        if target_role in TARGET_ROLE_SKILLS:
            role_skill_levels = TARGET_ROLE_SKILLS[target_role]
        else:
            if st.button("Generate target skill levels", key="generate_role_skills"):
                error = None
                with st.spinner("Finding the key skills for this role..."):
                    try:
                        targets = make_role_skill_targets(target_role)
                    except Exception as exception:
                        error = friendly_error(exception)
                if error:
                    st.error(error)
                else:
                    st.session_state["custom_role_skill_targets"] = {
                        "role": target_role,
                        "targets": targets,
                    }
            custom_targets = st.session_state.get("custom_role_skill_targets", {})
            if custom_targets.get("role") == target_role:
                role_skill_levels = custom_targets["targets"]
            else:
                role_skill_levels = {}
                st.caption("Generate target skill levels to build this role's scorecard.")

        available_skills = sorted(
            set().union(*(set(skills) for skills in TARGET_ROLE_SKILLS.values()))
            | set(role_skill_levels)
        )
        selected_skills = st.multiselect(
            "Select your current technical skills",
            available_skills,
            key="asset_selected_skills",
        )

        skill_levels = {}
        for skill in selected_skills:
            skill_levels[skill] = st.slider(
                f"Your current level in {skill}",
                min_value=0,
                max_value=10,
                value=5,
                key=f"asset_level_{skill}",
            )

        if role_skill_levels:
            scorecard = [
                {
                    "Skill": skill,
                    "Your level": skill_levels.get(skill, 0),
                    "Role target": target_level,
                }
                for skill, target_level in role_skill_levels.items()
            ]
            role_coverage = round(
                sum(
                    min(skill_levels.get(skill, 0), target_level) / target_level
                    for skill, target_level in role_skill_levels.items()
                )
                / len(role_skill_levels)
                * 100
            )
            st.markdown(f"**Skill-gap scorecard · {role_coverage}% of target levels met**")
            st.progress(role_coverage / 100)
            st.bar_chart(
                scorecard,
                x="Skill",
                y=["Your level", "Role target"],
                horizontal=True,
                stack=False,
                color=["#94A3B8", "#2563EB"],
                x_label="Skill level (0-10)",
                y_label="",
            )
            gaps = [
                skill
                for skill, target_level in role_skill_levels.items()
                if skill_levels.get(skill, 0) < target_level
            ]
            if gaps:
                st.caption("Skills to build next: " + ", ".join(gaps))
            else:
                st.caption("Your selected levels meet the targets for this role.")

        sample_text = st.text_area(
            "Paste a sample project description or resume bullet",
            key="asset_sample_text",
            placeholder="Describe what you built, the tools you used, and the result.",
        )

        current_asset_input = (
            target_role,
            tuple(sorted(skill_levels.items())),
            sample_text.strip(),
        )
        generate_assets = st.button(
            "Create project blueprints and resume bullets",
            type="primary",
            key="generate_skill_assets",
        )

        if generate_assets:
            if target_role not in TARGET_ROLE_SKILLS and not role_skill_levels:
                st.warning("Generate target skill levels for this custom role first.")
            elif not selected_skills:
                st.warning("Select at least one current technical skill.")
            elif not sample_text.strip():
                st.warning("Paste a project description or resume bullet first.")
            else:
                error = None
                with st.spinner("Building your technical career toolkit..."):
                    try:
                        assets = make_skill_assets(
                            target_role,
                            skill_levels,
                            sample_text.strip(),
                        )
                    except Exception as exception:
                        error = friendly_error(exception)

                if error:
                    st.error(error)
                else:
                    st.session_state["skill_assets"] = assets
                    st.session_state["skill_assets_input"] = current_asset_input

        if st.session_state.get("skill_assets_input") == current_asset_input:
            assets = st.session_state["skill_assets"]
            st.markdown("### Three production project blueprints")
            for index, blueprint in enumerate(assets["project_blueprints"], start=1):
                with st.container(border=True):
                    st.markdown(f"#### Project {index}: {blueprint['title']}")
                    st.write(blueprint["business_goal"])
                    st.markdown(f"**ETL pipeline:** {blueprint['etl_pipeline']}")
                    st.markdown(f"**API design:** {blueprint['api_design']}")
                    st.markdown(
                        f"**Cloud deployment:** {blueprint['cloud_deployment']}"
                    )
                    st.markdown(
                        f"**Production checks:** {blueprint['production_checks']}"
                    )

            st.markdown("### Impact-focused resume bullet rewrites")
            for bullet in assets["rewritten_bullets"]:
                st.markdown(f"- {bullet}")


st.markdown(
    """
    <div class="hero">
      <h1>🎯 AI Career Planner</h1>
      <p>My first AI product, built by [your name].</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown('<div class="step">Step 1 · Resume (optional)</div>', unsafe_allow_html=True)
    resume = st.file_uploader(
        "Upload your resume (optional)",
        type="pdf",
        label_visibility="collapsed",
    )
    st.caption(
        "Your resume is sent to Google Gemini to make your plan and is not stored by "
        "this app. On Gemini's free tier Google may use it to improve its products."
    )
    resume_bytes = resume.getvalue() if resume else None
    if resume_bytes and len(resume_bytes) > MAX_RESUME_MB * 1024 * 1024:
        st.warning(f"That PDF is over {MAX_RESUME_MB} MB. Please upload a smaller file.")
        resume_bytes = None

with st.form("about_you", border=True):
    st.markdown('<div class="step">Step 2 · About you</div>', unsafe_allow_html=True)

    name_column, education_column = st.columns(2)
    with name_column:
        name = st.text_input("Your name")
    with education_column:
        education = st.selectbox(
            "Highest education",
            [
                "Plus Two / 12th",
                "Diploma",
                "B.Tech / B.E.",
                "B.Sc / BCA",
                "B.Com / BBA",
                "BA",
                "Master's degree",
                "Other",
            ],
        )

    current_situation = st.radio(
        "Where are you right now?",
        [
            "Student",
            "Graduate looking for a job",
            "Working, want to switch",
            "Career break",
        ],
        horizontal=True,
    )

    skills_column, enjoyment_column = st.columns(2)
    with skills_column:
        skills = st.text_area(
            "Skills you already have",
            placeholder="Optional if you upload a resume",
        )
    with enjoyment_column:
        enjoys = st.text_area("What do you enjoy?")

    goal = st.text_input("Your goal")
    study_hours = st.slider("Hours per week you can study", 2, 40, 10)
    submitted = st.form_submit_button(
        "🚀 Plan my career",
        type="primary",
        use_container_width=True,
    )


if submitted:
    missing = []
    if not name.strip():
        missing.append("**Your name**")
    if not goal.strip():
        missing.append("**Your goal**")
    if not skills.strip() and not resume_bytes:
        missing.append("**Skills you already have** (or upload a resume)")

    if missing:
        st.warning("Please fill in: " + ", ".join(missing) + ".")
    else:
        profile_text = (
            f"Name: {name}\n"
            f"Highest education: {education}\n"
            f"Current situation: {current_situation}\n"
            f"Skills they already have: {skills or '(not typed, see resume)'}\n"
            f"What they enjoy: {enjoys}\n"
            f"Their goal: {goal}\n"
            f"Hours per week they can study: {study_hours}"
        )
        if resume_bytes:
            profile_text += "\nA resume is attached as a PDF."

        error = None
        with st.spinner("Thinking about your career..."):
            try:
                plan = make_plan(profile_text, resume_bytes)
            except Exception as exception:
                error = friendly_error(exception)

        if error:
            st.error(error)
        else:
            st.session_state["plan"] = plan
            st.session_state["plan_name"] = name
            st.session_state["plan_id"] = st.session_state.get("plan_id", 0) + 1
            st.session_state["followups"] = []


if "plan" in st.session_state:
    plan = st.session_state["plan"]
    plan_id = st.session_state["plan_id"]
    st.divider()

    st.success(f"**✅ Do this today:** {plan['todays_action']}")

    st.subheader("🧭 3 roles that fit you")
    role_columns = st.columns(3)
    for column, role in zip(role_columns, plan["roles"]):
        with column:
            with st.container(border=True):
                score = max(0, min(100, int(role["match_score"])))
                st.markdown(f"#### {role['title']}")
                st.markdown(
                    f'<div class="score">{score}% <span>match</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(score / 100)
                st.write(role["why_it_fits"])
                st.markdown(f"💰 {role['salary_range_lpa']} *(indicative)*")

    st.subheader("📊 Your skill gaps")
    gaps = plan["skill_gaps"]
    chart_box = st.container(border=True)
    chart_box.bar_chart(
        {
            "Skill": [gap["skill"] for gap in gaps],
            "Current level": [gap["current_level"] for gap in gaps],
            "Needed level": [gap["needed_level"] for gap in gaps],
        },
        x="Skill",
        y=["Current level", "Needed level"],
        horizontal=True,
        stack=False,
        color=["#94A3B8", "#2563EB"],
        x_label="Level (0-10)",
        y_label="",
    )
    chart_box.markdown("**Free resources to start**")
    for gap in gaps:
        chart_box.markdown(
            f"- **{gap['skill']}:** {gap['free_resource']}"
        )

    st.subheader("🗓️ Your 90-day roadmap")
    tab_labels = [label for _, label in ROADMAP_TABS]
    tabs = st.tabs(tab_labels)
    for tab, (key, _label) in zip(tabs, ROADMAP_TABS):
        with tab:
            block = plan["roadmap"][key]
            for index, task in enumerate(block["tasks"]):
                st.checkbox(
                    task,
                    key=f"task_{plan_id}_{key}_{index}",
                )
            st.info(f"🛠️ **Mini project:** {block['mini_project']}")

    show_skill_toolkit()

    st.download_button(
        "⬇️ Download my plan",
        data=plan_to_markdown(plan, st.session_state["plan_name"]),
        file_name="career-plan.md",
        mime="text/markdown",
        type="primary",
        use_container_width=True,
    )

    st.subheader("💬 Ask about your plan")
    history = st.session_state["followups"]
    question = st.chat_input("Ask a follow-up question about your plan")
    if question:
        error = None
        with st.spinner("Thinking..."):
            try:
                answer = answer_followup(plan, history, question)
            except Exception as exception:
                error = friendly_error(exception)
        if error:
            st.error(error)
        else:
            history += [("You", question), ("Counsellor", answer)]

    for who, text in history:
        with st.chat_message("user" if who == "You" else "assistant"):
            st.markdown(text)
else:
    show_skill_toolkit()

st.divider()
st.markdown(
    '<div class="footer">'
    "Built at the Techolas AI Wing weekend · AI suggestions, not guarantees."
    "</div>",
    unsafe_allow_html=True,
)
