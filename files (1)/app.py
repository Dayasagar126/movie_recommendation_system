# ==============================================================================
#  app.py  —  Entry Point  |  Login & Registration Page
# ==============================================================================

import streamlit as st
from config import APP_TITLE, APP_ICON, ACCENT, PAGE_BG
from auth import init_session, register_user, login_user, set_logged_in
from ui_utils import inject_global_css

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_global_css()
init_session()

# ── If already logged in, redirect to Home ────────────────────────────────────
if st.session_state.get("logged_in"):
    st.switch_page("pages/1_Home.py")

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="text-align:center;padding:60px 20px 30px;">
        <div style="font-size:4rem;">🎬</div>
        <div style="font-size:2.6rem;font-weight:900;color:#ffffff;line-height:1.2;">
            CineMatch
        </div>
        <div style="font-size:1.1rem;color:#aaaacc;margin-top:8px;">
            AI-Powered Movie Recommendations  ·  Personalised just for you
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Feature highlights ────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
for col, icon, title, desc in [
    (c1, "🔥", "Trending Now",    "Genre-based popularity rankings for new users"),
    (c2, "🎯", "Just For You",    "Two-Tower deep learning personalisation"),
    (c3, "🌐", "Explore More",    "Community-driven discovery via clustering"),
]:
    with col:
        st.markdown(
            f"""
            <div style="background:#1a1a2e;border-radius:12px;padding:22px;text-align:center;
                        border:1px solid #2a2a4a;margin-bottom:10px;">
                <div style="font-size:2rem;">{icon}</div>
                <div style="font-weight:700;color:#fff;margin:8px 0 4px;">{title}</div>
                <div style="font-size:0.82rem;color:#aaa;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ── Login / Register form ──────────────────────────────────────────────────────
_, center, _ = st.columns([1, 1.2, 1])
with center:
    st.markdown(
        '<div style="background:#1a1a2e;border-radius:16px;padding:32px;'
        'border:1px solid #2a2a4a;">',
        unsafe_allow_html=True,
    )

    tab_login, tab_register = st.tabs(["🔑  Sign In", "📝  Create Account"])

    # ── LOGIN TAB ─────────────────────────────────────────────────────────────
    with tab_login:
        st.markdown("<br>", unsafe_allow_html=True)
        username = st.text_input(
            "Username", placeholder="Enter your username", key="login_user"
        )
        password = st.text_input(
            "Password", type="password", placeholder="Enter your password", key="login_pass"
        )
        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("Sign In →", use_container_width=True, key="btn_login"):
            if not username.strip() or not password.strip():
                st.error("Please fill in both fields.")
            else:
                success, msg = login_user(username.strip(), password)
                if success:
                    set_logged_in(username.strip())
                    st.success(msg)
                    st.balloons()
                    st.switch_page("pages/1_Home.py")
                else:
                    st.error(msg)

        st.markdown(
            '<div style="text-align:center;font-size:0.78rem;color:#666;margin-top:12px;">'
            'New here? Switch to <b>Create Account</b> above.</div>',
            unsafe_allow_html=True,
        )

    # ── REGISTER TAB ─────────────────────────────────────────────────────────
    with tab_register:
        st.markdown("<br>", unsafe_allow_html=True)
        new_display = st.text_input(
            "Display Name", placeholder="How should we call you?", key="reg_display"
        )
        new_user = st.text_input(
            "Username", placeholder="Choose a username (min 3 chars)", key="reg_user"
        )
        new_pass = st.text_input(
            "Password", type="password",
            placeholder="Choose a password (min 6 chars)", key="reg_pass"
        )
        confirm_pass = st.text_input(
            "Confirm Password", type="password",
            placeholder="Re-enter your password", key="reg_confirm"
        )
        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("Create Account →", use_container_width=True, key="btn_register"):
            if not all([new_user.strip(), new_pass.strip(), confirm_pass.strip()]):
                st.error("Please fill in all required fields.")
            elif new_pass != confirm_pass:
                st.error("Passwords do not match.")
            else:
                success, msg = register_user(
                    new_user.strip(), new_pass, new_display.strip()
                )
                if success:
                    st.success(msg)
                    st.info("Please go to the **Sign In** tab to log in.")
                else:
                    st.error(msg)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <br><br>
    <div style="text-align:center;font-size:0.72rem;color:#444;padding-bottom:30px;">
        CineMatch · Three-Stage AI Recommendation Pipeline ·
        Rank 1: Popularity · Rank 2: Two-Tower · Rank 3: Community Clustering
    </div>
    """,
    unsafe_allow_html=True,
)
