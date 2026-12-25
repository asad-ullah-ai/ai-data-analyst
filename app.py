"""Streamlit app: ask questions about the shop database in plain English."""
import os

import streamlit as st

import sql_agent

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
st.title("📊 AI Data Analyst")
st.caption("Ask a question in plain English. An LLM writes the SQL, the app runs it read-only and shows the result.")

if not os.path.exists(sql_agent.DB_PATH):
    import subprocess, sys
    subprocess.run([sys.executable, "create_db.py"], check=True)

for cfg in sql_agent.PROVIDERS.values():  # on Streamlit Cloud keys live in Secrets
    if not os.environ.get(cfg["key"]):
        try:
            os.environ[cfg["key"]] = st.secrets[cfg["key"]]
        except Exception:  # no secrets file / key not set
            pass

with st.sidebar:
    st.subheader("Database schema")
    st.code(sql_agent.get_schema().split("-- sample")[0].strip() + " ...", language="sql")
    st.markdown("**Try:**")
    examples = [
        "Which category earns the most revenue from delivered orders?",
        "Monthly revenue from delivered orders in 2025",
        "Top 5 products by units sold",
        "Revenue by city, highest first",
    ]
    for ex in examples:
        if st.button(ex, width="stretch"):
            st.session_state["q"] = ex

question = st.text_input("Your question", key="q", placeholder="e.g. Which city has the most customers?")

if question:
    if not sql_agent.get_provider():
        st.error("No API key found. Set GROQ_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY.")
        st.stop()
    try:
        with st.spinner("Thinking..."):
            sql, df, err = sql_agent.generate_sql(question)
    except Exception as e:  # API key wrong, no credit, network down, ...
        st.error(f"LLM API error: {e}")
        st.stop()
    st.markdown("**Generated SQL**")
    st.code(sql, language="sql")
    if err:
        st.error(f"Could not produce a working query: {err}")
    elif df.empty:
        st.info("The query ran but returned no rows.")
    else:
        st.dataframe(df, width="stretch")
        numeric = df.select_dtypes("number").columns
        if len(df.columns) >= 2 and len(numeric) >= 1 and len(df) > 1:
            label = [c for c in df.columns if c not in numeric]
            if label:
                st.bar_chart(df.set_index(label[0])[numeric[0]])
