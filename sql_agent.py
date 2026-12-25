"""Core logic: English question -> SQL (via an LLM) -> safe execution -> DataFrame."""
import os
import re
import sqlite3
import time

import pandas as pd

DB_PATH = os.environ.get("DB_PATH", "data/shop.db")

# Supported providers. Groq and Gemini both offer a free tier and an OpenAI-compatible API.
PROVIDERS = {
    "anthropic": {"key": "ANTHROPIC_API_KEY", "model": "claude-haiku-5-5", "base_url": None},
    "groq": {"key": "GROQ_API_KEY", "model": "openai/gpt-oss-120b", "base_url": "https://api.groq.com/openai/v1"},
    "gemini": {"key": "GEMINI_API_KEY", "model": "gemini-2.5-flash", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
}
MODEL = os.environ.get("LLM_MODEL")  # optional override; model names change, check your provider's console


def get_provider():
    """LLM_PROVIDER if set, otherwise the first provider that has an API key in the environment."""
    forced = os.environ.get("LLM_PROVIDER")
    if forced:
        return forced
    for name, cfg in PROVIDERS.items():
        if os.environ.get(cfg["key"]):
            return name
    return None


FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate)\b",
    re.IGNORECASE,
)


def get_schema(db_path: str = DB_PATH) -> str:
    """Return CREATE TABLE statements plus 3 sample rows per table."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    parts = []
    for name, sql in cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
        rows = cur.execute(f"SELECT * FROM {name} LIMIT 3").fetchall()
        parts.append(f"{sql.strip()}\n-- sample rows: {rows}")
    con.close()
    return "\n\n".join(parts)


def validate_sql(sql: str) -> str:
    """Allow exactly one read-only SELECT (or WITH ... SELECT). Raises ValueError otherwise."""
    cleaned = sql.strip().rstrip(";").strip()
    if ";" in cleaned:
        raise ValueError("Only one SQL statement is allowed.")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN.search(cleaned):
        raise ValueError("Query contains a forbidden keyword.")
    return cleaned


def run_sql(sql: str, db_path: str = DB_PATH) -> pd.DataFrame:
    """Validate and run the query on a read-only connection."""
    safe = validate_sql(sql)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(safe, con)
    finally:
        con.close()


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()


SYSTEM = """You are a careful data analyst who writes SQLite SQL.
Return ONLY one SELECT query inside a ```sql code block, nothing else.
Rules:
- Use only the tables and columns in the schema.
- Revenue = SUM(order_items.quantity * products.price).
- Unless the question says otherwise, count only orders with status = 'delivered' for revenue and sales.
- Dates are ISO text (YYYY-MM-DD); use strftime() for month/year.
- Give columns clear aliases. Add ORDER BY and LIMIT when the question asks for top/bottom N."""


def _with_retry(fn, tries: int = 4):
    """Free tiers hit 429 rate limits often: wait and retry with growing delays."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            limited = getattr(e, "status_code", None) == 429 or "RateLimit" in type(e).__name__
            if not limited or i == tries - 1:
                raise
            time.sleep(8 * (i + 1))


def call_llm(messages, schema: str) -> str:
    """Send the conversation to the configured provider and return the reply text."""
    provider = get_provider()
    if provider not in PROVIDERS:
        raise RuntimeError("No API key found. Set GROQ_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY.")
    cfg = PROVIDERS[provider]
    model = MODEL or cfg["model"]
    system = f"{SYSTEM}\n\nDatabase schema:\n{schema}"
    base_url = os.environ.get("LLM_BASE_URL") or cfg["base_url"]  # LLM_BASE_URL is used by the tests

    if provider == "anthropic":
        import anthropic  # imported lazily so the other providers need no extra package

        client = anthropic.Anthropic()
        resp = _with_retry(lambda: client.messages.create(model=model, max_tokens=600, system=system, messages=messages))
        return resp.content[0].text

    from openai import OpenAI  # Groq and Gemini speak the OpenAI chat-completions protocol

    client = OpenAI(api_key=os.environ[cfg["key"]], base_url=base_url)
    msgs = [{"role": "system", "content": system}] + messages
    resp = _with_retry(lambda: client.chat.completions.create(model=model, messages=msgs, max_tokens=2000, temperature=0))
    return resp.choices[0].message.content or ""


def generate_sql(question: str, llm=None, db_path: str = DB_PATH, max_retries: int = 1):
    """Ask the LLM for SQL; if it fails to run, show it the error and retry.

    `llm` is injectable so the pipeline can be tested without an API key.
    Returns (sql, dataframe, error). error is None on success.
    """
    llm = llm or call_llm
    schema = get_schema(db_path)
    messages = [{"role": "user", "content": question}]
    sql, err = "", None
    for attempt in range(max_retries + 1):
        reply = llm(messages, schema)
        sql = extract_sql(reply)
        try:
            return sql, run_sql(sql, db_path), None
        except Exception as e:  # noqa: BLE001 - we feed the message back to the model
            err = str(e)
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That query failed: {err}\nFix it and return only the corrected SQL."},
            ]
    return sql, None, err
