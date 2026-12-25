"""Tests that run without an API key:  python -m pytest -q   (or python test_agent.py)"""
import json

import pytest

import sql_agent
from eval import evaluate


def test_validator_blocks_writes():
    for bad in ["DROP TABLE customers", "DELETE FROM orders", "SELECT 1; DROP TABLE x",
                "UPDATE products SET price=0", "PRAGMA table_info(orders)", "ATTACH DATABASE 'x' AS y"]:
        with pytest.raises(ValueError):
            sql_agent.validate_sql(bad)


def test_validator_allows_select_and_with():
    assert sql_agent.validate_sql("SELECT * FROM customers;")
    assert sql_agent.validate_sql("WITH t AS (SELECT 1 AS a) SELECT a FROM t")


def test_read_only_connection_cannot_write():
    import sqlite3
    con = sqlite3.connect(f"file:{sql_agent.DB_PATH}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM customers")


def test_all_reference_queries_run():
    for item in json.load(open("test_questions.json", encoding="utf-8")):
        df = sql_agent.run_sql(item["sql"])
        assert len(df) >= 1, item["q"]


def test_eval_harness_with_perfect_and_broken_llm():
    gold = {x["q"]: x["sql"] for x in json.load(open("test_questions.json", encoding="utf-8"))}

    def perfect(messages, schema):
        return f"```sql\n{gold[messages[0]['content']]}\n```"

    def broken(messages, schema):
        return "```sql\nSELECT COUNT(*) FROM customers\n```"  # right for one question only

    assert (evaluate(llm=perfect).status == "correct").all()
    res = evaluate(llm=broken)
    assert (res.status == "correct").sum() <= 2


def test_retry_recovers_from_bad_sql():
    calls = []

    def flaky(messages, schema):
        calls.append(1)
        return "```sql\nSELECT nope FROM customers\n```" if len(calls) == 1 else "```sql\nSELECT COUNT(*) AS n FROM customers\n```"

    sql, df, err = sql_agent.generate_sql("how many customers", llm=flaky)
    assert err is None and int(df.n[0]) == 300 and len(calls) == 2


def _fake_server(responses):
    """Tiny OpenAI-compatible server: pops one (status, body) per request."""
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status, body = responses.pop(0)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_openai_compatible_path_with_rate_limit_retry(monkeypatch):
    sql = "SELECT COUNT(*) AS n FROM customers"
    ok = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
          "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": f"```sql\n{sql}\n```"}}]}
    srv = _fake_server([(429, {"error": {"message": "rate limited"}}), (200, ok)])
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setattr(sql_agent.time, "sleep", lambda s: None)  # do not really wait
    got_sql, df, err = sql_agent.generate_sql("how many customers?")  # uses the real call_llm
    srv.shutdown()
    assert err is None and int(df.n[0]) == 300


def test_provider_detection(monkeypatch):
    for k in ["LLM_PROVIDER", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"]:
        monkeypatch.delenv(k, raising=False)
    assert sql_agent.get_provider() is None
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert sql_agent.get_provider() == "gemini"


def test_lenient_scoring_allows_extra_columns_and_text_numbers_but_not_wrong_rows():
    import pandas as pd
    from eval import lenient_match, score, same_result
    gold = pd.DataFrame({"name": ["Smart Watch"], "price": [80.0]})
    extra = pd.DataFrame({"product_id": [3], "name": ["Smart Watch"], "category": ["Electronics"], "price": [80.0]})
    assert not same_result(gold, extra) and lenient_match(gold, extra)
    assert score(gold, extra, None) == "lenient"
    text_year = pd.DataFrame({"year": ["2024", "2025"], "n": [5, 7]})
    int_year = pd.DataFrame({"year": [2024, 2025], "n": [5, 7]})
    assert lenient_match(text_year, int_year)
    wrong_value = pd.DataFrame({"name": ["Cap"], "price": [8.0]})
    assert not lenient_match(gold, wrong_value)
    too_many_rows = pd.DataFrame({"name": ["Smart Watch", "Cap"], "price": [80.0, 8.0]})
    assert not lenient_match(gold, too_many_rows)
    assert score(gold, None, "boom") == "error"


def test_rescore_runs_without_llm(tmp_path, monkeypatch):
    import pandas as pd
    from eval import rescore
    gold = "SELECT name, price FROM products ORDER BY price DESC LIMIT 1"
    model = "SELECT product_id, name, category, price FROM products ORDER BY price DESC LIMIT 1"
    p = tmp_path / "r.csv"
    pd.DataFrame([{"question": "q", "status": "wrong", "model_sql": model, "gold_sql": gold}]).to_csv(p, index=False)
    assert rescore(str(p)).status.tolist() == ["lenient"]
