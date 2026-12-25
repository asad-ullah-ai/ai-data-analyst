"""Execution-accuracy evaluation with two scoring modes.

STRICT:  the model's SQL must return exactly the same rows and columns (in values) as the reference SQL.
LENIENT: extra columns are allowed, and 6 vs '6' (number vs text) is treated as equal. Row count must still match,
         and every reference column must appear (same values) among the model's columns.
Both numbers are reported. Lenient is closer to "did it answer the question?",
strict is the harsher standard. Neither mode checks column names.

Usage:  python eval.py                           (needs GROQ_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY)
        python eval.py --model <name> --pause 13 (--pause = seconds between questions, for free-tier limits)
        python eval.py --rescore                 (re-score eval_results.csv with NO API calls)
"""
import argparse
import itertools
import json
import time
from collections import Counter

import pandas as pd

import sql_agent


# ---------- strict ----------
def normalise(df: pd.DataFrame):
    rows = []
    for row in df.itertuples(index=False):
        rows.append(tuple(round(v, 2) if isinstance(v, float) else v for v in row))
    return Counter(rows)


def same_result(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return normalise(a) == normalise(b)


# ---------- lenient ----------
def _norm_value(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = str(v).strip()
    try:
        return round(float(s), 2)
    except ValueError:
        return s.lower()


def lenient_match(gold: pd.DataFrame, got: pd.DataFrame) -> bool:
    if len(gold) != len(got) or gold.shape[1] == 0:
        return False
    g = [[_norm_value(v) for v in gold.iloc[:, j]] for j in range(gold.shape[1])]
    m = [[_norm_value(v) for v in got.iloc[:, j]] for j in range(got.shape[1])]
    cands = [[i for i, col in enumerate(m) if Counter(col) == Counter(gc)] for gc in g]
    if any(not c for c in cands):
        return False
    gold_rows = Counter(zip(*g))
    tried = 0
    for assign in itertools.product(*cands):
        if len(set(assign)) < len(assign):
            continue
        tried += 1
        if tried > 500:
            break
        if Counter(zip(*[m[i] for i in assign])) == gold_rows:
            return True
    return False


def score(gold_df, got_df, err):
    """Return 'correct' (strict), 'lenient' (only lenient), 'wrong' or 'error'."""
    if err or got_df is None:
        return "error"
    if same_result(gold_df, got_df):
        return "correct"
    if lenient_match(gold_df, got_df):
        return "lenient"
    return "wrong"


def evaluate(llm=None, questions_path="test_questions.json", db_path=sql_agent.DB_PATH, pause=0.0):
    questions = json.load(open(questions_path, encoding="utf-8"))
    records = []
    for item in questions:
        gold = sql_agent.run_sql(item["sql"], db_path)
        t0 = time.time()
        sql, df, err = sql_agent.generate_sql(item["q"], llm=llm, db_path=db_path)
        secs = time.time() - t0
        if pause:
            time.sleep(pause)  # stay under free-tier requests-per-minute limits
        records.append({"question": item["q"], "status": score(gold, df, err), "seconds": round(secs, 2),
                        "model_sql": sql, "gold_sql": item["sql"], "error": err or ""})
    return pd.DataFrame(records)


def rescore(path="eval_results.csv", db_path=sql_agent.DB_PATH):
    """Re-score saved model SQL against the reference SQL. No API calls."""
    res = pd.read_csv(path).fillna("")
    statuses = []
    for _, r in res.iterrows():
        gold = sql_agent.run_sql(r.gold_sql, db_path)
        try:
            got, err = sql_agent.run_sql(r.model_sql, db_path), None
        except Exception as e:  # noqa: BLE001
            got, err = None, str(e)
        statuses.append(score(gold, got, err))
    res["status"] = statuses
    return res


def report(res: pd.DataFrame):
    n = len(res)
    strict = (res.status == "correct").sum()
    lenient = strict + (res.status == "lenient").sum()
    print(f"Strict accuracy:  {strict}/{n} = {100*strict/n:.1f}%")
    print(f"Lenient accuracy: {lenient}/{n} = {100*lenient/n:.1f}%   (extra columns / number-vs-text allowed)")
    print(f"Wrong answers: {(res.status=='wrong').sum()}   SQL errors: {(res.status=='error').sum()}")
    if "seconds" in res:
        print(f"Average time per question: {res.seconds.mean():.2f}s")
    bad = res[res.status.isin(["wrong", "error"])]
    if len(bad):
        print("\nStill wrong under lenient scoring:")
        for _, r in bad.iterrows():
            print(f"- [{r.status}] {r.question}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    if args.rescore:
        res = rescore()
    else:
        if args.model:
            sql_agent.MODEL = args.model
        res = evaluate(pause=args.pause)
        prov = sql_agent.get_provider()
        print(f"Provider: {prov}   Model: {sql_agent.MODEL or sql_agent.PROVIDERS[prov]['model']}")
    res.to_csv("eval_results.csv", index=False)
    report(res)
