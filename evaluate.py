# -*- coding: utf-8 -*-
"""
evaluate.py — تحميل البيانات ومحاكاة الاستراتيجيات الثلاث وحساب «جول لكل إجابة صحيحة».

المقياس:
    J/correct = (طاقة الراوتر + طاقة النموذج الصغير + طاقة التصعيد للكبير) ÷ عدد الإجابات الصحيحة
أي إجابة خاطئة تُحتسب ضد النظام، وكلفة التصعيد والراوتر داخلة في الحساب.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import router as rt

DEFAULT_TAU = 0.60
STRATEGIES = ("large", "small", "router")
STRATEGY_NAMES = {
    "large": "النموذج الكبير دائماً",
    "small": "النموذج الصغير دائماً",
    "router": "الراوتر الأخضر",
}


# ----------------------------------------------------------------------------
# التحميل
# ----------------------------------------------------------------------------
def load_data(data_dir):
    """يعيد: الأسئلة، نتائج القياس، جدول الرموز، الميتا، حالة البيانات.

    الأولوية للبيانات المقيسة إن وُجدت (results_measured.csv + meta.json)،
    وإلا نستخدم البيانات التجريبية (results_demo.csv).
    """
    data_dir = Path(data_dir)
    questions = pd.read_csv(data_dir / "questions_ar.csv")
    status = {}

    results, meta = None, None
    mpath, rpath = data_dir / "meta.json", data_dir / "results_measured.csv"
    if mpath.exists() and rpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("source") in ("measured", "estimated"):
            results, meta = pd.read_csv(rpath), m
            status["results"] = m["source"]
    if results is None:
        results = pd.read_csv(data_dir / "results_demo.csv")
        meta = json.loads((data_dir / "meta_demo.json").read_text(encoding="utf-8"))
        status["results"] = "demo"

    tpath = data_dir / "tokens_results.csv"
    if tpath.exists():
        tokens = pd.read_csv(tpath)
        status["tokens"] = "measured"
    else:
        tokens = pd.read_csv(data_dir / "tokens_demo.csv")
        status["tokens"] = "demo"
    return questions, results, tokens, meta, status


def build_table(questions: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """جدول واحد: صف لكل سؤال، وأعمدة small_* و large_* (الصحة، الثقة، الطاقة)."""
    p = results.pivot(index="qid", columns="model", values=["correct", "confidence", "energy_j"])
    p.columns = [f"{model}_{val}" for val, model in p.columns]
    return questions.merge(p.reset_index(), on="qid", how="inner")


# ----------------------------------------------------------------------------
# المحاكاة
# ----------------------------------------------------------------------------
def simulate_one(row, strategy: str, cutoff: float, tau: float, overhead_j: float) -> dict:
    if strategy == "large":
        return dict(final="large", energy_j=float(row["large_energy_j"]),
                    correct=int(row["large_correct"]), escalated=False, route="large")
    if strategy == "small":
        return dict(final="small", energy_j=float(row["small_energy_j"]),
                    correct=int(row["small_correct"]), escalated=False, route="small")

    d = rt.decide(row["question"], cutoff)
    e = float(overhead_j)
    if d.model == "large":
        return dict(final="large", energy_j=e + float(row["large_energy_j"]),
                    correct=int(row["large_correct"]), escalated=False, route="large")
    e += float(row["small_energy_j"])
    if rt.should_escalate(float(row["small_confidence"]), tau):
        return dict(final="large", energy_j=e + float(row["large_energy_j"]),
                    correct=int(row["large_correct"]), escalated=True, route="small")
    return dict(final="small", energy_j=e, correct=int(row["small_correct"]),
                escalated=False, route="small")


def simulate(table: pd.DataFrame, strategy: str, cutoff: float, tau: float, overhead_j: float) -> pd.DataFrame:
    rows = []
    for _, r in table.iterrows():
        out = simulate_one(r, strategy, cutoff, tau, overhead_j)
        out["qid"] = r["qid"]
        rows.append(out)
    return pd.DataFrame(rows)


def metrics(per_q: pd.DataFrame) -> dict:
    n = len(per_q)
    n_correct = int(per_q["correct"].sum())
    total = float(per_q["energy_j"].sum())
    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n else float("nan"),
        "total_j": total,
        "j_per_query": total / n if n else float("nan"),
        "j_per_correct": total / n_correct if n_correct else float("inf"),
        "escalation_rate": float(per_q["escalated"].mean()) if n else 0.0,
        "small_share": float((per_q["route"] == "small").mean()) if n else 0.0,
    }


def compare(table: pd.DataFrame, cutoff: float, tau: float, overhead_j: float):
    """يعيد (جدول مقاييس للاستراتيجيات الثلاث، تفاصيل الراوتر لكل سؤال)."""
    per = {s: simulate(table, s, cutoff, tau, overhead_j) for s in STRATEGIES}
    m = pd.DataFrame({s: metrics(per[s]) for s in STRATEGIES}).T
    m["name"] = [STRATEGY_NAMES[s] for s in m.index]
    return m, per["router"]


def sweep_tau(table: pd.DataFrame, cutoff: float, overhead_j: float, taus=None) -> pd.DataFrame:
    taus = np.round(np.linspace(0, 1, 21), 2) if taus is None else taus
    rows = []
    for t in taus:
        m = metrics(simulate(table, "router", cutoff, float(t), overhead_j))
        m["tau"] = float(t)
        rows.append(m)
    return pd.DataFrame(rows)
