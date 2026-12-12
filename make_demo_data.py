# -*- coding: utf-8 -*-
"""
make_demo_data.py — يولّد بيانات «تجريبية بالمحاكاة» لتجربة الموقع قبل إجراء القياس الحقيقي.

⚠️ هذه الأرقام ليست قياسات. هي مولَّدة عشوائياً (بذرة ثابتة) وفق افتراضات مكتوبة هنا،
والموقع يعرض تحذيراً واضحاً كلما استخدمها. للحصول على نتائج حقيقية شغّلي measure.py
و tokens_tax.py، وسيتجاهل الموقع هذه الملفات تلقائياً.

الافتراضات (قابلة للتعديل أدناه):
  - النموذج الصغير يجيب جيداً عن الأسئلة السهلة (~86%) وضعيفاً عن الصعبة (~34%)
  - النموذج الكبير: ~95% للسهلة و ~80% للصعبة
  - ثقة الصغير أعلى عندما يكون صحيحاً (متوسط ~0.78) منها عندما يخطئ (~0.46)
  - طاقة الكبير ≈ 8 أضعاف الصغير تقريباً
  - نسب الرموز للعربية مقابل الإنجليزية بين 1.25 و 2.1 حسب «المُرمِّز» الافتراضي
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SEED = 7


def make_results(rng) -> pd.DataFrame:
    q = pd.read_csv(DATA / "questions_ar.csv")
    rows = []
    for _, r in q.iterrows():
        hard = r["difficulty"] == "hard"
        n_tok = int(len(r["question"].split()) * 2.3 + 45)
        for model in ("small", "large"):
            if model == "small":
                p = 0.34 if hard else 0.86
                base, per_tok, lat0, lat_tok = 55.0, 1.15, 0.05, 0.0006
                mu_ok, mu_bad = 0.78, 0.46
            else:
                p = 0.80 if hard else 0.95
                base, per_tok, lat0, lat_tok = 430.0, 6.8, 0.22, 0.0025
                mu_ok, mu_bad = 0.88, 0.58
            correct = int(rng.random() < p)
            conf = float(np.clip(rng.normal(mu_ok if correct else mu_bad, 0.12), 0.26, 0.99))
            energy = (base + per_tok * n_tok) * float(rng.lognormal(0, 0.08))
            rows.append(dict(qid=r["qid"], model=model, correct=correct,
                             confidence=round(conf, 3), energy_j=round(energy, 2),
                             latency_s=round(lat0 + lat_tok * n_tok, 3),
                             n_tokens_in=n_tok, source="demo"))
    return pd.DataFrame(rows)


def make_tokens(rng) -> pd.DataFrame:
    s = pd.read_csv(DATA / "parallel_sentences.csv")
    en_words = s["en"].str.split().str.len().mean()
    chars = {"en": s["en"].str.len().mean(),
             "msa": s["ar_msa"].str.len().mean(),
             "gulf": s["ar_gulf"].str.len().mean()}
    base_en = en_words * 1.3
    cfg = {  # مُرمِّز: (نسبة الفصحى، نسبة الخليجية، نقص الرموز بعد التطبيع)
        "مُرمِّز تجريبي (أ)": (1.90, 2.10, 0.05),
        "مُرمِّز تجريبي (ب)": (1.50, 1.68, 0.04),
        "مُرمِّز تجريبي (ج)": (1.25, 1.36, 0.02),
    }
    rows = []
    for name, (r_msa, r_gulf, norm_gain) in cfg.items():
        jit = lambda: float(rng.normal(1.0, 0.015))
        tok = {"en": base_en, "msa": base_en * r_msa * jit(), "gulf": base_en * r_gulf * jit()}
        tok["msa_norm"] = tok["msa"] * (1 - norm_gain)
        tok["gulf_norm"] = tok["gulf"] * (1 - norm_gain)
        for variant, t in tok.items():
            base_variant = variant.replace("_norm", "")
            rows.append(dict(tokenizer=name, variant=variant, tokens_mean=round(t, 2),
                             chars_mean=round(chars[base_variant], 2),
                             ratio_vs_en=round(t / tok["en"], 3), source="demo"))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    res = make_results(rng)
    res.to_csv(DATA / "results_demo.csv", index=False)
    (DATA / "meta_demo.json").write_text(json.dumps({
        "source": "demo",
        "backend": "synthetic",
        "models": {"small": "نموذج صغير (مثال توضيحي)", "large": "نموذج كبير (مثال توضيحي)"},
        "hardware": "غير متاح (بيانات مولَّدة بالمحاكاة)",
        "router_overhead_j": 0.4,
        "notes": ["بيانات مولَّدة عشوائياً لتجربة الموقع فقط، وليست قياسات."],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    make_tokens(rng).to_csv(DATA / "tokens_demo.csv", index=False)
    print("تم إنشاء: results_demo.csv و meta_demo.json و tokens_demo.csv")


if __name__ == "__main__":
    main()
