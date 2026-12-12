# -*- coding: utf-8 -*-
"""
tokens_tax.py — يقيس «ضريبة الرموز» على العربية: كم رمزاً (token) تحتاج الجملة العربية
مقارنةً بمكافئها الإنجليزي، وهل يخفّض التطبيع هذا العدد؟

المدخل : data/parallel_sentences.csv  (إنجليزي | فصحى | خليجي — راجعي الجمل الخليجية بنفسك فأنتِ ابنة اللهجة)
المخرج : data/tokens_results.csv      (متوسطات لكل مُرمِّز ولكل صيغة)
         data/tokens_per_sentence.csv (تفاصيل كل جملة، للشفافية)

أمثلة:
  pip install -r requirements-measure.txt
  python tokens_tax.py
  python tokens_tax.py --tokenizers gpt2 bigscience/bloom-560m Qwen/Qwen2.5-1.5B-Instruct
  python tokens_tax.py --tokenizers whitespace --out-dir /tmp/test   # اختبار بلا إنترنت (يعدّ الكلمات)

ملاحظة: نسبة الرموز تقريب جيد لنسبة كلفة معالجة النص، لكنها ليست مطابقة تماماً للطاقة الكلية.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from arabic_norm import normalize_arabic

DATA = Path(__file__).parent / "data"
DEFAULT_TOKENIZERS = [
    "gpt2",                          # مُرمِّز إنجليزي المنشأ (متوقع: ضريبة عالية)
    "bigscience/bloom-560m",         # متعدد اللغات ويضم العربية
    "Qwen/Qwen2.5-1.5B-Instruct",
    "FacebookAI/xlm-roberta-base",
]


def get_counter(name: str):
    if name == "whitespace":
        return lambda text: len(text.split())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizers", nargs="+", default=DEFAULT_TOKENIZERS)
    ap.add_argument("--norm-level", default="medium", choices=["light", "medium"])
    ap.add_argument("--out-dir", default=str(DATA))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(DATA / "parallel_sentences.csv")
    variants = {
        "en": s["en"],
        "msa": s["ar_msa"],
        "gulf": s["ar_gulf"],
        "msa_norm": s["ar_msa"].map(lambda t: normalize_arabic(t, args.norm_level)),
        "gulf_norm": s["ar_gulf"].map(lambda t: normalize_arabic(t, args.norm_level)),
    }

    summary, detail = [], []
    for name in args.tokenizers:
        print(f"المُرمِّز: {name}")
        count = get_counter(name)
        counts = {v: texts.map(count) for v, texts in variants.items()}
        en_mean = counts["en"].mean()
        for v, c in counts.items():
            summary.append(dict(tokenizer=name, variant=v, tokens_mean=round(c.mean(), 3),
                                chars_mean=round(variants[v].str.len().mean(), 2),
                                ratio_vs_en=round(c.mean() / en_mean, 3), source="measured"))
        d = pd.DataFrame({"id": s["id"], "tokenizer": name})
        for v, c in counts.items():
            d[f"tokens_{v}"] = c.values
        detail.append(d)

    pd.DataFrame(summary).to_csv(out / "tokens_results.csv", index=False)
    pd.concat(detail).to_csv(out / "tokens_per_sentence.csv", index=False)
    print(f"تم الحفظ في: {out}")


if __name__ == "__main__":
    main()
