# -*- coding: utf-8 -*-
"""
arabic_norm.py — تطبيع خفيف للنص العربي بهدف تقليل عدد الرموز (tokens).

المستويات:
  none   : بدون تغيير.
  light  : حذف التشكيل والتطويل (ـ). لا يغيّر الكلمات نفسها.
  medium : light + توحيد أشكال الألف (أ إ آ ٱ ← ا) + تقليص تكرار الحرف 3 مرات فأكثر.

تنبيه علمي: التطبيع قد يغيّر المعنى أحياناً (مثلاً أحدث ← احدث) وقد لا يقلل الرموز أصلاً
في نموذج معيّن. لذلك يُقاس أثره على الرموز وعلى الدقة معاً قبل اعتماده.
"""
import re

_TASHKEEL = re.compile(r"[ً-ْٰٓ-ٕ]")
_TATWEEL = "ـ"
_ALEF = re.compile(r"[أإآٱ]")
_REPEAT = re.compile(r"([ء-ي])\1{2,}")

LEVELS = ("none", "light", "medium")


def normalize_arabic(text: str, level: str = "light") -> str:
    if level not in LEVELS:
        raise ValueError(f"المستوى غير معروف: {level}")
    if level == "none":
        return text
    t = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
    if level == "medium":
        t = _ALEF.sub("ا", t)
        t = _REPEAT.sub(r"\1", t)
        t = re.sub(r"\s+", " ", t).strip()
    return t
