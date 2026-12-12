# -*- coding: utf-8 -*-
"""
router.py — الراوتر الأخضر (الإصدار 1: قواعد بسيطة وشفافة)

الفكرة: نقدّر صعوبة السؤال من علامات ظاهرية (الطول، الأرقام، كلمات الاستدلال).
إن كانت الصعوبة أقل من «حدّ الصعوبة» نرسله للنموذج الصغير، وإلا للكبير.
وبعد إجابة الصغير: إن كانت ثقته أقل من «حدّ الثقة» نصعّد السؤال للكبير.

هذا الإصدار متعمَّد البساطة: قواعده مكشوفة، وأخطاؤه (مثل إرسال «ما ناتج 8 × 7؟» للكبير
لأنه يحتوي أرقاماً) جزء من النتائج المقيسة، وتحسينه (نموذج تصنيف صغير مثلاً)
هو العمل المستقبلي.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DEFAULT_CUTOFF = 0.30

# كلمات تدل غالباً على استدلال متعدد الخطوات
_STRONG = {
    "احسب", "احتمال", "ضعف", "مجموع", "متوسط", "نسبة", "يقطع", "يستهلك", "تستهلك",
    "تحتاج", "يحتاج", "تلزم", "الباقي", "إذن", "اذن", "فكم", "ينجز", "ينجزون",
    "دفعت", "اشترت", "زاد", "خفض", "خُفّض", "التالي", "الشاذة", "سلسلة", "نستنتج",
    "استنتج", "مقارنة", "بالأصلي", "عشوائياً",
}
# كلمات إشارتها أضعف (تظهر في أسئلة سهلة أيضاً)
_WEAK = {"كم", "ناتج", "إذا", "اذا", "ثم", "بعد", "كل", "لكل"}

_NUM = re.compile(r"[0-9٠-٩]+(?:[.,٫][0-9٠-٩]+)?")
_WORD = re.compile(r"[ء-ي]+")


@dataclass
class Decision:
    model: str                      # "small" أو "large"
    score: float                    # صعوبة مقدّرة بين 0 و1
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)


def features(text: str) -> dict:
    words = text.split()
    ar_words = _WORD.findall(text)
    strong = sorted({w for w in ar_words if w in _STRONG})
    weak = sorted({w for w in ar_words if w in _WEAK})
    return {
        "n_words": len(words),
        "n_numbers": len(_NUM.findall(text)),
        "strong_hits": strong,
        "weak_hits": weak,
    }


def difficulty_score(text: str) -> tuple[float, list[str], dict]:
    f = features(text)
    s_len = 0.30 * min(f["n_words"] / 30, 1.0)
    s_num = 0.12 * min(f["n_numbers"], 3)
    s_strong = 0.15 * min(len(f["strong_hits"]), 2)
    s_weak = 0.04 * min(len(f["weak_hits"]), 2)
    score = max(0.0, min(1.0, s_len + s_num + s_strong + s_weak))

    reasons = [f"طول السؤال: {f['n_words']} كلمة (+{s_len:.2f})"]
    if f["n_numbers"]:
        reasons.append(f"عدد الأرقام: {f['n_numbers']} (+{s_num:.2f})")
    if f["strong_hits"]:
        reasons.append("كلمات استدلال قوية: " + "، ".join(f["strong_hits"]) + f" (+{s_strong:.2f})")
    if f["weak_hits"]:
        reasons.append("كلمات استدلال ضعيفة: " + "، ".join(f["weak_hits"]) + f" (+{s_weak:.2f})")
    return score, reasons, f


def decide(text: str, cutoff: float = DEFAULT_CUTOFF) -> Decision:
    score, reasons, f = difficulty_score(text)
    model = "small" if score < cutoff else "large"
    return Decision(model=model, score=score, reasons=reasons, features=f)


def should_escalate(small_confidence: float, tau: float) -> bool:
    """هل نصعّد السؤال للنموذج الكبير بعد إجابة الصغير؟"""
    return small_confidence < tau
