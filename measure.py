# -*- coding: utf-8 -*-
"""
measure.py — قياس الطاقة الحقيقي لنموذجين (صغير وكبير) على أسئلة data/questions_ar.csv

يُنتج:
  data/results_measured.csv  : لكل (سؤال × نموذج): الصحة، الثقة، الطاقة بالجول، الزمن
  data/meta.json             : كيف أُخذ القياس (العتاد، الطريقة، النماذج، التاريخ)

بعد تشغيله يلتقط الموقع الملفين تلقائياً ويتحول من «بيانات تجريبية» إلى «قياسات حقيقية».

طريقة القياس:
  1) كل سؤال يُعطى للنموذج كنص فيه الخيارات، ونقرأ احتمالات الحروف A/B/C/D من تمريرة واحدة
     (الحرف الأعلى = الإجابة، واحتماله = «الثقة»). لا نولّد نصاً، فالقياس نظيف ومتكرر.
  2) تُقاس الطاقة بتكرار نفس التمريرة (--reps) وقسمة المجموع على التكرار، لتقليل ضجيج العدّاد.
  3) نطرح طاقة الخمول (idle) حتى لا نحسب استهلاك الجهاز نفسه على النموذج.
  4) مصدر الطاقة بالأولوية: عدّاد طاقة كرت NVIDIA (NVML) ← عدّاد RAPL للمعالج ← تقدير (واط افتراضي × زمن).
     إن لم يتوفر إلا التقدير يُوسَم الناتج «estimated» ويعرضه الموقع كتقديري لا كمقيس.
  5) كلفة الراوتر نفسه تُقاس بزمن تنفيذ القاعدة × واط المعالج المفترض (--cpu-watts) وتُحتسب في المقياس.

أمثلة (Colab مع GPU):
  pip install -r requirements-measure.txt
  python measure.py
  python measure.py --small Qwen/Qwen2.5-1.5B-Instruct --large Qwen/Qwen2.5-3B-Instruct --reps 30
  python measure.py --selftest      # اختبار خطوات البرنامج بنماذج وهمية (لا يُنتج نتائج حقيقية)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

import router as rt

DATA = Path(__file__).parent / "data"
LETTERS = ["A", "B", "C", "D"]


def build_prompt(row) -> str:
    return (
        "أجب عن السؤال التالي باختيار حرف الإجابة الصحيحة فقط (A أو B أو C أو D).\n\n"
        f"السؤال: {row['question']}\n"
        f"A) {row['A']}\nB) {row['B']}\nC) {row['C']}\nD) {row['D']}\n\nالإجابة:"
    )


# ----------------------------------------------------------------------------
# عدّاد الطاقة
# ----------------------------------------------------------------------------
class EnergyMeter:
    RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")

    def __init__(self, assumed_watts: float = 70.0, sync=None):
        self.backend = "estimated"
        self.assumed_watts = assumed_watts
        self._sync = sync or (lambda: None)
        self._nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(h)   # يرمي استثناء إن لم يكن مدعوماً
            self._nvml = (pynvml, h)
            self.backend = "nvml-gpu"
        except Exception:
            pass
        if self._nvml is None:
            try:
                int(self.RAPL.read_text())
                self.backend = "rapl-cpu"
            except Exception:
                pass

    def _read_j(self) -> float:
        if self.backend == "nvml-gpu":
            pynvml, h = self._nvml
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0      # mJ → J
        if self.backend == "rapl-cpu":
            return int(self.RAPL.read_text()) / 1e6                           # µJ → J
        return time.perf_counter() * self.assumed_watts

    def idle_watts(self, seconds: float = 5.0) -> float:
        if self.backend == "estimated":
            return 0.0
        self._sync()
        e0, t0 = self._read_j(), time.perf_counter()
        time.sleep(seconds)
        e1, t1 = self._read_j(), time.perf_counter()
        return max(0.0, (e1 - e0) / (t1 - t0))

    def measure(self, fn, reps: int, idle_w: float = 0.0, warmup: int = 3):
        """يعيد (جول لكل استدعاء، ثوانٍ لكل استدعاء) بعد طرح طاقة الخمول."""
        for _ in range(warmup):
            fn()
        self._sync()
        e0, t0 = self._read_j(), time.perf_counter()
        for _ in range(reps):
            fn()
        self._sync()
        e1, t1 = self._read_j(), time.perf_counter()
        dt_s = t1 - t0
        joules = max(0.0, (e1 - e0) - idle_w * dt_s) / reps
        return joules, dt_s / reps


# ----------------------------------------------------------------------------
# المقيِّمات (حقيقي ووهمي للاختبار)
# ----------------------------------------------------------------------------
class HFScorer:
    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        self.letter_ids = [self._ids(L) for L in LETTERS]

    def _ids(self, letter: str) -> list[int]:
        ids = set()
        for variant in (letter, " " + letter):
            enc = self.tok.encode(variant, add_special_tokens=False)
            if enc:
                ids.add(enc[-1])
        return sorted(ids)

    def probs(self, prompt: str):
        torch = self.torch
        with torch.no_grad():
            enc = self.tok(prompt, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[0, -1].float()
            scores = torch.stack([torch.logsumexp(logits[ids], 0) for ids in self.letter_ids])
            p = torch.softmax(scores, 0).cpu().numpy()
        return p, int(enc["input_ids"].shape[1])


class StubScorer:
    """نموذج وهمي لاختبار البرنامج فقط (لا يُنتج نتائج ذات معنى)."""
    def __init__(self, name: str, delay: float):
        self.name, self.delay = name, delay

    def probs(self, prompt: str):
        time.sleep(self.delay)
        rng = np.random.default_rng(abs(hash((self.name, prompt))) % (2**32))
        p = rng.dirichlet(np.ones(4))
        return p, max(1, len(prompt.split()))


# ----------------------------------------------------------------------------
def router_overhead_joules(questions: pd.DataFrame, cpu_watts: float) -> float:
    qs = questions["question"].tolist()
    n = 2000
    t0 = time.perf_counter()
    for i in range(n):
        rt.decide(qs[i % len(qs)])
    per_call = (time.perf_counter() - t0) / n
    return per_call * cpu_watts


def run(args):
    questions = pd.read_csv(DATA / "questions_ar.csv")
    if args.limit:
        questions = questions.head(args.limit)

    sync = lambda: None
    device = "cpu"
    if args.selftest:
        scorers = {"small": StubScorer("small", 0.004), "large": StubScorer("large", 0.016)}
        hardware = "selftest (نماذج وهمية)"
        names = {"small": "stub-small", "large": "stub-large"}
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            sync = torch.cuda.synchronize
        hardware = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "CPU"
        names = {"small": args.small, "large": args.large}
        print(f"تحميل النموذج الصغير: {names['small']} …")
        small = HFScorer(names["small"], device)
        print(f"تحميل النموذج الكبير: {names['large']} …")
        large = HFScorer(names["large"], device)
        scorers = {"small": small, "large": large}

    meter = EnergyMeter(assumed_watts=args.assumed_watts, sync=sync)
    print(f"طريقة قياس الطاقة: {meter.backend}")
    idle_w = 0.0 if args.no_idle_subtract else meter.idle_watts(args.idle_seconds)
    print(f"طاقة الخمول المطروحة: {idle_w:.1f} واط")

    rows = []
    for i, (_, q) in enumerate(questions.iterrows(), 1):
        prompt = build_prompt(q)
        for model, sc in scorers.items():
            p, n_tok = sc.probs(prompt)
            pred = LETTERS[int(np.argmax(p))]
            joules, secs = meter.measure(lambda sc=sc: sc.probs(prompt), reps=args.reps, idle_w=idle_w)
            rows.append(dict(qid=q["qid"], model=model, correct=int(pred == q["answer"]),
                             confidence=round(float(p.max()), 4), energy_j=round(joules, 3),
                             latency_s=round(secs, 4), n_tokens_in=n_tok, source="measured"))
        print(f"  [{i}/{len(questions)}] {q['qid']} تم")

    overhead = router_overhead_joules(questions, args.cpu_watts)
    if args.selftest:
        source = "selftest"
    else:
        source = "measured" if meter.backend in ("nvml-gpu", "rapl-cpu") else "estimated"
    for r in rows:
        r["source"] = source

    out_csv = DATA / f"results{'_selftest' if args.selftest else '_measured'}.csv"
    out_meta = DATA / ("meta_selftest.json" if args.selftest else "meta.json")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    out_meta.write_text(json.dumps({
        "source": source,
        "backend": meter.backend,
        "models": names,
        "hardware": hardware,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "reps": args.reps,
        "idle_watts_subtracted": round(idle_w, 2),
        "router_overhead_j": overhead,
        "cpu_watts_assumed_for_router": args.cpu_watts,
        "assumed_watts_if_estimated": args.assumed_watts,
        "n_questions": int(len(questions)),
        "notes": ["قياس تمريرة واحدة (prefill) لكل سؤال بتكرار --reps.",
                  "الطاقة المقاسة للعتاد المذكور فقط ولا تُعمَّم على عتاد آخر."],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nتم الحفظ: {out_csv.name} و {out_meta.name}  (المصدر: {source})")
    if source == "estimated":
        print("تنبيه: لم يتوفر عدّاد طاقة حقيقي، فالأرقام تقديرية (واط افتراضي × زمن).")


def parse():
    ap = argparse.ArgumentParser(description="قياس طاقة نموذجين على أسئلة عربية")
    ap.add_argument("--small", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--large", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--reps", type=int, default=30, help="عدد تكرار التمريرة لكل قياس")
    ap.add_argument("--limit", type=int, default=0, help="قياس أول N سؤال فقط (للتجربة)")
    ap.add_argument("--idle-seconds", type=float, default=5.0)
    ap.add_argument("--no-idle-subtract", action="store_true")
    ap.add_argument("--assumed-watts", type=float, default=70.0, help="يُستخدم فقط إن لم يتوفر عدّاد طاقة")
    ap.add_argument("--cpu-watts", type=float, default=15.0, help="واط المعالج المفترض لحساب كلفة الراوتر")
    ap.add_argument("--selftest", action="store_true", help="اختبار البرنامج بنماذج وهمية")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
