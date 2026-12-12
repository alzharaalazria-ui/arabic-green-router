# -*- coding: utf-8 -*-
"""
الراوتر الأخضر العربي — واجهة العرض (Streamlit)
التشغيل:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import arabic_norm as an
import evaluate as ev
import router as rt

st.set_page_config(page_title="الراوتر الأخضر العربي", page_icon="🌿", layout="wide")

GREEN, GREEN_L = "#1B7F5C", "#CFE8DC"
INK, MUTED = "#1B2B25", "#6B7C74"
AMBER, RED, BLUE = "#D98E04", "#B83A2E", "#2F6F9F"
FONT = "Tajawal, Tahoma, sans-serif"
DATA = Path(__file__).parent / "data"

# ----------------------------------------------------------------------------
# التنسيق (من اليمين لليسار + خط عربي)
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');
html, body, .stApp, .stMarkdown, h1, h2, h3, h4, h5, h6, p, li, label, button, input, textarea, td, th {{
    font-family: 'Tajawal', Tahoma, sans-serif;
}}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp, [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stMetric"],
.stTabs, label, .stAlert, [data-testid="stExpander"] {{ direction: rtl; text-align: right; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ text-align: right; line-height: 1.9; }}
code, pre, [data-testid="stCodeBlock"], .katex-display {{ direction: ltr; text-align: left; }}
.js-plotly-plot {{ direction: ltr; }}
.hero {{ background: linear-gradient(135deg, {GREEN} 0%, #0F5A41 100%); color: #fff; padding: 28px 32px;
        border-radius: 18px; margin-bottom: 18px; }}
.hero h1 {{ margin: 0 0 6px 0; font-size: 2.1rem; font-weight: 800; color: #fff; }}
.hero p {{ margin: 0; font-size: 1.1rem; opacity: .95; }}
.card {{ background: #fff; border: 1px solid #DCE8E2; border-radius: 14px; padding: 16px 18px; height: 100%; }}
.card h4 {{ margin: 0 0 6px 0; color: {GREEN}; }}
.card .big {{ font-size: 2rem; font-weight: 800; color: {GREEN}; line-height: 1.2; }}
.card .src {{ font-size: .8rem; color: {MUTED}; margin-top: 6px; }}
.step {{ background: #F1F8F4; border-radius: 14px; padding: 14px 16px; height: 100%; }}
.step .n {{ display: inline-block; background: {GREEN}; color: #fff; border-radius: 50%; width: 30px; height: 30px;
          text-align: center; line-height: 30px; font-weight: 700; margin-bottom: 6px; }}
.pill {{ display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 700; color: #fff; }}
.kpi {{ background: #F1F8F4; border-radius: 14px; padding: 14px 16px; text-align: center; }}
.kpi .v {{ font-size: 1.9rem; font-weight: 800; color: {GREEN}; }}
.kpi .l {{ color: {MUTED}; font-size: .92rem; }}
</style>
""",
    unsafe_allow_html=True,
)


def style(fig, height=380):
    fig.update_layout(font=dict(family=FONT, size=14, color=INK), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E6EEE9")
    return fig


def kpi(label, value, sub=""):
    return (f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div>'
            f'<div class="l" style="font-size:.8rem">{sub}</div></div>')


# ----------------------------------------------------------------------------
# البيانات
# ----------------------------------------------------------------------------
@st.cache_data
def load_all():
    return ev.load_data(DATA)


questions, results, tokens, meta, status = load_all()
table = ev.build_table(questions, results)
overhead_j = float(meta.get("router_overhead_j", 0.4))
avg_e = results.groupby("model")["energy_j"].mean()

# ----------------------------------------------------------------------------
# الشريط الجانبي
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 الراوتر الأخضر")
    st.caption("إعدادات الراوتر (تؤثر على تبويبي «جرّبي» و«النتائج»)")
    cutoff = st.slider("حدّ الصعوبة", 0.0, 1.0, float(rt.DEFAULT_CUTOFF), 0.05,
                       help="أي سؤال صعوبته المقدّرة أقل من هذا الحد يذهب للنموذج الصغير.")
    st.caption("ارفعيه: يذهب عدد أكبر من الأسئلة للصغير (توفير أكثر، خطر أخطاء أكثر).")
    tau = st.slider("حدّ ثقة الصغير للتصعيد", 0.0, 1.0, float(ev.DEFAULT_TAU), 0.05,
                    help="إن كانت ثقة النموذج الصغير أقل من هذا الحد يُعاد السؤال للنموذج الكبير.")
    st.caption("ارفعيه: تصعيد أكثر (دقة أعلى، طاقة أكثر).")
    st.divider()
    st.markdown("**حالة البيانات**")
    labels = {"demo": "🟠 تجريبية (محاكاة)", "estimated": "🟡 تقديرية", "measured": "🟢 مقيسة"}
    st.write(f"نتائج الطاقة: {labels[status['results']]}")
    st.write(f"جدول الرموز: {labels.get(status['tokens'], status['tokens'])}")
    st.divider()
    st.download_button("⬇️ تنزيل نتائج القياس (CSV)", results.to_csv(index=False).encode("utf-8-sig"),
                       "results.csv", "text/csv")
    st.download_button("⬇️ تنزيل جدول الرموز (CSV)", tokens.to_csv(index=False).encode("utf-8-sig"),
                       "tokens.csv", "text/csv")

# ----------------------------------------------------------------------------
# الواجهة
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>🌿 الراوتر الأخضر العربي</h1>'
    "<p>نظام يختار أصغر نموذج ذكاء اصطناعي يكفي لكل سؤال، ويقيس الطاقة التي وفّرها، "
    "ويفحص هل يدفع المستخدم العربي «ضريبة طاقة» أعلى.</p></div>",
    unsafe_allow_html=True,
)

if status["results"] == "demo":
    st.warning("⚠️ **الأرقام المعروضة الآن تجريبية (مولَّدة بالمحاكاة)** لتجربة الموقع فقط، وليست قياسات حقيقية. "
               "شغّلي `measure.py` و`tokens_tax.py` وسيتحول الموقع تلقائياً إلى القياسات الحقيقية.")
elif status["results"] == "estimated":
    st.info("ℹ️ أرقام الطاقة **تقديرية** (واط افتراضي × زمن) لأن عدّاد الطاقة لم يكن متاحاً على الجهاز.")
else:
    st.success(f"✅ أرقام الطاقة **مقيسة** على: {meta.get('hardware', '—')} "
               f"(الطريقة: {meta.get('backend', '—')}، التاريخ: {meta.get('date', '—')}).")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🌿 الفكرة", "🧪 جرّبي الراوتر", "📊 النتائج", "🔤 ضريبة العربية", "🧭 المنهجية والأسئلة"])

# ============================================================================
# 1) الفكرة
# ============================================================================
with tab1:
    st.header("المشكلة بثلاثة أرقام")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>الاستخدام اليومي هو الأثقل</h4><div class="big">80–90%</div>'
                "من طاقة الذكاء الاصطناعي تُستهلك عند تشغيل النماذج للمستخدمين لا عند تدريبها."
                '<div class="src">المصدر: تقرير جامعة الأمم المتحدة (يونيو 2026) عبر ملخص منشور</div></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>فرق هائل بين النماذج</h4><div class="big">+65×</div>'
                "أثقل النماذج التجارية يستهلك أكثر من 65 ضعف أكفأها للمهمة الواحدة."
                '<div class="src">المصدر: Jegham وآخرون، «How Hungry is AI?» (arXiv)</div></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>الكفاءة وحدها لا تكفي</h4><div class="big">الارتداد</div>'
                "رغم التحسينات، ما زال أثر تدريب النماذج يرتفع؛ فالأرخص يُستخدم أكثر."
                '<div class="src">المصدر: Morand وآخرون (arXiv 2025)</div></div>',
                unsafe_allow_html=True)

    st.header("الفكرة بالتشبيه")
    st.markdown(
        '<div class="card"><h4>🚲 الدراجة أم 🚚 الشاحنة؟</h4>'
        "تخيّلي أنك تريدين إيصال رسالة صغيرة: هل ترسلين شاحنة ضخمة أم دراجة؟ الأنظمة اليوم "
        "ترسل «الشاحنة» (أكبر نموذج) لكل سؤال، حتى للسؤال البسيط مثل «ما عاصمة عُمان؟». "
        "نظامنا يرسل <b>الدراجة</b> (نموذج صغير) للأسئلة السهلة، و<b>الشاحنة</b> فقط حين تكون الحمولة ثقيلة، "
        "وإن لم تكن الدراجة واثقة من وصولها، يطلب المساعدة من الشاحنة.</div>",
        unsafe_allow_html=True)

    st.header("كيف يعمل؟")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown('<div class="step"><div class="n">1</div><br><b>يصل السؤال</b><br>'
                "أي سؤال عربي يدخل النظام.</div>", unsafe_allow_html=True)
    s2.markdown('<div class="step"><div class="n">2</div><br><b>الراوتر يقدّر الصعوبة</b><br>'
                "من طول السؤال وأرقامه وكلمات الاستدلال.</div>", unsafe_allow_html=True)
    s3.markdown('<div class="step"><div class="n">3</div><br><b>اختيار النموذج</b><br>'
                "سهل ← الصغير، صعب ← الكبير.</div>", unsafe_allow_html=True)
    s4.markdown('<div class="step"><div class="n">4</div><br><b>التصعيد والقياس</b><br>'
                "إن ضعفت ثقة الصغير يُعاد السؤال للكبير، وكل شيء يُحسب بالجول.</div>",
                unsafe_allow_html=True)

    st.header("المقياس: «جول لكل إجابة صحيحة»")
    st.latex(r"\frac{J}{\text{correct}} \;=\; \frac{E_{\text{router}} + E_{\text{small}} + E_{\text{large (escalation)}}}"
             r"{N_{\text{correct}}}")
    st.markdown(
        "- **الجول (J)** وحدة طاقة. كلما قلّ الرقم كان النظام أوفر.\n"
        "- **لماذا عادل؟** لأن الإجابة الخاطئة لا تُحتسب «نجاحاً»، فتوفير الطاقة بإجابات رديئة لا يربح.\n"
        "- **وكلفة التصعيد** (حين يخطئ الراوتر ويُعاد السؤال للكبير) **وكلفة الراوتر نفسه** داخلتان في الحساب.")

    st.info("**ما الجديد هنا؟** فكرة اختيار النموذج حسب السؤال معروفة في الأبحاث. ما نضيفه: "
            "(1) تقييم بالطاقة **المقاسة** لكل إجابة صحيحة شاملةً كلفة الراوتر والتصعيد، "
            "(2) التركيز على **العربية**، (3) قياس «ضريبة الرموز» على العربية ومحاولة تخفيضها.")

# ============================================================================
# 2) جرّبي الراوتر
# ============================================================================
with tab2:
    st.header("جرّبي الراوتر بنفسك")
    options = ["✍️ سؤال حر (اكتبي سؤالك)"] + [f"{r.qid} — {r.question}" for r in questions.itertuples()]
    choice = st.selectbox("اختاري سؤالاً جاهزاً أو اكتبي سؤالك:", options)

    row = None
    if choice.startswith("✍️"):
        text = st.text_area("اكتبي السؤال هنا", height=90,
                            value="إذا كان عمر أحمد ضعف عمر سلمى ومجموع عمريهما 36 سنة فكم عمر سلمى؟")
    else:
        qid = choice.split(" — ")[0]
        sel = table[table["qid"] == qid]
        if len(sel):
            row = sel.iloc[0]
        text = questions.loc[questions["qid"] == qid, "question"].iloc[0]
        st.markdown(f"**السؤال:** {text}")

    d = rt.decide(text, cutoff)
    is_small = d.model == "small"
    left, right = st.columns([1, 1])
    with left:
        color = GREEN if is_small else AMBER
        name = "🚲 النموذج الصغير" if is_small else "🚚 النموذج الكبير"
        st.markdown(f'<span class="pill" style="background:{color}">قرار الراوتر: {name}</span>',
                    unsafe_allow_html=True)
        st.write("")
        st.progress(float(d.score), text=f"الصعوبة المقدّرة: {d.score:.2f}  (الحدّ: {cutoff:.2f})")
        st.markdown("**لماذا؟**")
        for r in d.reasons:
            st.markdown(f"- {r}")

    # الطاقة: فعلية لسؤال من المجموعة، ومتوقعة للسؤال الحر
    if row is not None:
        out = ev.simulate_one(row, "router", cutoff, tau, overhead_j)
        e_router, e_large = out["energy_j"], float(row["large_energy_j"])
        basis = "من نتائج القياس لهذا السؤال"
    else:
        e_large = float(avg_e["large"])
        e_router = overhead_j + (float(avg_e["small"]) if is_small else float(avg_e["large"]))
        basis = "متوسط من جدول القياس (السؤال الحر لم يُقَس فعلاً)"
        out = None

    with right:
        fig = go.Figure(go.Bar(
            x=["الكبير دائماً", "الراوتر"], y=[e_large, e_router],
            marker_color=[MUTED, GREEN], text=[f"{e_large:,.0f} J", f"{e_router:,.0f} J"], textposition="outside"))
        fig.update_layout(title="الطاقة لهذا السؤال (جول)", showlegend=False)
        fig.update_yaxes(range=[0, max(e_large, e_router) * 1.25])
        st.plotly_chart(style(fig, 320))
        saving = 1 - e_router / e_large if e_large else 0
        st.caption(f"{basis}. التوفير: {saving:+.0%}")

    if out is not None:
        st.markdown("#### ماذا حدث فعلاً لهذا السؤال؟")
        ans_ok = lambda v: "✅ صحيحة" if int(v) == 1 else "❌ خاطئة"
        a, b, c = st.columns(3)
        a.markdown(kpi("إجابة الصغير", ans_ok(row["small_correct"]),
                       f"ثقته: {float(row['small_confidence']):.2f}"), unsafe_allow_html=True)
        b.markdown(kpi("إجابة الكبير", ans_ok(row["large_correct"]),
                       f"ثقته: {float(row['large_confidence']):.2f}"), unsafe_allow_html=True)
        verdict = ("صُعِّد للكبير" if out["escalated"] else
                   ("ذهب مباشرة للكبير" if out["route"] == "large" else "أجاب الصغير وحده"))
        c.markdown(kpi("مسار الراوتر", verdict, f"الإجابة النهائية: {ans_ok(out['correct'])}"),
                   unsafe_allow_html=True)

    with st.expander("🌍 حاسبة الأثر: ماذا لو كان عدد الأسئلة أكبر؟"):
        n_q = st.number_input("عدد الأسئلة يومياً", min_value=1, value=100_000, step=10_000)
        m_all, _ = ev.compare(table, cutoff, tau, overhead_j)
        d_j = m_all.loc["large", "j_per_query"] - m_all.loc["router", "j_per_query"]
        kwh = d_j * n_q * 365 / 3.6e6
        st.markdown(f"بإعدادات الراوتر الحالية يوفّر الراوتر نحو **{d_j:,.0f} جول** للسؤال الواحد في المتوسط، "
                    f"أي حوالي **{kwh:,.0f} كيلوواط ساعة في السنة** عند {n_q:,} سؤال يومياً.")
        st.caption("توضيح لمعنى المقياس وليس تنبؤاً: الأرقام تخص هذه الأسئلة وهذا العتاد، "
                   "ولا تشمل التبريد ولا الشبكة ولا أثر الارتداد (زيادة الاستخدام عند رخص التكلفة).")

# ============================================================================
# 3) النتائج
# ============================================================================
with tab3:
    st.header("النتائج: ثلاث استراتيجيات، مقياس واحد")
    m, per_router = ev.compare(table, cutoff, tau, overhead_j)
    sweep = ev.sweep_tau(table, cutoff, overhead_j)
    save = 1 - m.loc["router", "j_per_correct"] / m.loc["large", "j_per_correct"]
    d_acc = (m.loc["router", "accuracy"] - m.loc["large", "accuracy"]) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("توفير الطاقة لكل إجابة صحيحة", f"{save:+.0%}", "الراوتر مقابل الكبير دائماً"), unsafe_allow_html=True)
    k2.markdown(kpi("تغيّر الدقة", f"{d_acc:+.1f} نقطة", "الراوتر مقابل الكبير دائماً"), unsafe_allow_html=True)
    k3.markdown(kpi("أسئلة ذهبت للصغير", f"{m.loc['router', 'small_share']:.0%}", "قبل أي تصعيد"), unsafe_allow_html=True)
    k4.markdown(kpi("نسبة التصعيد", f"{m.loc['router', 'escalation_rate']:.0%}", "من كل الأسئلة"), unsafe_allow_html=True)
    st.write("")

    cA, cB = st.columns(2)
    with cA:
        colors = [MUTED, AMBER, GREEN]
        fig = go.Figure(go.Bar(x=list(m["name"]), y=list(m["j_per_correct"]), marker_color=colors,
                               text=[f"{v:,.0f}" for v in m["j_per_correct"]], textposition="outside"))
        fig.update_layout(title="جول لكل إجابة صحيحة (الأقل أفضل)", showlegend=False)
        fig.update_yaxes(range=[0, float(m["j_per_correct"].max()) * 1.2])
        st.plotly_chart(style(fig))
    with cB:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(sweep["j_per_correct"]), y=list(sweep["accuracy"] * 100),
                                 mode="lines+markers", name="الراوتر (بتغيير حدّ الثقة)",
                                 line=dict(color=GREEN), text=[f"حدّ الثقة {t:.2f}" for t in sweep["tau"]],
                                 hovertemplate="%{text}<br>%{x:,.0f} J / صحيحة<br>دقة %{y:.1f}%<extra></extra>"))
        for s, col in (("large", MUTED), ("small", AMBER)):
            fig.add_trace(go.Scatter(x=[float(m.loc[s, "j_per_correct"])], y=[float(m.loc[s, "accuracy"] * 100)],
                                     mode="markers", name=ev.STRATEGY_NAMES[s],
                                     marker=dict(size=14, color=col)))
        fig.add_trace(go.Scatter(x=[float(m.loc["router", "j_per_correct"])], y=[float(m.loc["router", "accuracy"] * 100)],
                                 mode="markers", name="إعدادك الحالي", marker=dict(size=18, color=RED, symbol="star")))
        fig.update_layout(title="المقايضة: الطاقة مقابل الدقة")
        fig.update_xaxes(title="جول لكل إجابة صحيحة (يساراً أوفر)")
        fig.update_yaxes(title="الدقة %")
        st.plotly_chart(style(fig))

    show = m[["name", "accuracy", "n_correct", "total_j", "j_per_query", "j_per_correct"]].copy()
    show.columns = ["الاستراتيجية", "الدقة", "الإجابات الصحيحة", "إجمالي الطاقة (J)", "جول/سؤال", "جول/إجابة صحيحة"]
    show["الدقة"] = (show["الدقة"] * 100).round(1).astype(str) + "%"
    st.dataframe(show.round(1), hide_index=True)

    with st.expander("🔎 تفاصيل الراوتر لكل سؤال (أين أصاب وأين أخطأ؟)"):
        det = per_router.merge(questions[["qid", "difficulty", "question"]], on="qid")
        det["المسار"] = det.apply(lambda r: "صغير ثم صُعِّد للكبير" if r["escalated"]
                                  else ("كبير مباشرة" if r["route"] == "large" else "صغير فقط"), axis=1)
        det["الإجابة"] = det["correct"].map({1: "✅", 0: "❌"})
        det["الصعوبة الحقيقية"] = det["difficulty"].map({"easy": "سهل", "hard": "صعب"})
        st.dataframe(det[["qid", "question", "الصعوبة الحقيقية", "المسار", "energy_j", "الإجابة"]]
                     .rename(columns={"qid": "السؤال", "question": "النص", "energy_j": "الطاقة (J)"}).round(1),
                     hide_index=True)
        st.caption("الأخطاء الظاهرة هنا (سؤال سهل أُرسل للكبير، أو صعب أُرسل للصغير) طبيعية لراوتر قواعده بسيطة، "
                   "وهي ما يحسّنه العمل المستقبلي.")

# ============================================================================
# 4) ضريبة العربية
# ============================================================================
with tab4:
    st.header("ضريبة الطاقة على العربية")
    st.markdown("**الفرضية (قيد الاختبار):** النموذج يقرأ النص على شكل قطع تُسمّى «رموز» (tokens)، وطاقة المعالجة "
                "تزيد بزيادتها. فإن احتاجت العربية رموزاً أكثر من الإنجليزية لنفس المعنى، دفع مستخدمها طاقة أكثر "
                "لنفس السؤال. نقيس ذلك على جمل متوازية (إنجليزي ↔ فصحى ↔ لهجة خليجية).")
    if status["tokens"] == "demo":
        st.warning("⚠️ جدول الرموز تجريبي (محاكاة). شغّلي `python tokens_tax.py` لقياسه على مُرمِّزات حقيقية.")

    tp = tokens.pivot(index="tokenizer", columns="variant", values="tokens_mean")
    order = [t for t in tokens["tokenizer"].unique() if t in tp.index]
    tp = tp.loc[order]
    r_msa, r_gulf = tp["msa"] / tp["en"], tp["gulf"] / tp["en"]
    gain_msa = 1 - tp["msa_norm"] / tp["msa"]
    gain_gulf = 1 - tp["gulf_norm"] / tp["gulf"]

    a, b, c = st.columns(3)
    a.markdown(kpi("متوسط نسبة الرموز: فصحى ÷ إنجليزي", f"×{r_msa.mean():.2f}", "عبر المُرمِّزات المقاسة"), unsafe_allow_html=True)
    b.markdown(kpi("متوسط نسبة الرموز: خليجي ÷ إنجليزي", f"×{r_gulf.mean():.2f}", "عبر المُرمِّزات المقاسة"), unsafe_allow_html=True)
    c.markdown(kpi("أثر التطبيع على الرموز", f"{(gain_msa.mean() + gain_gulf.mean()) / 2:.1%}", "متوسط التخفيض"), unsafe_allow_html=True)
    st.write("")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=order, y=list(r_msa), name="فصحى", marker_color=GREEN, text=[f"×{v:.2f}" for v in r_msa], textposition="outside"))
    fig.add_trace(go.Bar(x=order, y=list(r_gulf), name="لهجة خليجية", marker_color=AMBER, text=[f"×{v:.2f}" for v in r_gulf], textposition="outside"))
    fig.add_hline(y=1.0, line_dash="dash", line_color=MUTED, annotation_text="الإنجليزية = 1")
    fig.update_layout(title="كم رمزاً تحتاج الجملة العربية مقابل مكافئها الإنجليزي؟", barmode="group")
    fig.update_yaxes(range=[0, float(max(r_msa.max(), r_gulf.max())) * 1.25])
    st.plotly_chart(style(fig))
    st.caption("نسبة الرموز تقريب جيد لنسبة كلفة معالجة النص، لكنها ليست مطابقة تماماً للطاقة الكلية "
               "(التوليد والذاكرة والعتاد عوامل أخرى).")

    st.subheader("هل يخفّض التطبيع الرموز؟")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=order, y=list(gain_msa * 100), name="فصحى", marker_color=GREEN))
    fig2.add_trace(go.Bar(x=order, y=list(gain_gulf * 100), name="لهجة خليجية", marker_color=AMBER))
    fig2.update_layout(title="نسبة التخفيض في الرموز بعد التطبيع (%)", barmode="group")
    st.plotly_chart(style(fig2, 320))
    st.info("قد يكون الأثر صغيراً أو معدوماً في بعض المُرمِّزات، وهذا بحد ذاته نتيجة علمية. "
            "ويجب أن يُقاس أثر التطبيع على **دقة الإجابات** أيضاً قبل اعتماده.")

    st.subheader("جرّبي التطبيع على نصك")
    lvl = st.radio("مستوى التطبيع", ["light", "medium"], horizontal=True,
                   format_func=lambda x: {"light": "خفيف (حذف التشكيل والتطويل)",
                                          "medium": "متوسط (+ توحيد الألف وتقليص التكرار)"}[x])
    sample = st.text_area("نص عربي", height=80, value="مَرْحَباً بِكُمْ فِي مَوْقِعِنَا الأَخْضَرِ، شُكْـــراً جَزِيلاً")
    norm = an.normalize_arabic(sample, lvl)
    x1, x2 = st.columns(2)
    x1.markdown(f"**قبل** ({len(sample)} حرفاً)\n\n{sample}")
    x2.markdown(f"**بعد** ({len(norm)} حرفاً)\n\n{norm}")
    if sample:
        st.caption(f"الأحرف: {1 - len(norm) / len(sample):.0%} أقل. عدد الرموز الفعلي يختلف حسب المُرمِّز "
                   "(يُقاس عبر tokens_tax.py).")

# ============================================================================
# 5) المنهجية والأسئلة
# ============================================================================
with tab5:
    st.header("المنهجية")
    st.markdown(
        "1. **الأسئلة:** 30 سؤالاً عربياً من اختيار متعدد (15 سهلاً و15 صعباً يحتاج خطوات)، كُتبت لهذا المشروع.\n"
        "2. **النموذجان:** صغير وكبير من عائلة مفتوحة واحدة.\n"
        "3. **الإجابة والثقة:** تمريرة واحدة تُقرأ منها احتمالات الحروف A/B/C/D؛ الأعلى هو الجواب واحتماله هو «الثقة».\n"
        "4. **الطاقة:** تُقاس بعدّاد الطاقة للعتاد مع تكرار القياس وطرح طاقة الخمول.\n"
        "5. **الراوتر:** قواعد شفافة (طول وأرقام وكلمات استدلال) + تصعيد عند ضعف ثقة الصغير.\n"
        "6. **المقارنة:** ثلاث استراتيجيات بمقياس واحد: جول لكل إجابة صحيحة.")
    st.markdown("**العتاد والنماذج المسجّلة في هذه البيانات:**")
    st.json({k: v for k, v in meta.items() if k in ("source", "backend", "models", "hardware", "date", "reps")})

    st.header("حدود هذا العمل (بصراحة)")
    st.markdown(
        "- **عينة صغيرة** (30 سؤالاً) من اختيار متعدد، لا أسئلة مفتوحة؛ النتائج مؤشر لا حكم نهائي.\n"
        "- **الراوتر بقواعد بسيطة**، ويخطئ أحياناً؛ وكلفة أخطائه محسوبة في النتائج.\n"
        "- الطاقة المقاسة **تخص العتاد المذكور** فقط، ولا تشمل التبريد ولا الشبكة ولا تصنيع الأجهزة ولا المياه.\n"
        "- **الارتداد:** توفير الطاقة لكل سؤال قد يقابله استخدام أكثر عند رخص التكلفة؛ هذا المشروع لا يقيسه.\n"
        "- **الجمل الخليجية** مسوّدة ويلزم تدقيقها من متحدثين باللهجة؛ واللهجات تختلف من منطقة لأخرى.\n"
        "- نسبة الرموز **تقريب** لكلفة المعالجة وليست الطاقة الكلية.")

    st.header("أسئلة متوقعة من اللجنة")
    qa = {
        "هل الفكرة جديدة؟":
            "اختيار النموذج حسب صعوبة السؤال معروف في الأبحاث. الجديد هنا هو القياس بالطاقة الفعلية لكل إجابة صحيحة "
            "(شاملاً الراوتر والتصعيد) والتركيز على العربية وقياس ضريبة الرموز. لا ندّعي أنه لم يُطرق من قبل.",
        "كيف تضمنين ألا تنزل جودة الإجابات؟":
            "مقياسنا هو الطاقة لكل إجابة **صحيحة**، فالإجابة الخاطئة تُحتسب ضد النظام، ونعرض الدقة إلى جانب الطاقة "
            "ومنحنى المقايضة بينهما.",
        "ماذا لو أخطأ الراوتر؟":
            "نحسب الخطأ: السؤال الصعب الذي يذهب للصغير يضعف ثقته فيُصعَّد للكبير ونحسب الطاقة المضاعفة؛ "
            "وقد يمرّ خطأ بثقة عالية فتنخفض الدقة. تفاصيل كل سؤال في تبويب «النتائج».",
        "هل القياس دقيق؟":
            "نستخدم عدّاد طاقة الكرت (NVML) مع تكرار القياس وطرح طاقة الخمول، ونسجّل العتاد والطريقة. "
            "وإن لم يتوفر عدّاد يُوسَم الناتج «تقديري» ولا يُعرض كمقيس.",
        "لماذا العربية تحديداً؟":
            "الفرضية أن كثرة الرموز تجعل المستخدم العربي يدفع طاقة أكثر لنفس المعنى. نقيسها بدل أن نفترضها، "
            "وإن كانت النتيجة صغيرة فهذا اكتشاف مفيد أيضاً.",
        "هل الأرقام المعروضة حقيقية؟":
            "الشريط في أعلى الصفحة يوضح ذلك دائماً: «تجريبية» تعني محاكاة لتجربة الموقع، و«مقيسة» تعني أنها من "
            "measure.py على العتاد المذكور.",
        "ما الخطوة التالية لو استمر المشروع؟":
            "راوتر يتعلّم من البيانات بدل القواعد، وأسئلة مفتوحة بأحجام أكبر، وقياس أثر التطبيع على الدقة، "
            "وتجربة مع مستخدمين لقياس الارتداد.",
    }
    for q_, a_ in qa.items():
        with st.expander(q_):
            st.write(a_)

    st.header("كيف أستبدل البيانات التجريبية بقياسات حقيقية؟")
    st.code("pip install -r requirements-measure.txt\npython measure.py\npython tokens_tax.py\nstreamlit run app.py",
            language="bash")

    st.header("المصادر")
    st.markdown(
        "- Jegham et al., *How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference* — "
        "[arXiv:2505.09598](https://arxiv.org/abs/2505.09598)\n"
        "- *Measuring the environmental impact of delivering AI at Google Scale* — "
        "[arXiv:2508.15734](https://arxiv.org/html/2508.15734v1)\n"
        "- Morand et al., *The Environmental Impacts of Machine Learning Training Keep Rising Evidencing Rebound Effect* — "
        "[arXiv:2510.09022](https://arxiv.org/abs/2510.09022v1)\n"
        "- Verdecchia, Sallou, Cruz, *A Systematic Review of Green AI* — "
        "[arXiv:2301.11047](https://arxiv.org/abs/2301.11047v3)\n"
        "- ملخص تقرير جامعة الأمم المتحدة (يونيو 2026) — [AI Runs on Water](https://dev.to/rawveg/ai-runs-on-water-3d70)")

st.divider()
st.caption("مشروع طلابي · الراوتر الأخضر العربي · كل رقم يُعرض مع حالة مصدره (تجريبي / تقديري / مقيس).")
