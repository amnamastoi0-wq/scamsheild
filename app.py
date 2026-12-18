import html, pathlib, sqlite3
from datetime import datetime
import joblib, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from nlp import analyze, pos_tags, stemmer
from train import train

ROOT = pathlib.Path(__file__).parent
COLORS = {"Legitimate": "#2DD4BF", "Phishing": "#FF6B6B", "Scam": "#FFC857",
          "Low": "#2DD4BF", "Medium": "#FFC857", "High": "#FF6B6B"}

st.set_page_config(page_title="ScamShield AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap');
html,body,.stApp,h1,h2,h3,p,label,button{font-family:'Sora',sans-serif}
.hero{padding:2rem;border-radius:22px;background:linear-gradient(120deg,#14406b,#0f6e6a);margin-bottom:1.2rem}
.hero h1{margin:0;font-size:2.4rem;color:#fff}.hero p{margin:.4rem 0 0;color:#d6f5f1}
[data-testid="stMetric"]{background:#132842;border:1px solid #24456b;border-radius:16px;padding:1rem}
.msg{background:#132842;border-radius:14px;padding:1.2rem;line-height:2;white-space:pre-wrap}
mark{background:#FF6B6B;color:#1b0b0b;border-radius:5px;padding:2px 4px}
.verdict{border-radius:18px;padding:1.2rem;border:2px solid;font-size:1.6rem;font-weight:800}
.stButton button{border-radius:12px;font-weight:600}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    path = ROOT / "model.joblib"
    return joblib.load(path) if path.exists() else train()

def db():
    con = sqlite3.connect(ROOT / "history.db")
    con.execute("CREATE TABLE IF NOT EXISTS history(time TEXT, message TEXT, label TEXT, score INT, level TEXT)")
    return con

def history():
    con = db(); df = pd.read_sql("SELECT * FROM history ORDER BY time DESC", con); con.close()
    return df

def style(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#EAF2FB", margin=dict(t=30, b=10, l=10, r=10), height=320)
    return fig

def highlight(text, spans):
    out, last = "", 0
    for a, b in sorted(spans):
        if a < last: continue
        out += html.escape(text[last:a]) + f"<mark>{html.escape(text[a:b])}</mark>"; last = b
    return f"<div class='msg'>{out + html.escape(text[last:])}</div>"

def hero(title, sub):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{sub}</p></div>", unsafe_allow_html=True)

model = get_model()
st.sidebar.title("🛡️ ScamShield AI")
page = st.sidebar.radio("Menu", ["Dashboard", "Message Analyzer", "Analytics", "Admin"])
st.sidebar.caption("NLP Lab, Iqra University\n\nHamnah Nadeem, Mahnoor Khan, Amna Mastoi, Fiza Parveen")

if page == "Dashboard":
    hero("Check a message before you trust it", "ScamShield AI finds phishing and scam messages and explains why.")
    df = history()
    for col, (name, val) in zip(st.columns(4), [("Messages checked", len(df)),
            ("Legitimate", int((df.label == "Legitimate").sum())),
            ("Suspicious", int((df.label != "Legitimate").sum())),
            ("High risk", int((df.level == "High").sum()))]):
        col.metric(name, val)
    if df.empty:
        st.info("No messages yet. Open Message Analyzer and try an example.")
    else:
        a, b = st.columns(2)
        a.plotly_chart(style(px.pie(df, names="label", hole=.6, color="label", color_discrete_map=COLORS)))
        b.plotly_chart(style(px.histogram(df, x="level", color="level", color_discrete_map=COLORS,
                                          category_orders={"level": ["Low", "Medium", "High"]})))

elif page == "Message Analyzer":
    hero("Message Analyzer", "Paste an SMS, email or chat message in English.")
    examples = {"Bank phishing": "Your bank account will be blocked today! Verify your account immediately by sharing your password through this link: http://secure-bank.xyz",
                "Prize scam": "Congratulations! You won a cash prize of Rs 500,000. Claim now by calling 03001234567",
                "Normal message": "Can you send me the notes before tomorrow?"}
    for col, (name, sample) in zip(st.columns(3), examples.items()):
        if col.button(name, use_container_width=True):
            st.session_state.msg = sample
            st.session_state.pop("result", None)
    text = st.text_area("Message", key="msg", height=140)
    if st.button("Analyze message", type="primary"):
        if not text.strip():
            st.warning("Paste a message first.")
        else:
            r = analyze(text, model)
            st.session_state.result = (text, r)
            con = db()
            with con:
                con.execute("INSERT INTO history VALUES(?,?,?,?,?)",
                            (datetime.now().isoformat(" ", "seconds"), text, r["label"], r["score"], r["level"]))
            con.close()
    if "result" in st.session_state:
        text, r = st.session_state.result
        color = COLORS[r["level"]]
        a, b = st.columns(2)
        with a:
            st.markdown(f"<div class='verdict' style='border-color:{color};color:{color}'>{r['label']} · {r['level']} risk</div>", unsafe_allow_html=True)
            st.metric("Urgency", r["urgency"])
            for reason in r["reasons"] or ["No clear warning signs were found."]:
                st.write("• " + reason)
        b.plotly_chart(style(go.Figure(go.Indicator(mode="gauge+number", value=r["score"],
            title={"text": "Risk score"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}}))))
        st.subheader("Suspicious phrases")
        st.markdown(highlight(text, r["spans"]), unsafe_allow_html=True)
        advice = ("Do not open links, share passwords or OTPs, or send money. Contact the company through its official number."
                  if r["level"] != "Low" else "This looks safe, but still check the sender before you act.")
        st.info(advice)
        t1, t2, t3, t4 = st.tabs(["Score breakdown", "Entities", "Similar scam", "Words and grammar"])
        t1.plotly_chart(style(px.bar(x=list(r["parts"].values()), y=list(r["parts"]), orientation="h",
                                     labels={"x": "Points", "y": ""})))
        if r["entities"]:
            t2.table(pd.DataFrame(r["entities"], columns=["Type", "Text"]))
        else:
            t2.write("None found.")
        t3.write(f"Similarity: {r['similarity']:.0%}"); t3.code(r["similar"], language=None)
        tags = pos_tags(text)
        if tags:
            t4.dataframe(pd.DataFrame(tags, columns=["Word", "Part of speech", "Lemma"]))
        else:
            t4.write("Stems: " + ", ".join(stemmer.stem(w) for w in text.split()))
            t4.caption("Install spaCy to see part-of-speech tags and lemmas.")

elif page == "Analytics":
    hero("Model Analytics", f"Trained on {model['size']} messages. Selected model: {model['best']}.")
    if model["size"] < 500:
        st.warning("These scores come from the small demo dataset, so they are not real-world accuracy. Add the UCI dataset and retrain.")
    res = pd.DataFrame(model["results"]).T.drop(columns="matrix").astype(float)
    st.dataframe(res.style.format("{:.1%}"), use_container_width=True)
    st.plotly_chart(style(px.bar(res, barmode="group")))
    st.subheader("Confusion matrix")
    st.plotly_chart(style(px.imshow(model["results"][model["best"]]["matrix"], x=model["labels"], y=model["labels"],
                                    text_auto=True, labels=dict(x="Predicted", y="Actual"))))
    if "w2v" in model:
        word = st.selectbox("Word2Vec: find similar words", sorted(model["w2v"].index_to_key))
        st.table(pd.DataFrame(model["w2v"].most_similar(word, topn=5), columns=["Word", "Similarity"]))

else:
    hero("Admin", "Recent history and common scam phrases.")
    df = history()
    if df.empty:
        st.info("History is empty. Analyze a message first.")
    else:
        from nlp import find, URGENCY, THREAT, BAIT, ASK
        phrases = [m.group().lower() for t in df[df.label != "Legitimate"].message
                   for m in find("|".join([URGENCY, THREAT, BAIT, ASK]), t)]
        if phrases:
            top = pd.Series(phrases).value_counts().head(8)
            st.plotly_chart(style(px.bar(x=top.index, y=top.values, labels={"x": "Phrase", "y": "Count"})))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download history (CSV)", df.to_csv(index=False), "history.csv")
        if st.button("Clear history"):
            con = db()
            with con:
                con.execute("DELETE FROM history")
            con.close(); st.rerun()
