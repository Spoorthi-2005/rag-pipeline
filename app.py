import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from hallubench.data import load_dataset, add_query_complexity
from hallubench.verifier import verify_answer_against_context
from hallubench.rag import baseline_generate, improved_generate
from hallubench.scoring import aggregate_scores
from hallubench.adversarial import generate_adversarial_rows
from hallubench.retrieval import TfidfRetriever
from hallubench.web_retrieval import wikipedia_retrieve

st.set_page_config(page_title="Mini-HalluBench", layout="wide")

st.title("Mini-HalluBench: RAG Hallucination Benchmark")

st.subheader("Try your own query")
colq, colm = st.columns([2,1])
with colq:
    with st.form("freeform"):
        user_q = st.text_area("Enter your query", height=80)
        user_ctx = st.text_area("Enter context (retrieved passages)", height=140)
        gen_mode = st.selectbox("Answer mode", ["All", "Improved", "Baseline", "Extractive"], index=0)
        run = st.form_submit_button("Generate answers")
with colm:
    st.markdown("**Freeform Settings**")
    use_ret = st.checkbox("Use dataset retrieval (only if no context provided)", value=False)
    top_k = st.slider("Top-K passages", min_value=1, max_value=5, value=3, step=1)
    use_wiki = st.checkbox("Use Wikipedia fallback if no dataset match", value=True)

# Output container placed directly after the form so results appear below the button
freeform_out = st.container()

def extractive_answer(query: str, evidence: str) -> str:
    sents = [s for s in evidence.split("\n") if s.strip()]
    if not sents:
        sents = [evidence]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
        m = vec.fit_transform(sents + [query])
        qv = m[-1]
        sv = m[:-1]
        sims = cosine_similarity(qv, sv).ravel()
        best = int(np.argmax(sims))
        return sents[best]
    except Exception:
        return sents[0]

st.sidebar.header("Configuration")
csv_path = st.sidebar.text_input("Dataset CSV path", value="Mini_HalluBench_v1.csv")
run_adversarial = st.sidebar.checkbox("Augment with adversarial samples", value=True)
threshold = st.sidebar.slider("Binary threshold", min_value=0.5, max_value=0.95, value=0.7, step=0.01)

@st.cache_data(show_spinner=False)
def load_data(path):
    df = load_dataset(path)
    return add_query_complexity(df)

try:
    df = load_data(csv_path)
except Exception as e:
    st.error(f"Failed to load dataset: {e}")
    st.stop()

if run_adversarial:
    base_rows = df.to_dict("records")
    adv_rows = generate_adversarial_rows(base_rows)
    if adv_rows:
        df_adv = pd.DataFrame(adv_rows)
        df = pd.concat([df, df_adv], ignore_index=True)

st.subheader("Sample of Dataset")
st.dataframe(df.head(10), use_container_width=True)

@st.cache_resource(show_spinner=False)
def build_retriever(contexts: pd.Series):
    ret = TfidfRetriever()
    ret.fit(contexts.fillna("").tolist())
    return ret

retriever = build_retriever(df["context"]) if use_ret else None

if run:
    if not user_q.strip():
        st.warning("Please enter a query.")
    else:
        evidence = user_ctx
        retrieved_rows = []
        # Only retrieve if user did NOT provide context
        if not evidence.strip() and use_ret and retriever is not None:
            hits = retriever.retrieve(user_q, top_k=top_k)
            retrieved_rows = hits
            evidence = "\n".join([t for _, _, t in hits])
        # Wikipedia fallback if still empty
        wiki_rows = []
        if not evidence.strip() and use_wiki:
            wiki_rows = wikipedia_retrieve(user_q, top_k=top_k)
            if wiki_rows:
                evidence = "\n".join([f"{title}: {summary}" for title, summary in wiki_rows])
        if retrieved_rows or wiki_rows:
            with st.expander("Retrieved passages"):
                for i, (idx, score, text) in enumerate(retrieved_rows, 1):
                    st.markdown(f"**Dataset {i}. score={score:.3f}**\n\n{text}")
                for i, (title, summary) in enumerate(wiki_rows, 1):
                    st.markdown(f"**Wikipedia {i}. {title}**\n\n{summary}")
        else:
            if evidence.strip():
                st.caption("Using user-provided context only (no dataset retrieval).")

        to_run = ["Improved", "Baseline", "Extractive"] if gen_mode == "All" else [gen_mode]
        for mode in to_run:
            if mode == "Baseline":
                gen = baseline_generate(user_q, evidence)
            elif mode == "Improved":
                gen = improved_generate(user_q, evidence)
            else:
                gen = extractive_answer(user_q, evidence)
            vr = verify_answer_against_context(gen, evidence)
            with freeform_out:
                st.markdown(f"#### {mode}")
                st.success(gen)
                st.markdown(f"**Faithfulness:** {vr['faithfulness']:.2f} | **Binary (@{threshold:.2f}):** {vr['faithfulness']>=threshold}")
                st.markdown("**Highlight:**", unsafe_allow_html=True)
                st.markdown(vr["highlight_html"], unsafe_allow_html=True)

# Generate answers for both systems
results = []
for _, row in df.iterrows():
    q = row["query"]
    ctx = row["context"]

    # baseline
    gen_b = baseline_generate(q, ctx)
    vr_b = verify_answer_against_context(gen_b, ctx)
    results.append({
        "id": row["id"],
        "query": q,
        "system": "baseline",
        "generated": gen_b,
        "faithfulness": vr_b["faithfulness"],
        "binary": vr_b["binary"],
        "highlight_html": vr_b["highlight_html"],
        "query_len": row.get("query_len", np.nan)
    })

    # improved
    gen_i = improved_generate(q, ctx)
    vr_i = verify_answer_against_context(gen_i, ctx)
    results.append({
        "id": row["id"],
        "query": q,
        "system": "improved",
        "generated": gen_i,
        "faithfulness": vr_i["faithfulness"],
        "binary": vr_i["binary"],
        "highlight_html": vr_i["highlight_html"],
        "query_len": row.get("query_len", np.nan)
    })

res_df = pd.DataFrame(results)
plot_df = res_df.copy()
plot_df["binary"] = (plot_df["faithfulness"] >= threshold)

try:
    st.subheader("System Comparison")
    agg = aggregate_scores(plot_df)
    st.json(agg)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Faithfulness by System**")
        st.bar_chart(plot_df.groupby("system")["faithfulness"].mean())
    with col2:
        st.markdown("**Binary Accuracy by System**")
        acc = plot_df.assign(ok=plot_df["binary"].astype(int)).groupby("system")["ok"].mean()
        st.bar_chart(acc)

    st.subheader("Faithfulness vs Query Complexity")
    # Altair scatter with filters and tooltips for guaranteed rendering
    sys_options = plot_df["system"].unique().tolist()
    sys_sel = st.multiselect("Filter systems", options=sys_options, default=sys_options)
    vis_df = plot_df[plot_df["system"].isin(sys_sel)]
    scatter = alt.Chart(vis_df).mark_circle(size=80).encode(
        x=alt.X("query_len:Q", title="query_len"),
        y=alt.Y("faithfulness:Q", scale=alt.Scale(domain=[0,1])),
        color="system:N",
        tooltip=["id:N","query:N","system:N","faithfulness:Q","query_len:Q"],
    ).interactive()
    st.altair_chart(scatter, use_container_width=True)

    st.subheader("Faithfulness distribution by system")
    bins = pd.cut(plot_df["faithfulness"], bins=[0,0.2,0.4,0.6,0.8,1.0], include_lowest=True)
    hist = plot_df.assign(bin=bins).groupby(["system","bin"]).size().reset_index(name="count")
    chart = alt.Chart(hist).mark_bar().encode(
        x=alt.X('bin:N', sort=None, title='Faithfulness bin'),
        y='count:Q',
        color='system:N',
        column='system:N'
    )
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Top 10 most hallucinated entities (by binary false rate)")
    # naive: count top queries where systems fail most
    fail_rate = plot_df.groupby(["query", "system"])['binary'].apply(lambda s: 1 - s.mean()).reset_index(name='hallucination_rate')
    st.dataframe(fail_rate.sort_values('hallucination_rate', ascending=False).head(10), use_container_width=True)

    st.subheader("Example Predictions")
    sel = st.selectbox("Select a query", options=plot_df["query"].unique())
    sub = plot_df[plot_df["query"] == sel]
    for _, r in sub.iterrows():
        st.markdown(f"### System: {r['system']}")
        st.markdown(f"**Generated Answer:** {r['generated']}")
        st.markdown(f"**Faithfulness:** {r['faithfulness']:.2f} | **Binary:** {r['binary']}")
        st.markdown("**Highlight:**", unsafe_allow_html=True)
        st.markdown(r["highlight_html"], unsafe_allow_html=True)
except Exception as e:
    st.warning(f"Visualization error: {e}")

st.caption("Note: This demo uses heuristic verification; plug in NLI/LLM for stronger detection.")
