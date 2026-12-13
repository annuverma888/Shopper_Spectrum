import html                                              # product naam ko HTML mein safe dikhane ke liye
import joblib                                            # saved model files load karne ke liye
import numpy as np                                       # maths (log transform)
import streamlit as st                                   # web app library

# ---------------- Page setup ----------------
st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")

# ---------------- Custom CSS (styling) ----------------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
       padding: 2rem 1.8rem; border-radius: 18px; color: #fff; margin-bottom: 1.4rem;
       box-shadow: 0 10px 30px rgba(79,70,229,.30);}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p  {margin: .4rem 0 0; font-size: 1.02rem; opacity: .92; color: #fff;}
.card {background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.22);
       border-radius: 14px; padding: 1rem 1.1rem; margin-bottom: .75rem;}
.card h4 {margin: 0 0 .25rem; font-size: 1.02rem;}
.card p  {margin: 0; font-size: .92rem; opacity: .85;}
.seg-card {border-radius: 16px; padding: 1.4rem 1.5rem; color: #fff; margin-top: 1rem;
           box-shadow: 0 8px 22px rgba(0,0,0,.18);}
.seg-card .label {font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; opacity: .85;}
.seg-card .name  {font-size: 2rem; font-weight: 800; margin: .1rem 0 .4rem;}
.seg-card .desc  {font-size: .98rem; opacity: .95;}
.seg-card .act   {margin-top: .7rem; padding-top: .7rem; border-top: 1px solid rgba(255,255,255,.35); font-size: .93rem;}
.rec {display: flex; align-items: center; gap: .9rem; background: rgba(127,127,127,.08);
      border: 1px solid rgba(127,127,127,.22); border-radius: 14px; padding: .8rem 1rem; margin-bottom: .6rem;}
.rec .rank {min-width: 2.1rem; height: 2.1rem; border-radius: 50%; background: linear-gradient(135deg,#4f46e5,#db2777);
            color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center;}
.rec .info {flex: 1;}
.rec .pname {font-weight: 600; font-size: .98rem;}
.bar {height: 6px; border-radius: 4px; background: rgba(127,127,127,.25); margin-top: .4rem; overflow: hidden;}
.bar > div {height: 100%; background: linear-gradient(90deg,#4f46e5,#db2777);}
.score {font-size: .85rem; opacity: .8; min-width: 3.2rem; text-align: right;}
div.stButton > button {background: linear-gradient(135deg,#4f46e5,#7c3aed); color: #fff; border: 0;
      border-radius: 10px; padding: .55rem 1.4rem; font-weight: 600;}
div.stButton > button:hover {filter: brightness(1.1); color: #fff;}
</style>
""", unsafe_allow_html=True)

# ---------------- Segment details (rang, matlab, action) ----------------
SEGMENTS = {
    "High-Value": {"emoji": "🏆", "grad": "linear-gradient(135deg,#059669,#10b981)",
                   "desc": "Recent, frequent and big spenders. Your best customers.",
                   "action": "Reward them: VIP offers, early access, loyalty perks."},
    "Regular":    {"emoji": "🙂", "grad": "linear-gradient(135deg,#2563eb,#3b82f6)",
                   "desc": "Steady purchasers, but not premium spenders.",
                   "action": "Upsell and cross-sell to grow their basket size."},
    "Occasional": {"emoji": "🛍️", "grad": "linear-gradient(135deg,#d97706,#f59e0b)",
                   "desc": "Rare, occasional purchases with low spend.",
                   "action": "Send reminders and seasonal offers to increase frequency."},
    "At-Risk":    {"emoji": "⚠️", "grad": "linear-gradient(135deg,#dc2626,#ef4444)",
                   "desc": "Have not purchased in a long time, low frequency and spend.",
                   "action": "Run a win-back campaign: discounts, 'we miss you' emails."},
}

# ---------------- Files load (ek baar, cache) ----------------
@st.cache_resource
def load_all():
    kmeans = joblib.load("kmeans_model.pkl")             # trained KMeans
    scaler = joblib.load("scaler.pkl")                   # scaler
    labels = joblib.load("cluster_labels.pkl")           # cluster number -> naam
    sim_df = joblib.load("similarity_df.pkl")            # product similarity matrix
    return kmeans, scaler, labels, sim_df

kmeans, scaler, labels, sim_df = load_all()

# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🛒 Shopper Spectrum")
page = st.sidebar.radio("Menu", ["Home", "Clustering", "Recommendation"])
st.sidebar.caption("Customer Segmentation + Product Recommendation for E-Commerce")

# ======================= HOME =======================
if page == "Home":
    st.title("🛒 Shopper Spectrum")
    st.markdown("""
    <div class="hero">
      <h1>Know your customers. Recommend with confidence.</h1>
      <p>RFM-based customer segmentation and item-based product recommendations, built on real online-retail transactions.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="card"><h4>🎯 Customer Segmentation</h4>
    <p>Enter Recency, Frequency and Monetary values to find out which segment a customer belongs to.</p></div>
    <div class="card"><h4>🔎 Product Recommendation</h4>
    <p>Type a product name and get the 5 most similar products, based on what other customers bought together.</p></div>
    """, unsafe_allow_html=True)

    st.subheader("The 4 segments")
    c1, c2 = st.columns(2)
    for i, (name, s) in enumerate(SEGMENTS.items()):
        with (c1 if i % 2 == 0 else c2):
            st.markdown(f"""<div class="card"><h4>{s['emoji']} {name}</h4><p>{s['desc']}</p></div>""",
                        unsafe_allow_html=True)
    st.info("👈 Use the sidebar to open **Clustering** or **Recommendation**.")

# ======================= CLUSTERING =======================
elif page == "Clustering":
    st.title("Customer Segmentation")
    st.caption("Enter the customer's RFM values and predict the segment.")

    col1, col2, col3 = st.columns(3)
    with col1:
        r = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    with col2:
        f = st.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    with col3:
        m = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

    if st.button("Predict Segment"):
        x = np.log1p([[r, f, m]])                        # training jaisa hi log transform
        x = scaler.transform(x)                          # training jaisa hi scaling
        cluster = int(kmeans.predict(x)[0])              # cluster number
        name = labels[cluster]                           # cluster ka naam
        s = SEGMENTS.get(name, {"emoji": "👤", "grad": "linear-gradient(135deg,#4f46e5,#7c3aed)",
                                "desc": "", "action": ""})
        st.success(f"This customer belongs to: **{name}**")
        st.markdown(f"""
        <div class="seg-card" style="background:{s['grad']}">
          <div class="label">Predicted segment</div>
          <div class="name">{s['emoji']} {html.escape(str(name))}</div>
          <div class="desc">{s['desc']}</div>
          <div class="act">💡 <b>Suggested action:</b> {s['action']}</div>
        </div>""", unsafe_allow_html=True)

# ======================= RECOMMENDATION =======================
elif page == "Recommendation":
    st.title("Product Recommender")
    st.caption("Type a product name to get 5 similar products.")
    name = st.text_input("Enter Product Name", "GREEN VINTAGE SPOT BEAKER")

    if st.button("Get Recommendations"):
        key = name.strip().upper()                       # saaf + CAPITAL
        if key in sim_df.index:
            top = sim_df[key].sort_values(ascending=False).drop(key).head(5)   # top 5 (score ke saath)
            st.subheader("Recommended Products:")
            for i, (prod, score) in enumerate(top.items(), 1):
                pct = max(0, min(100, float(score) * 100))
                st.markdown(f"""
                <div class="rec">
                  <div class="rank">{i}</div>
                  <div class="info">
                    <div class="pname">{html.escape(str(prod))}</div>
                    <div class="bar"><div style="width:{pct:.0f}%"></div></div>
                  </div>
                  <div class="score">{pct:.0f}% match</div>
                </div>""", unsafe_allow_html=True)
        else:
            close = [p for p in sim_df.index if key in p][:5]   # naam ka hissa match
            st.error("Product nahi mila.")
            if close:
                st.write("Kya aap ye dhoondh rahe the?")
                for p in close:
                    st.write("-", p)