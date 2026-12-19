import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Parcl | Buyer Intelligence", page_icon="🏙️", layout="wide")
DATA = Path(__file__).parent

@st.cache_data
def load_data():
    buyers = pd.read_csv(DATA / "segmented_clients.csv")
    properties = pd.read_csv(DATA / "cleaned_properties.csv")
    return buyers, properties

buyers, properties = load_data()
st.title("Parcl | Real Estate Buyer Intelligence")
st.caption("Machine learning-based buyer segmentation and investment profiling")
st.sidebar.header("Buyer filters")

def choose(label, col):
    values = sorted(buyers[col].dropna().astype(str).unique().tolist())
    return st.sidebar.multiselect(label, values, default=values)

countries = choose("Country", "country")
regions = choose("Region", "region")
purposes = choose("Acquisition purpose", "acquisition_purpose")
client_types = choose("Client type", "client_type")
df = buyers[buyers.country.isin(countries) & buyers.region.isin(regions) & buyers.acquisition_purpose.isin(purposes) & buyers.client_type.isin(client_types)].copy()
if df.empty:
    st.warning("No records match the selected filters. Adjust the sidebar filters.")
    st.stop()

t1, t2, t3, t4 = st.tabs(["Buyer Segmentation Overview", "Investor Behaviour", "Geographic Buyer Analysis", "Segment Insights"])
with t1:
    a, b, c, d = st.columns(4)
    a.metric("Clients", f"{len(df):,}")
    b.metric("Investment purpose", f"{(df.acquisition_purpose == 'Investment').mean():.1%}")
    c.metric("Loan applied", f"{(df.loan_applied == 'Yes').mean():.1%}")
    d.metric("Mean satisfaction", f"{df.satisfaction_score.mean():.2f}/5")
    q = df.buyer_segment.value_counts().rename_axis("Buyer segment").reset_index(name="Clients")
    st.plotly_chart(px.pie(q, names="Buyer segment", values="Clients", hole=.42, title="Buyer segment distribution"), use_container_width=True)
    q = df.groupby(["buyer_segment", "acquisition_purpose"]).size().reset_index(name="Clients")
    st.plotly_chart(px.bar(q, x="buyer_segment", y="Clients", color="acquisition_purpose", barmode="group", title="Acquisition purpose by segment"), use_container_width=True)
with t2:
    x, y = st.columns(2)
    with x:
        q = df.groupby("buyer_segment", as_index=False).agg(Mean_total_purchase_value=("total_purchase_value", "mean"))
        st.plotly_chart(px.bar(q, x="buyer_segment", y="Mean_total_purchase_value", title="Mean total linked purchase value", labels={"Mean_total_purchase_value": "Mean total value (USD)"}), use_container_width=True)
    with y:
        q = df.groupby("buyer_segment", as_index=False).agg(Mean_unit_price=("avg_purchase_price", "mean"))
        st.plotly_chart(px.bar(q, x="buyer_segment", y="Mean_unit_price", title="Mean unit purchase price", labels={"Mean_unit_price": "Mean unit price (USD)"}), use_container_width=True)
    q = df.groupby("buyer_segment", as_index=False).agg(Loan_application_rate=("loan_applied", lambda s: (s == "Yes").mean()))
    st.plotly_chart(px.bar(q, x="buyer_segment", y="Loan_application_rate", title="Loan application rate by segment"), use_container_width=True)
with t3:
    st.info("The supplied data contain country and region names but no coordinates or geographic boundary IDs. This view shows country-to-region distribution rather than a coordinate-based map.")
    q = df.groupby(["country", "region", "buyer_segment"], as_index=False).size().rename(columns={"size": "Clients"})
    st.plotly_chart(px.treemap(q, path=["country", "region", "buyer_segment"], values="Clients", color="Clients", title="Buyer distribution: country → region → segment"), use_container_width=True)
    q = df.groupby("region", as_index=False).size().sort_values("size", ascending=False).head(15)
    st.plotly_chart(px.bar(q, x="size", y="region", orientation="h", title="Top 15 regions by client count", labels={"size": "Clients"}), use_container_width=True)
with t4:
    q = df.groupby("buyer_segment").agg(Clients=("client_id", "count"), Mean_age=("age", "mean"), Mean_properties_purchased=("properties_purchased", "mean"), Mean_total_purchase_value_USD=("total_purchase_value", "mean"), Mean_unit_price_USD=("avg_purchase_price", "mean"), Mean_floor_area_sqft=("avg_floor_area", "mean"), Investment_share=("acquisition_purpose", lambda s: (s == "Investment").mean()), Loan_share=("loan_applied", lambda s: (s == "Yes").mean()), Mean_satisfaction=("satisfaction_score", "mean")).round(2)
    st.dataframe(q, use_container_width=True)
    st.caption("Segment names describe observed purchase-value profiles; they do not imply verified income, net worth or luxury status.")
    st.download_button("Download filtered buyer data", df.to_csv(index=False).encode("utf-8"), "filtered_buyer_segments.csv", "text/csv")
st.divider()
st.caption("K-Means, k=2 | StandardScaler + One-Hot Encoding | Exploratory segmentation, not a credit or investment suitability assessment.")
