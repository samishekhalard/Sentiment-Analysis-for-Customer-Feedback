"""Streamlit dashboard for the Customer Sentiment Analysis Platform."""

import io
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="💬",
    layout="wide",
)


def call_api(endpoint: str, method: str = "GET", json_data: dict = None) -> dict | None:
    """Call the FastAPI backend."""
    try:
        url = f"{API_URL}{endpoint}"
        if method == "POST":
            resp = requests.post(url, json=json_data, timeout=30)
        else:
            resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Start it with: `make api`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# Sidebar
page = st.sidebar.selectbox(
    "Navigation",
    ["Real-time Analysis", "Batch Analysis", "Business Insights", "Model Monitoring"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
health = call_api("/health")
if health:
    st.sidebar.success(f"API: {health['status'].upper()}")
    st.sidebar.info(f"Model loaded: {health['model_loaded']}")
else:
    st.sidebar.error("API offline")

# ------------------------------------------------------------------
# Page 1: Real-time Analysis
# ------------------------------------------------------------------
if page == "Real-time Analysis":
    st.title("Real-time Sentiment Analysis")
    st.markdown("Analyze individual customer reviews instantly.")

    col1, col2 = st.columns([2, 1])
    with col1:
        text = st.text_area(
            "Enter a customer review:",
            height=150,
            placeholder="e.g., Amazing product! Battery life is incredible and the screen is beautiful.",
        )
        category = st.selectbox("Category (optional)", ["", "Electronics", "Clothing", "Food", "Hotel", "Software"])
        analyze_btn = st.button("Analyze Sentiment", type="primary")

    if analyze_btn and text:
        result = call_api("/api/v1/analyze", "POST", {"text": text, "category": category or None})
        if result:
            with col2:
                sentiment = result["sentiment"]
                colors = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"}
                st.markdown(
                    f"<div style='background:{colors.get(sentiment, '#95a5a6')};color:white;"
                    f"padding:20px;border-radius:10px;text-align:center;font-size:1.5em'>"
                    f"{sentiment.upper()}</div>",
                    unsafe_allow_html=True,
                )
                st.metric("Confidence", f"{result['confidence']:.1%}")
                st.metric("Processing Time", f"{result['processing_time_ms']:.0f} ms")

            # Scores gauge
            scores = result["scores"]
            fig = go.Figure(go.Bar(
                x=list(scores.values()),
                y=list(scores.keys()),
                orientation="h",
                marker_color=["#2ecc71", "#e74c3c", "#f39c12"],
            ))
            fig.update_layout(title="Sentiment Scores", xaxis_title="Probability", height=250)
            st.plotly_chart(fig, use_container_width=True)

            if result.get("key_phrases"):
                st.markdown("**Key Phrases:** " + ", ".join(f"`{p}`" for p in result["key_phrases"]))
            st.info(result.get("explanation", ""))

# ------------------------------------------------------------------
# Page 2: Batch Analysis
# ------------------------------------------------------------------
elif page == "Batch Analysis":
    st.title("Batch Sentiment Analysis")
    st.markdown("Upload a CSV file with customer reviews for bulk analysis.")

    uploaded = st.file_uploader("Upload CSV (must have 'review_text' column)", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df)}** reviews")

        text_col = "review_text" if "review_text" in df.columns else df.columns[0]

        if st.button("Analyze All Reviews", type="primary"):
            reviews = [
                {"id": str(i), "text": str(row[text_col])}
                for i, row in df.iterrows()
            ]
            # Process in batches of 100
            all_results = []
            progress = st.progress(0)
            batch_size = 100
            for start in range(0, len(reviews), batch_size):
                batch = reviews[start : start + batch_size]
                resp = call_api("/api/v1/analyze/batch", "POST", {"reviews": batch})
                if resp:
                    all_results.extend(resp["results"])
                progress.progress(min(1.0, (start + batch_size) / len(reviews)))

            if all_results:
                results_df = pd.DataFrame(all_results)
                st.success(f"Analyzed {len(results_df)} reviews!")

                col1, col2, col3 = st.columns(3)
                total = len(results_df)
                pos = len(results_df[results_df["sentiment"] == "positive"])
                neg = len(results_df[results_df["sentiment"] == "negative"])
                neu = total - pos - neg
                col1.metric("Positive", f"{pos} ({pos/total:.0%})")
                col2.metric("Negative", f"{neg} ({neg/total:.0%})")
                col3.metric("Neutral", f"{neu} ({neu/total:.0%})")

                fig = px.pie(results_df, names="sentiment", title="Sentiment Distribution",
                             color="sentiment",
                             color_discrete_map={"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"})
                st.plotly_chart(fig, use_container_width=True)

                csv_out = results_df.to_csv(index=False)
                st.download_button("Download Results CSV", csv_out, "sentiment_results.csv", "text/csv")

# ------------------------------------------------------------------
# Page 3: Business Insights
# ------------------------------------------------------------------
elif page == "Business Insights":
    st.title("Business Insights Dashboard")

    insights = call_api("/api/v1/insights")
    if insights:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Sentiment Score", f"{insights['average_sentiment_score']:.2f}")
        col2.metric("Top Complaint", insights["trending_complaints"][0] if insights["trending_complaints"] else "N/A")
        col3.metric("Categories Tracked", len(insights["sentiment_by_category"]))
        col4.metric("Negative Keywords", len(insights["top_negative_keywords"]))

        # Sentiment by category
        cat_data = insights["sentiment_by_category"]
        cat_df = pd.DataFrame(cat_data).T
        cat_df.index.name = "Category"
        fig = px.bar(cat_df, barmode="group", title="Sentiment by Category",
                     color_discrete_map={"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"})
        st.plotly_chart(fig, use_container_width=True)

        # Revenue impact calculator
        st.markdown("### Revenue Impact Calculator")
        col1, col2 = st.columns(2)
        with col1:
            avg_value = st.number_input("Average Customer Lifetime Value ($)", 100, 10000, 750)
            monthly_reviews = st.number_input("Monthly Negative Reviews", 10, 10000, 500)
            churn_rate = st.slider("Estimated Churn from Negative Reviews (%)", 5, 50, 15)
        with col2:
            lost_customers = int(monthly_reviews * churn_rate / 100)
            monthly_loss = lost_customers * avg_value
            annual_loss = monthly_loss * 12
            st.metric("Monthly Customers at Risk", f"{lost_customers:,}")
            st.metric("Monthly Revenue at Risk", f"${monthly_loss:,.0f}")
            st.metric("Annual Revenue at Risk", f"${annual_loss:,.0f}")
            st.metric("Potential Savings (25% recovery)", f"${annual_loss * 0.25:,.0f}/year")

# ------------------------------------------------------------------
# Page 4: Model Monitoring
# ------------------------------------------------------------------
elif page == "Model Monitoring":
    st.title("Model Monitoring & Drift Detection")

    model_data = call_api("/api/v1/model/info")
    if model_data:
        col1, col2, col3 = st.columns(3)
        col1.metric("Model Type", model_data["model_type"])
        col2.metric("Accuracy", f"{model_data['accuracy']:.1%}")
        col3.metric("F1 Macro", f"{model_data['f1_macro']:.1%}")

    drift = call_api("/api/v1/monitor/drift")
    if drift:
        if drift["drift_detected"]:
            st.error("DRIFT DETECTED — Model retraining recommended")
        else:
            st.success("No significant drift detected")

        col1, col2 = st.columns(2)
        with col1:
            ref_df = pd.DataFrame([drift["reference_distribution"]], index=["Reference"])
            cur_df = pd.DataFrame([drift["current_distribution"]], index=["Current"])
            comp_df = pd.concat([ref_df, cur_df])
            fig = px.bar(comp_df.T, barmode="group", title="Distribution Comparison",
                         labels={"value": "Proportion", "index": "Sentiment"})
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.metric("Chi-squared p-value", f"{drift['p_value']:.6f}")
            st.metric("JS Divergence", f"{drift['js_divergence']:.6f}")
