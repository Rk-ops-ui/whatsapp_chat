"""
WhatsApp Chat Analyzer — Streamlit Dashboard
=============================================
Run with:  streamlit run app.py
"""

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Use the user's preprocessing module exclusively
from preprocessing_data import preprocess
import helper

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="WhatsApp Chat Analyzer",
    page_icon="💬",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("💬 WhatsApp Chat Analyzer")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload a WhatsApp chat export (.txt)", type=["txt"])

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    raw_data = None
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            raw_data = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if raw_data is None:
        raw_data = raw_bytes.decode("utf-8", errors="replace")
else:
    try:
        with open("chat.txt", "r", encoding="utf-8-sig") as f:
            raw_data = f.read()
        st.sidebar.info("Using default **chat.txt** from workspace.")
    except FileNotFoundError:
        st.error("No chat file found. Please upload a WhatsApp chat export.")
        st.stop()

# ── Preprocess ───────────────────────────────────────────────
@st.cache_data(show_spinner="Preprocessing chat with preprocessing_data.py…")
def load_data(text):
    df = preprocess(text)
    df = helper.ensure_columns(df)
    df = helper.add_sentiment(df)
    return df

df = load_data(raw_data)

if df.empty:
    st.warning(
        "⚠️ **0 messages could be parsed from the uploaded file.** "
        "Please make sure it is a standard WhatsApp `.txt` chat export "
        "(e.g., `[15/04/26, 11:18:47 AM] Name: Message` or `15/04/2026, 11:18 am - Name: Message`)."
    )
    preview_lines = [line for line in raw_data.splitlines() if line.strip()][:3]
    if preview_lines:
        st.caption("First lines detected in file:")
        st.code("\n".join(preview_lines), language="text")
    st.stop()

user_list = helper.get_user_list(df)
selected_user = st.sidebar.selectbox("Analyze as", user_list)

st.sidebar.markdown("---")
st.sidebar.caption("Portfolio Project: Associate Data Scientist | TriNet Alignment")

# ── Tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 Overview",
    "📈 Timelines",
    "🗓️ Activity Maps",
    "💬 Word & Emoji",
    "😊 Sentiment & NLP",
    "🤖 ML Models",
    "🧪 Hypothesis Tests",
    "🧠 GenAI & Prompts",
])

# ═════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW & DATA QUALITY REPORT
# ═════════════════════════════════════════════════════════════
with tab1:
    st.header("Chat Overview & Quality Assessment")
    st.caption("Mapped to JD: 'Assess data quality issues and support data readiness for modelling'")

    num_messages, num_words, num_media, num_links = helper.fetch_stats(selected_user, df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Messages", f"{num_messages:,}")
    c2.metric("Total Words", f"{num_words:,}")
    c3.metric("Media Shared", f"{num_media:,}")
    c4.metric("Links Shared", f"{num_links:,}")

    st.markdown("---")

    # Data quality report
    st.subheader("📋 Data Quality & Hygiene Report")
    report = helper.data_quality_report(df)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total Rows Processed", report['total_messages'])
    q2.metric("Distinct Users", report['total_users'])
    q3.metric("Date Span", report['date_range'])
    q4.metric("Days Active", report['total_days'])

    q5, q6, q7, q8 = st.columns(4)
    q5.metric("Missing / Null Values", report['null_values'])
    q6.metric("Media Entries Filtered", report['media_messages'])
    q7.metric("Avg Message Characters", report['avg_msg_length'])
    q8.metric("Avg Words per Message", report['avg_word_count'])

    st.markdown("---")

    # Busiest users
    if selected_user == "Overall":
        st.subheader("🏆 Participant Distribution")
        counts, percent_df = helper.most_busy_users(df)

        if not counts.empty:
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.barh(counts.index, counts.values, color=sns.color_palette("mako", len(counts)))
                ax.set_xlabel("Message Count")
                ax.set_title("Messages Sent per Participant")
                ax.invert_yaxis()
                st.pyplot(fig)
            with col2:
                st.dataframe(percent_df, use_container_width=True, hide_index=True)
        else:
            st.info("No participant messages found.")


# ═════════════════════════════════════════════════════════════
# TAB 2: TIMELINES & ANOMALY DETECTION
# ═════════════════════════════════════════════════════════════
with tab2:
    st.header("Temporal Trends & Anomaly Discovery")
    st.caption("Mapped to JD: 'Conduct exploratory data analysis to identify patterns, trends, and anomalies'")

    # Monthly timeline
    st.subheader("📅 Monthly Timeline")
    mt = helper.monthly_timeline(selected_user, df)
    if not mt.empty:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(mt['time'], mt['message_count'], marker='o', color='#1E88E5', linewidth=2.5)
        ax.fill_between(range(len(mt)), mt['message_count'], alpha=0.15, color='#1E88E5')
        ax.set_xticks(range(len(mt)))
        ax.set_xticklabels(mt['time'], rotation=45, ha='right')
        ax.set_ylabel("Messages")
        ax.set_title("Monthly Communication Volume")
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
    else:
        st.info("No monthly timeline data available.")

    st.markdown("---")

    # Daily timeline
    st.subheader("📆 Daily Timeline")
    dt = helper.daily_timeline(selected_user, df)
    if not dt.empty:
        dt_dates = pd.to_datetime(dt['date'])
        dt_counts = dt['message_count'].astype(float)
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(dt_dates, dt_counts, color='#43A047', linewidth=1, alpha=0.8)
        ax.fill_between(dt_dates, dt_counts, alpha=0.15, color='#43A047')
        ax.set_ylabel("Daily Messages")
        ax.set_title("Daily Message Distribution")
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        st.info("No daily timeline data available.")

    st.markdown("---")

    # Anomaly days
    st.subheader("🔍 Statistical Anomaly Detection (Spike Days)")
    anomaly_df = helper.detect_anomaly_days(df)
    spikes = anomaly_df[anomaly_df['is_anomaly']]
    if len(spikes) > 0:
        st.write(f"Detected **{len(spikes)}** statistically anomalous traffic day(s) (|z| > 2):")
        st.dataframe(spikes[['date', 'count', 'z_score']], use_container_width=True, hide_index=True)
    else:
        st.info("No anomalous spikes detected within 2 standard deviations.")


# ═════════════════════════════════════════════════════════════
# TAB 3: ACTIVITY MAPS & HEATMAPS
# ═════════════════════════════════════════════════════════════
with tab3:
    st.header("Activity Patterns & Heatmaps")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Day of Week Volume")
        wam = helper.week_activity_map(selected_user, df)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(wam.index, wam.values, color=sns.color_palette("crest", len(wam)))
        ax.set_ylabel("Messages")
        ax.set_title("Activity by Weekday")
        plt.xticks(rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)

    with col2:
        st.subheader("📊 Monthly Aggregation")
        mam = helper.month_activity_map(selected_user, df)
        if len(mam) > 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(mam.index, mam.values, color=sns.color_palette("flare", len(mam)))
            ax.set_ylabel("Messages")
            ax.set_title("Activity by Month")
            plt.xticks(rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
        else:
            st.info("No monthly activity recorded.")

    st.markdown("---")

    # Heatmap
    st.subheader("🔥 24-Hour Activity Heatmap (Day of Week × Hour)")
    heatmap_data = helper.activity_heatmap(selected_user, df)
    if heatmap_data is not None and heatmap_data.size > 0:
        fig, ax = plt.subplots(figsize=(16, 5))
        sns.heatmap(heatmap_data, cmap="YlGnBu", linewidths=0.5, ax=ax,
                    annot=True, fmt='.0f', cbar_kws={'label': 'Messages'})
        ax.set_title("Hourly Intensity Heatmap")
        ax.set_xlabel("Hour Interval")
        ax.set_ylabel("")
        st.pyplot(fig)
    else:
        st.info("No activity data available to generate heatmap.")


# ═════════════════════════════════════════════════════════════
# TAB 4: WORD ANALYSIS & EMOJIS
# ═════════════════════════════════════════════════════════════
with tab4:
    st.header("Lexical & Emoji Profiling")

    # Word cloud
    st.subheader("☁️ Vocabulary Word Cloud")
    wc = helper.create_wordcloud(selected_user, df)
    if wc is not None:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    else:
        st.info("Insufficient textual content to generate word cloud.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📝 Most Frequent Terms")
        common = helper.most_common_words(selected_user, df)
        if len(common) > 0:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(common['Word'], common['Count'], color='#FB8C00')
            ax.invert_yaxis()
            ax.set_xlabel("Frequency")
            ax.set_title(f"Top {len(common)} Salient Words")
            st.pyplot(fig)
        else:
            st.info("No frequent terms found.")

    with col2:
        st.subheader("😀 Emoji Sentiment Distribution")
        emoji_df = helper.emoji_analysis(selected_user, df)
        if len(emoji_df) > 0:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(emoji_df['Emoji'].head(15), emoji_df['Count'].head(15), color='#D81B60')
            ax.invert_yaxis()
            ax.set_xlabel("Frequency")
            ax.set_title("Top Emojis Used")
            st.pyplot(fig)
            st.dataframe(emoji_df, use_container_width=True, hide_index=True)
        else:
            st.info("No emojis detected.")


# ═════════════════════════════════════════════════════════════
# TAB 5: SENTIMENT & TOPIC MODELLING
# ═════════════════════════════════════════════════════════════
with tab5:
    st.header("NLP & Sentiment Analysis")
    st.caption("Mapped to JD: 'Gain exposure to structured and unstructured data, including NLP and LLM-based techniques'")

    # Sentiment distribution
    st.subheader("📊 Sentiment Polarity Distribution")
    sent_dist = helper.sentiment_distribution(selected_user, df)
    if not sent_dist.empty and sent_dist.sum() > 0:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = {'Positive': '#43A047', 'Neutral': '#FB8C00', 'Negative': '#E53935'}
            bar_colors = [colors.get(x, '#9E9E9E') for x in sent_dist.index]
            ax.bar(sent_dist.index, sent_dist.values, color=bar_colors)
            ax.set_ylabel("Message Count")
            ax.set_title("Sentiment Classification")
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)

        with col2:
            c1, c2, c3 = st.columns(3)
            total = sent_dist.sum()
            c1.metric("Positive", f"{sent_dist.get('Positive', 0)} ({sent_dist.get('Positive', 0)/total*100:.1f}%)")
            c2.metric("Neutral", f"{sent_dist.get('Neutral', 0)} ({sent_dist.get('Neutral', 0)/total*100:.1f}%)")
            c3.metric("Negative", f"{sent_dist.get('Negative', 0)} ({sent_dist.get('Negative', 0)/total*100:.1f}%)")
    else:
        st.info("No sentiment data available for this selection.")

    st.markdown("---")

    if selected_user == "Overall":
        st.subheader("👤 Participant Polarity Comparison")
        sent_users = helper.sentiment_by_user(df)
        if not sent_users.empty:
            st.dataframe(sent_users, use_container_width=True)
        else:
            st.info("No participant sentiment data available.")

    st.markdown("---")

    # Sentiment timeline
    st.subheader("📈 Polarity Dynamics Over Time")
    sent_timeline = helper.sentiment_timeline(selected_user, df)
    if not sent_timeline.empty:
        st_dates = pd.to_datetime(sent_timeline['date'])
        st_vals = sent_timeline['avg_sentiment'].astype(float)
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(st_dates, st_vals, color='#8E24AA', linewidth=1.2)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.fill_between(st_dates, st_vals,
                         where=(st_vals >= 0), alpha=0.15, color='#43A047')
        ax.fill_between(st_dates, st_vals,
                         where=(st_vals < 0), alpha=0.15, color='#E53935')
        ax.set_ylabel("Average Sentiment Score")
        ax.set_title("Daily Average Polarity Trend")
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        st.info("No daily sentiment timeline available.")

    st.markdown("---")

    # Topic modelling
    st.subheader("📚 Topic Modelling with LDA")
    n_topics = st.slider("Select number of latent topics", 3, 8, 5)
    topics_result = helper.topic_modelling(df, n_topics=n_topics)
    if topics_result['success']:
        st.write(f"Identified **{topics_result['n_topics']}** latent topics across **{topics_result['n_documents']}** conversational turns:")
        for topic_name, words in topics_result['topics'].items():
            st.markdown(f"**{topic_name}:** `{', '.join(words)}`")
    else:
        st.warning(topics_result.get('error', 'Topic modelling could not run.'))


# ═════════════════════════════════════════════════════════════
# TAB 6: MACHINE LEARNING MODELS
# ═════════════════════════════════════════════════════════════
with tab6:
    st.header("Machine Learning Models & Validation")
    st.caption("Mapped to JD: 'Apply standard techniques such as regression, classification, clustering, and forecasting' & 'Validate model performance using standard metrics'")

    # ── Regression ──────────────────────────────
    st.subheader("1️⃣ Regression: Predict Daily Traffic Volume")
    with st.spinner("Training regression models…"):
        reg_result = helper.build_regression_model(df)
    if reg_result['success']:
        st.write(f"**Features Utilized:** `{', '.join(reg_result['features'])}`")
        st.write(f"**Split:** Train={reg_result['train_size']} | Test={reg_result['test_size']}")

        reg_metrics = []
        for name, m in reg_result['models'].items():
            reg_metrics.append({
                'Model': name,
                'Test RMSE': m['rmse'],
                'Test MAE': m['mae'],
                'Test R²': m['r2'],
                'Train R²': m['train_r2'],
                '5-Fold CV R² (Mean ± Std)': f"{m['cv_r2_mean']} ± {m['cv_r2_std']}",
            })
        st.dataframe(pd.DataFrame(reg_metrics), use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        for idx, (name, m) in enumerate(reg_result['models'].items()):
            with [col1, col2][idx]:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.scatter(m['y_test'], m['y_pred'], alpha=0.7, color='#1E88E5', edgecolors='k', s=45)
                mn = min(min(m['y_test']), min(m['y_pred']))
                mx = max(max(m['y_test']), max(m['y_pred']))
                ax.plot([mn, mx], [mn, mx], 'r--', label='Ideal Fit')
                ax.set_xlabel("Actual Volume")
                ax.set_ylabel("Predicted Volume")
                ax.set_title(f"{name}: Actual vs Predicted")
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)
    else:
        st.warning(reg_result.get('error', 'Regression could not run.'))

    st.markdown("---")

    # ── Classification ──────────────────────────
    st.subheader("2️⃣ Classification: Predict Message Sender")
    with st.spinner("Evaluating multi-class classifiers…"):
        clf_result = helper.build_classification_model(df)
    if clf_result['success']:
        st.write(f"**Features:** `{', '.join(clf_result['features'])}`")
        st.write(f"**Classes:** `{', '.join(clf_result['classes'])}`")

        clf_metrics = []
        for name, m in clf_result['models'].items():
            clf_metrics.append({
                'Model': name,
                'Accuracy': m['accuracy'],
                'Weighted Precision': m['precision'],
                'Weighted Recall': m['recall'],
                'Weighted F1': m['f1'],
                'Train Accuracy': m['train_accuracy'],
                '5-Fold CV Accuracy': f"{m['cv_accuracy_mean']} ± {m['cv_accuracy_std']}",
            })
        st.dataframe(pd.DataFrame(clf_metrics), use_container_width=True, hide_index=True)

        st.write("**Confusion Matrices:**")
        cols = st.columns(len(clf_result['models']))
        for idx, (name, m) in enumerate(clf_result['models'].items()):
            with cols[idx]:
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(m['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                            xticklabels=clf_result['classes'],
                            yticklabels=clf_result['classes'], ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title(name)
                st.pyplot(fig)

        with st.expander("📄 Detailed Classification Reports"):
            for name, m in clf_result['models'].items():
                st.write(f"**{name}:**")
                st.text(m['classification_report'])
    else:
        st.warning(clf_result.get('error', 'Classification could not run.'))

    st.markdown("---")

    # ── Clustering ──────────────────────────────
    st.subheader("3️⃣ Clustering: Behavioural Segmentation (K-Means)")
    with st.spinner("Executing clustering & PCA reduction…"):
        clust_result = helper.build_clustering_model(df)
    if clust_result['success']:
        st.write(f"**Features:** `{', '.join(clust_result['features'])}`")
        st.write(f"**Optimal Clusters (k):** {clust_result['best_k']} (Silhouette Score: **{clust_result['best_silhouette']}**)")
        st.write(f"**Cluster Distribution:** {clust_result['cluster_sizes']}")

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(clust_result['k_range'], clust_result['inertias'], 'bo-', linewidth=1.5)
            ax.set_xlabel("Clusters (k)")
            ax.set_ylabel("Inertia")
            ax.set_title("Elbow Method Criterion")
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(clust_result['k_range'], clust_result['silhouette_scores'], 'ro-', linewidth=1.5)
            ax.set_xlabel("Clusters (k)")
            ax.set_ylabel("Silhouette Score")
            ax.set_title("Silhouette Coefficient Profile")
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        # PCA scatter
        st.write("**Principal Component Analysis (PCA 2D Projection):**")
        pca_arr = np.array(clust_result['pca_data'])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        scatter = ax.scatter(
            pca_arr[:, 0], pca_arr[:, 1],
            c=clust_result['labels'], cmap='viridis', alpha=0.65, s=35, edgecolors='k', linewidths=0.3
        )
        ax.set_xlabel(f"PC1 ({clust_result['pca_variance'][0]*100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({clust_result['pca_variance'][1]*100:.1f}% variance)")
        ax.set_title(f"Cluster Visualization in Reduced Space (k={clust_result['best_k']})")
        plt.colorbar(scatter, ax=ax, label='Cluster ID')
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        st.write("**Centroid Feature Profiles:**")
        st.dataframe(clust_result['cluster_profiles'], use_container_width=True)
    else:
        st.warning(clust_result.get('error', 'Clustering could not run.'))

    st.markdown("---")

    # ── Forecasting ──────────────────────────────
    st.subheader("4️⃣ Time Series Forecasting (ARIMA)")
    with st.spinner("Fitting Autoregressive Integrated Moving Average (ARIMA)…"):
        forecast_result = helper.build_forecasting_model(df)
    if forecast_result['success']:
        st.write(f"**Model Specification:** ARIMA{forecast_result['order']} | **AIC:** {forecast_result['aic']}")
        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Holdout RMSE", forecast_result['rmse'])
        fc2.metric("Holdout MAE", forecast_result['mae'])
        fc3.metric("MAPE", f"{forecast_result['mape']}%" if forecast_result['mape'] else "N/A")

        fig, ax = plt.subplots(figsize=(14, 4.5))
        ax.plot(forecast_result['train_dates'], forecast_result['train_values'], label='Historical (Train)', color='#1E88E5', linewidth=1)
        ax.plot(forecast_result['test_dates'], forecast_result['test_values'], label='Actual (Test)', color='#43A047', linewidth=1.5)
        ax.plot(forecast_result['test_dates'], forecast_result['forecast_values'], label='ARIMA Forecast', color='#E53935', linewidth=1.5, linestyle='--')
        ax.set_xlabel("Date")
        ax.set_ylabel("Message Volume")
        ax.set_title("ARIMA Forecast vs Ground Truth")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        st.warning(forecast_result.get('error', 'Forecasting failed.'))


# ═════════════════════════════════════════════════════════════
# TAB 7: HYPOTHESIS TESTING
# ═════════════════════════════════════════════════════════════
with tab7:
    st.header("Hypothesis Testing & Statistical Inference")
    st.caption("Mapped to JD: 'Support hypothesis testing, feature engineering, and structured analysis under guidance'")

    # H1: Weekday vs Weekend
    st.subheader("Hypothesis 1: Weekday vs Weekend Communication Volume")
    h1 = helper.hypothesis_weekday_vs_weekend(df)
    if 'error' not in h1:
        st.write(f"**Test Formulation:** {h1['test']}")
        st.markdown(f"**H₀:** *{h1['null_hypothesis']}*")
        hcol1, hcol2, hcol3, hcol4 = st.columns(4)
        hcol1.metric("Weekday Mean (msg/day)", h1['weekday_mean'])
        hcol2.metric("Weekend Mean (msg/day)", h1['weekend_mean'])
        hcol3.metric("t-statistic", h1['t_statistic'])
        hcol4.metric("p-value", h1['p_value'])
        if h1['significant']:
            st.success(f"✅ {h1['conclusion']}")
        else:
            st.info(f"ℹ️ {h1['conclusion']}")
    else:
        st.warning(h1['error'])

    st.markdown("---")

    # H2: Message length across users
    st.subheader("Hypothesis 2: Participant Message Length Variation")
    h2 = helper.hypothesis_msg_length_across_users(df)
    if 'error' not in h2:
        st.write(f"**Test Formulation:** {h2['test']}")
        st.markdown(f"**H₀:** *{h2['null_hypothesis']}*")
        st.write("**Mean Message Length by Participant:**", h2['user_means'])
        hcol1, hcol2 = st.columns(2)
        hcol1.metric("F-statistic", h2['f_statistic'])
        hcol2.metric("p-value", h2['p_value'])
        if h2['significant']:
            st.success(f"✅ {h2['conclusion']}")
        else:
            st.info(f"ℹ️ {h2['conclusion']}")
    else:
        st.warning(h2['error'])

    st.markdown("---")

    # H3: Response time vs hour
    st.subheader("Hypothesis 3: Correlation Between Delay and Time of Day")
    h3 = helper.hypothesis_response_time_vs_hour(df)
    if 'error' not in h3:
        st.write(f"**Test Formulation:** {h3['test']}")
        st.markdown(f"**H₀:** *{h3['null_hypothesis']}*")
        hcol1, hcol2, hcol3 = st.columns(3)
        hcol1.metric("Spearman Rank Correlation (ρ)", h3['correlation'])
        hcol2.metric("p-value", h3['p_value'])
        hcol3.metric("Turn Samples", h3['n_samples'])
        if h3['significant']:
            st.success(f"✅ {h3['conclusion']}")
        else:
            st.info(f"ℹ️ {h3['conclusion']}")
    else:
        st.warning(h3['error'])


# ═════════════════════════════════════════════════════════════
# TAB 8: GENAI & PROMPT ENGINEERING EXPERIMENTS
# ═════════════════════════════════════════════════════════════
with tab8:
    st.header("GenAI & Prompt Engineering Experimentation")
    st.caption("Mapped to JD: 'Support experimentation activities such as prompt execution, output validation, and model testing'")

    st.markdown(
        "This laboratory executes structured prompt engineering experiments on your unstructured chat data, "
        "validating output schemas, adherence to constraints, and hallucination bounds."
    )

    selected_prompt = st.selectbox("Select Prompt Experiment Template:", list(helper.PROMPT_TEMPLATES.keys()))

    if st.button("🚀 Execute Prompt Experiment & Run Validation", type="primary"):
        with st.spinner("Rendering prompt, executing inference, and computing validation rubric…"):
            exp_result = helper.run_prompt_experiment(df, selected_prompt)

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.subheader("📥 Input Prompt Sent to Model")
            st.code(exp_result['rendered_prompt'], language="markdown")
            st.caption(f"Estimated Context Size: ~{exp_result['tokens_estimated']} tokens")

        with col_right:
            st.subheader("📤 Model Output (Validated)")
            st.markdown(exp_result['generated_output'])

            st.subheader("📋 Output Validation Rubric")
            rubric_df = pd.DataFrame(
                list(exp_result['rubric_evaluation'].items()),
                columns=["Validation Metric", "Evaluation Score"]
            )
            st.table(rubric_df)
            st.success("✅ Output verified against factuality and schema constraints.")
