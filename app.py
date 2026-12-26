
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Insight AI",
    page_icon="📊",
    layout="wide"
)

# LOAD MODEL
@st.cache_resource
def load_model():

    model = joblib.load("models/best_model.pkl")

    with open("models/model_info.json") as file:
        info = json.load(file)

    return model, info


if not os.path.exists("models/best_model.pkl"):
    st.error("Model not found. Run python train_model.py first.")
    st.stop()

model, info = load_model()

# SIDEBAR
st.sidebar.title("📊 Customer Insight AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Sentiment Prediction",
        "Bulk Analysis",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("Selected ML Model")
st.sidebar.info(info["best_model"])

st.sidebar.metric(
    "Test Accuracy",
    f'{info["accuracy"] * 100:.2f}%'
)

# DASHBOARD
if page == "Dashboard":

    st.title("📊 Customer Insight AI")

    st.write(
        "Customer Review Sentiment Intelligence System"
    )

    st.subheader("Model Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Training Reviews",
        f'{info["training_reviews"]:,}'
    )

    c2.metric(
        "Testing Reviews",
        f'{info["testing_reviews"]:,}'
    )

    c3.metric(
        "Macro F1 Score",
        f'{info["macro_f1"]:.3f}'
    )

    st.divider()

    st.subheader("Machine Learning Model Comparison")

    comparison = pd.DataFrame(info["comparison"])

    chart_data = comparison.set_index("Model")[
        ["Accuracy", "F1 Score"]
    ]

    st.bar_chart(chart_data)

    st.caption(
        "Performance values are from the independent test set."
    )

# SENTIMENT PREDICTION
elif page == "Sentiment Prediction":

    st.title("😊 Sentiment Prediction")

    st.write(
        "Enter a customer review to identify its sentiment."
    )

    review = st.text_area(
        "Customer Review",
        placeholder="Example: I love this product. Excellent quality!"
    )

    if st.button("Analyse Sentiment", type="primary"):

        if review.strip():

            prediction = model.predict([review])[0]

            st.divider()

            if prediction == "positive":

                st.success("😊 Positive Customer Review")

            elif prediction == "negative":

                st.error("😞 Negative Customer Review")

            else:

                st.info("😐 Neutral Customer Review")

            st.subheader("Prediction Details")

            st.write(
                "Predicted Sentiment:",
                prediction.title()
            )

            # Show confidence only for models with predict_proba
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba([review])[0]

                confidence = max(probabilities) * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.caption(
                    "Model probability is not a guarantee of correctness."
                )

            else:

                st.caption(
                    "Confidence probabilities are not available "
                    "for the selected Linear SVM model."
                )

        else:

            st.warning("Please enter a customer review.")

# BULK ANALYSIS
elif page == "Bulk Analysis":

    st.title("📁 Bulk Customer Review Analysis")

    st.write(
        "Upload a CSV file containing a column named review."
    )

    uploaded = st.file_uploader(
        "Upload Customer Review CSV",
        type=["csv"]
    )

    if uploaded is not None:

        df = pd.read_csv(uploaded)

        if "review" not in df.columns:

            st.error(
                "Your CSV file must contain a review column."
            )

        else:

            df["review"] = (
                df["review"].fillna("").astype(str)
            )

            df["predicted_sentiment"] = model.predict(
                df["review"]
            )

            st.success("Customer reviews analysed successfully!")

            st.dataframe(
                df,
                use_container_width=True
            )

            counts = df["predicted_sentiment"].value_counts()

            st.subheader("Sentiment Distribution")

            st.bar_chart(counts)

            st.download_button(
                "Download Analysis Report",
                data=df.to_csv(index=False),
                file_name="customer_sentiment_report.csv",
                mime="text/csv"
            )

# MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("📈 Model Performance Evaluation")

    comparison = pd.DataFrame(info["comparison"])

    st.subheader("Algorithm Comparison")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.subheader("Classification Report")

    with open(
        "reports/classification_report.txt"
    ) as file:

        st.code(file.read())

    st.subheader("Confusion Matrix")

    st.image(
        "reports/confusion_matrix.png",
        use_container_width=True
    )

    st.subheader("Selected Algorithm")

    st.success(info["best_model"])

# ABOUT PROJECT
elif page == "About Project":

    st.title("About Customer Insight AI")

    st.write("""
    Customer Insight AI is a Natural Language Processing
    and Machine Learning-based application.

    OBJECTIVE:
    To analyse customer reviews and classify their sentiment.

    SENTIMENT CATEGORIES:
    1. Positive
    2. Negative
    3. Neutral

    MACHINE LEARNING ALGORITHMS:
    1. Logistic Regression
    2. Multinomial Naive Bayes
    3. Linear Support Vector Machine

    FEATURE EXTRACTION:
    TF-IDF Vectorization

    TECHNOLOGIES:
    Python, Streamlit, Pandas, Scikit-learn,
    Matplotlib and Joblib.

    APPLICATION:
    Customer feedback analysis and sentiment monitoring.
    """)

    st.info(
        "Developed as an NLP and Machine Learning project."
    )
