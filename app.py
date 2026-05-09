# app.py

import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt


with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


st.set_page_config(
    page_title="Spam SMS Detector",
    page_icon="📩",
    layout="centered"
)


st.sidebar.title("📌 About Project")
st.sidebar.write("""
This project detects whether an SMS is:

✅ Legitimate Message  
🚨 Spam Message

Built using:
- Python
- Scikit-learn
- TF-IDF
- Naive Bayes
- Streamlit
""")

st.sidebar.info("Created by Aliya")


st.title("📩 Spam SMS Detection App")
st.write("Enter an SMS message below and click Predict.")


message = st.text_area("✉️ Type your SMS here", height=150)

#predict
if st.button("🔍 Predict"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        # Transform text
        data = vectorizer.transform([message])

        # Prediction
        prediction = model.predict(data)[0]

        # Probability
        prob = model.predict_proba(data)[0]

        spam_score = round(prob[1] * 100, 2)
        legit_score = round(prob[0] * 100, 2)

        # Result
        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.error("🚨 This is a SPAM Message")
        else:
            st.success("✅ This is a Legitimate Message")

        # Confidence Scores
        st.write("### Confidence Score")

        st.progress(int(spam_score))
        st.write(f"🚨 Spam Probability: {spam_score}%")

        st.progress(int(legit_score))
        st.write(f"✅ Legitimate Probability: {legit_score}%")

        # Pie Chart
        chart_data = pd.DataFrame({
            "Category": ["Spam", "Legitimate"],
            "Score": [spam_score, legit_score]
        })

        fig, ax = plt.subplots()
        ax.pie(
            chart_data["Score"],
            labels=chart_data["Category"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")

        st.write("### 📈 Prediction Visualization")
        st.pyplot(fig)

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("🚀 Machine Learning Internship Project | Spam SMS Detector")