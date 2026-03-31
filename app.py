import streamlit as st
from transformers import pipeline

# Page setup
st.set_page_config(page_title="NLP Analyzer", page_icon="🤖")

st.title("🤖 NLP Text Analyzer")
st.write("Analyze Sentiment, Emotion, Toxicity, Topic & Entities")

# Load models (cached)
@st.cache_resource
def load_models():
    sentiment = pipeline("sentiment-analysis")

    emotion = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

    toxicity = pipeline(
        "text-classification",
        model="unitary/toxic-bert"
    )

    topic_classifier = pipeline("zero-shot-classification")

    # FIXED HERE
    ner = pipeline("ner", aggregation_strategy="simple")

    return sentiment, emotion, toxicity, topic_classifier, ner

sentiment, emotion, toxicity, topic_classifier, ner = load_models()

# Input
text = st.text_area("Enter your text here:")

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        st.subheader("🔍 Results")

        # Sentiment
        st.write("### 👉 Sentiment")
        st.write(sentiment(text))

        # Emotion
        st.write("### 👉 Emotion")
        st.write(emotion(text))

        # Toxicity
        st.write("### 👉 Toxicity")
        st.write(toxicity(text))

        # Topic Classification
        labels = ["technology", "sports", "politics", "education", "entertainment"]
        st.write("### 👉 Topic Classification")
        st.write(topic_classifier(text, labels))

        # Named Entities (clean display)
        st.write("### 👉 Named Entities")
        entities = ner(text)

        if len(entities) == 0:
            st.write("No entities found")
        else:
            for ent in entities:
                st.write(f"**{ent['word']}** → {ent['entity_group']}")