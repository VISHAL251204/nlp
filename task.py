import pandas as pd
import nltk
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
nltk.download('punkt')
nltk.download('stopwords')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
data = {
    "message": [
        "Win money now!!!",
        "Hello how are you",
        "Claim your free prize",
        "Let's meet tomorrow",
        "Congratulations you won a lottery",
        "Are you coming to class"
    ],
    "label": ["spam", "ham", "spam", "ham", "spam", "ham"]
}

df = pd.DataFrame(data)
stop_words = set(stopwords.words('english'))
def clean_text(text):
    text = text.lower()  
    words = word_tokenize(text)  
    words = [w for w in words if w not in string.punctuation]
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
df["cleaned"] = df["message"].apply(clean_text)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["cleaned"])
y = df["label"].map({"ham": 0, "spam": 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=1))
new_msg = ["Free money offer just for you"]
new_clean = [clean_text(msg) for msg in new_msg]
new_vec = vectorizer.transform(new_clean)
prediction = model.predict(new_vec)
print("\nNew Message Prediction:", "Spam" if prediction[0] == 1 else "Ham")