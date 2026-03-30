from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = ["I love this product", "This is the worst experience", "I am very happy with the service", "I will never buy this again" ,
         "Absolutely fantastic! Highly recommend", "Terrible quality, do not buy", "I am satisfied with my purchase", "Worst customer service ever"    ]

labels = [1, 0, 1, 0, 1, 0, 1, 0]

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model = model.fit(X, labels)

test = ["I love food "]
test_vec = vectorizer.transform(test)

predictions = model.predict(test_vec)
print(predictions)


