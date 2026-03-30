from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["Natural Language Processing (NLP) is a branch of artificial intelligence "
"(AI) that enables computers to understand, interpret, generate, and manipulate human "
"language. It bridges the gap between human communication and computer understanding by"
" analyzing structure, meaning, and context in spoken or written text. Key techniques "
"include tokenization, sentiment analysis, and machine translation"] 

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(docs)

print(vectorizer.get_feature_names_out())
print(X.toarray())