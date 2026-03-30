import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

text = "I have 2 apples and 5 bananas"
words = word_tokenize(text.lower())

stop_words = set(stopwords.words('english'))

filtered = [w for w in words if w.isalpha() and w not in stop_words]

print(filtered)