from transformers import pipeline

classifier = pipeline('sentiment-analysis')

result = classifier("I hate you ")
print(result)

result1 = classifier("I love you ")
print(result1)
