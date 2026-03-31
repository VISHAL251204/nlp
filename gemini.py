import google.generativeai as genai
from dotenv import load_dotenv
import os 
load_dotenv()

genai.configure(api_key= os.getenv("GOOGLE_GEMINI_API_KEY"))

model=genai.GenerativeModel("gemini-2.5-flash")

while True:
 n=input("Enter your query: ")
 if n.lower() == "exit":
  break
 response = model.generate_content(
    n
)
 print(response.text)