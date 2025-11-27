import json
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------ LOAD FAQ DATA ---------------
with open("faqs.json", "r") as f:
    data = json.load(f)

faq_questions = [item["question"] for item in data["faqs"]]
faq_answers = [item["answer"] for item in data["faqs"]]

# ------------ NLP PREPROCESSING ---------------

def preprocess_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    return text

processed_questions = [preprocess_text(q) for q in faq_questions]

# ------------ TF-IDF VECTOR CREATION ------------
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# ------------ CHATBOT LOGIC ---------------------
def get_answer(user_query):
    user_query_processed = preprocess_text(user_query)
    user_vector = vectorizer.transform([user_query_processed])

    similarity_scores = cosine_similarity(user_vector, faq_vectors)

    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]

    if best_score < 0.2:
        return "Sorry, I couldn't understand your question."

    return faq_answers[best_match_index]

# ------------ RUNNING CHATBOT --------------------
print("🤖 FAQ Chatbot (type 'exit' to stop)")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = get_answer(user_input)
    print("Bot:", response)
