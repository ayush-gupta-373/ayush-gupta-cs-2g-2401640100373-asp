import random
import json
import pickle
import re
from flask import Flask, request, render_template, jsonify

# -----------------
# Text cleaning function
# -----------------
def clean_text(text):
    # Lowercase and remove extra spaces (keep meaningful characters)
    return text.lower().strip()

# -----------------
# Load intents
# -----------------
with open("intents.json") as file:
    data = json.load(file)

# Prepare training data
X = []
y = []
responses = {}

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(clean_text(pattern))
        y.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

# -----------------
# Train ML model (Tfidf + MLPClassifier for better sentence understanding)
# -----------------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), MLPClassifier(hidden_layer_sizes=(50,), max_iter=500))
model.fit(X, y)

# Save model
with open("chatbot_model.pkl", "wb") as f:
    pickle.dump((model, responses), f)

# -----------------
# Flask app
# -----------------
app = Flask(__name__)

# Load model
with open("chatbot_model.pkl", "rb") as f:
    model, responses = pickle.load(f)

# Registrations
registrations = []

# Photos
photos = {
    "Hostel": "/static/hostel.jpg",
    "Classroom": "/static/classroom.jpg",
    "Library": "/static/library.jpg",
    "Basketball Ground": "/static/basketball.jpg",
    "Auditorium": "/static/auditorium.jpg"
}

# Documents
documents = [
    "10th Marksheet",
    "12th Marksheet",
    "Graduation Marksheet (for PG course)",
    "Income Certificate",
    "Gap Certificate (if applicable)",
    "Caste Certificate (if applicable)"
]

# -----------------
# Routes
# -----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def chatbot_response():
    msg = request.args.get("msg", "")
    cleaned_msg = clean_text(msg)

    # -----------------
    # Explicit keyword matching for fees
    # -----------------
    fee_lower = msg.lower()
    if "b.tech" in fee_lower or "b tech" in fee_lower:
        tag = "fees_btech"
    elif "mba" in fee_lower:
        tag = "fees_mba"
    elif "m.tech" in fee_lower or "m tech" in fee_lower:
        tag = "fees_mtech"
    elif "mca" in fee_lower:
        tag = "fees_mca"
    else:
        # ML model prediction
        try:
            probs = model.predict_proba([cleaned_msg])[0]
            tags = model.classes_
            max_index = probs.argmax()
            max_prob = probs[max_index]

            # Confidence threshold
            if max_prob < 0.4:
                tag = "fallback"
            else:
                tag = tags[max_index]
        except Exception:
            tag = "fallback"

    # -----------------
    # Friendly fallback message
    # -----------------
    if tag == "fallback":
        return "Sorry, I couldn't find an exact answer. You can ask about admission, fees, courses, placements, or facilities."

    return random.choice(responses[tag])

@app.route("/register", methods=["POST"])
def register():
    data = request.get_json()
    name = data.get("name", "").strip()
    mobile = data.get("mobile", "").strip()
    parents = data.get("parents", "").strip()
    course = data.get("course", "").strip()

    if not name or not mobile or not parents or not course:
        return jsonify({"error": "All fields are required!"}), 400
    if not mobile.isdigit() or len(mobile) != 10:
        return jsonify({"error": "Invalid mobile number!"}), 400

    # Overwrite duplicate mobile
    global registrations
    registrations = [r for r in registrations if r["mobile"] != mobile]

    registrations.append(data)
    return jsonify({"message": "Registration successful!"})

@app.route("/view_registrations")
def view_registrations():
    return jsonify(registrations)

@app.route("/photos")
def get_photos():
    return jsonify(photos)

# -----------------
# Updated FAQ: only one pattern per tag
# -----------------
@app.route("/faq")
def get_faq():
    faq_list = []
    for intent in data["intents"]:
        if intent["patterns"]:
            # Take only the first pattern of each tag
            pattern = intent["patterns"][0]
            faq_list.append({"question": pattern, "answer": random.choice(intent["responses"])})
    return jsonify(faq_list)

@app.route("/documents")
def get_documents():
    return jsonify(documents)

if __name__ == "__main__":
    app.run(debug=True)
