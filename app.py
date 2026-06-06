import streamlit as st
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# -----------------------------
# 1. Dataset
# -----------------------------
data = [
    # Individual
    ("Surbhi Makeup Artist", "Individual"),
    ("Priya Mehendi Artist", "Individual"),
    ("Riya Bridal Makeup Artist", "Individual"),
    ("Anjali Hair Stylist", "Individual"),
    ("Neha Nail Artist", "Individual"),
    ("Kavya Freelance Makeup Artist", "Individual"),
    ("Pooja Beauty Consultant", "Individual"),
    ("Freelance Hair Stylist", "Individual"),
    ("Independent Makeup Artist", "Individual"),
    ("Dr Anil Kumar", "Individual"),
    ("Dr Priya Sharma", "Individual"),
    ("Dr Ramesh Cardiologist", "Individual"),
    ("Dr Sneha Dentist", "Individual"),
    ("Raju Plumber", "Individual"),
    ("Suresh Electrician", "Individual"),
    ("Amit Carpenter", "Individual"),
    ("Ravi AC Technician", "Individual"),
    ("Manoj Painter", "Individual"),
    ("Advocate Ramesh Rao", "Individual"),
    ("Lawyer Priya Nair", "Individual"),
    ("Advocate Arjun Mehta", "Individual"),
    ("Sanjay Legal Consultant", "Individual"),

    # Institution
    ("Hebbal Beauty Parlour", "Institution"),
    ("Lakme Salon", "Institution"),
    ("Glow Beauty Studio", "Institution"),
    ("Urban Beauty Lounge", "Institution"),
    ("Blush Bridal Studio", "Institution"),
    ("Radiance Skin and Hair Clinic", "Institution"),
    ("Elite Beauty Academy", "Institution"),
    ("Apollo Clinic", "Institution"),
    ("Manipal Hospital", "Institution"),
    ("Fortis Healthcare", "Institution"),
    ("Narayana Health", "Institution"),
    ("City Dental Clinic", "Institution"),
    ("Care Diagnostics", "Institution"),
    ("Urban Company", "Institution"),
    ("Quick Fix Services", "Institution"),
    ("Home Care Solutions", "Institution"),
    ("Reliable Plumbing Services", "Institution"),
    ("City Electric Works", "Institution"),
    ("Rao Legal Associates", "Institution"),
    ("Sharma and Partners", "Institution"),
    ("Justice Law Firm", "Institution"),
    ("Legal Aid Centre", "Institution"),
    ("Lex Group", "Institution"),
    ("Tata Consultancy Services", "Institution"),
    ("Reliance Industries", "Institution"),
    ("Infosys Limited", "Institution"),
    ("Aditya Birla Group", "Institution"),
    ("Mahindra Group", "Institution"),
    ("ABC Groups", "Institution"),
]

df = pd.DataFrame(data, columns=["business_name", "label"])


# -----------------------------
# 2. Text Cleaning
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_name"] = df["business_name"].apply(clean_text)


# -----------------------------
# 3. Rule-Based Feature Logic
# -----------------------------
individual_keywords = [
    "artist",
    "makeup artist",
    "mehendi artist",
    "stylist",
    "designer",
    "freelance",
    "freelancer",
    "independent",
    "consultant",
    "doctor",
    "dr",
    "advocate",
    "lawyer",
    "plumber",
    "electrician",
    "carpenter",
    "technician",
    "painter",
    "advisor",
    "specialist",
    "physiotherapist",
    "dentist",
    "dermatologist",
    "cardiologist",
    "gynecologist",
    "pediatrician"
]

institution_keywords = [
    "salon",
    "parlour",
    "studio",
    "academy",
    "clinic",
    "hospital",
    "diagnostics",
    "centre",
    "center",
    "services",
    "solutions",
    "company",
    "group",
    "groups",
    "associates",
    "partners",
    "firm",
    "llp",
    "limited",
    "ltd",
    "pvt",
    "private limited",
    "enterprise",
    "enterprises",
    "trust",
    "foundation",
    "association",
    "consultancy",
    "works",
    "maintenance",
    "care",
    "lounge",
    "industries",
    "bank",
    "school",
    "college",
    "university",
    "corporation",
    "agency"
]


def rule_based_prediction(name):
    name = clean_text(name)

    for word in institution_keywords:
        if word in name:
            return "Institution", f"Detected institution indicator: '{word}'"

    for word in individual_keywords:
        if word in name:
            return "Individual", f"Detected individual indicator: '{word}'"

    return None, "No strong keyword indicator found. Machine learning model was used."


# -----------------------------
# 4. Model Training
# -----------------------------
X = df["clean_name"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=1000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="Institution")
recall = recall_score(y_test, y_pred, pos_label="Institution")
f1 = f1_score(y_test, y_pred, pos_label="Institution")


import streamlit as st
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# -----------------------------
# Dataset
# -----------------------------
data = [
    # Individual
    ("Surbhi Makeup Artist", "Individual"),
    ("Priya Mehendi Artist", "Individual"),
    ("Riya Bridal Makeup Artist", "Individual"),
    ("Anjali Hair Stylist", "Individual"),
    ("Neha Nail Artist", "Individual"),
    ("Kavya Freelance Makeup Artist", "Individual"),
    ("Pooja Beauty Consultant", "Individual"),
    ("Freelance Hair Stylist", "Individual"),
    ("Independent Makeup Artist", "Individual"),
    ("Dr Anil Kumar", "Individual"),
    ("Dr Priya Sharma", "Individual"),
    ("Dr Ramesh Cardiologist", "Individual"),
    ("Dr Sneha Dentist", "Individual"),
    ("Raju Plumber", "Individual"),
    ("Suresh Electrician", "Individual"),
    ("Amit Carpenter", "Individual"),
    ("Ravi AC Technician", "Individual"),
    ("Manoj Painter", "Individual"),
    ("Advocate Ramesh Rao", "Individual"),
    ("Lawyer Priya Nair", "Individual"),
    ("Advocate Arjun Mehta", "Individual"),
    ("Sanjay Legal Consultant", "Individual"),

    # Institution
    ("Hebbal Beauty Parlour", "Institution"),
    ("Lakme Salon", "Institution"),
    ("Glow Beauty Studio", "Institution"),
    ("Urban Beauty Lounge", "Institution"),
    ("Blush Bridal Studio", "Institution"),
    ("Radiance Skin and Hair Clinic", "Institution"),
    ("Elite Beauty Academy", "Institution"),
    ("Apollo Clinic", "Institution"),
    ("Manipal Hospital", "Institution"),
    ("Fortis Healthcare", "Institution"),
    ("Narayana Health", "Institution"),
    ("City Dental Clinic", "Institution"),
    ("Care Diagnostics", "Institution"),
    ("Urban Company", "Institution"),
    ("Quick Fix Services", "Institution"),
    ("Home Care Solutions", "Institution"),
    ("Reliable Plumbing Services", "Institution"),
    ("City Electric Works", "Institution"),
    ("Rao Legal Associates", "Institution"),
    ("Sharma and Partners", "Institution"),
    ("Justice Law Firm", "Institution"),
    ("Legal Aid Centre", "Institution"),
    ("Lex Group", "Institution"),
    ("Tata Consultancy Services", "Institution"),
    ("Reliance Industries", "Institution"),
    ("Infosys Limited", "Institution"),
    ("Aditya Birla Group", "Institution"),
    ("Mahindra Group", "Institution"),
    ("ABC Groups", "Institution"),
]

df = pd.DataFrame(data, columns=["business_name", "label"])


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_name"] = df["business_name"].apply(clean_text)


# -----------------------------
# Rule-Based Logic
# -----------------------------
individual_keywords = [
    "artist", "makeup artist", "mehendi artist", "stylist", "designer",
    "freelance", "freelancer", "independent", "consultant", "doctor", "dr",
    "advocate", "lawyer", "plumber", "electrician", "carpenter", "technician",
    "painter", "advisor", "specialist", "physiotherapist", "dentist",
    "dermatologist", "cardiologist", "gynecologist", "pediatrician"
]

institution_keywords = [
    "salon", "parlour", "studio", "academy", "clinic", "hospital",
    "diagnostics", "centre", "center", "services", "solutions",
    "company", "group", "groups", "associates", "partners", "firm",
    "llp", "limited", "ltd", "pvt", "private limited", "enterprise",
    "enterprises", "trust", "foundation", "association", "consultancy",
    "works", "maintenance", "care", "lounge", "industries", "bank",
    "school", "college", "university", "corporation", "agency"
]


def rule_based_prediction(name):
    name = clean_text(name)

    for word in institution_keywords:
        if word in name:
            return "Institution", f"Detected institution indicator: '{word}'"

    for word in individual_keywords:
        if word in name:
            return "Individual", f"Detected individual indicator: '{word}'"

    return None, "No strong keyword found. Machine learning model was used."


# -----------------------------
# Model Training
# -----------------------------
X = df["clean_name"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=1000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)


# -----------------------------
# 5. Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="Individual vs Institution Classifier",
    page_icon="🏢",
    layout="centered"
)

st.markdown("""
<style>
.block-container {
    max-width: 850px;
    padding-top: 2.5rem;
}

.hero {
    padding: 34px 28px;
    border-radius: 24px;
    background: linear-gradient(135deg, #DDEEFF 0%, #F2F8FF 100%);
    color: #4B6A88;
    text-align: center;
    margin-bottom: 45px;
    box-shadow: 0 10px 25px rgba(120, 160, 200, 0.18);
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero-subtitle {
    font-size: 17px;
    color: #5f7892;
}

.prediction-label {
    text-align: center;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 14px;
    color: #2D4F73;
}

div.stButton > button {
    background-color: #CFE8FF;
    color: #24476B;
    border: none;
    border-radius: 12px;
    height: 50px;
    font-weight: 700;
    font-size: 16px;
}

div.stButton > button:hover {
    background-color: #B8D8F8;
    color: #24476B;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <div class="hero-title">🏢 Individual vs Institution Classifier</div>
    <div class="hero-subtitle">
        AI-powered business name classification
    </div>
</div>
""", unsafe_allow_html=True)


business_name = st.text_input(
    "",
    placeholder="🔍 Enter a business name..."
)

predict_button = st.button("Classify Business", width="stretch")


if predict_button:

    if business_name.strip() == "":
        st.warning("Please enter a business name.")

    else:
        rule_prediction, reason = rule_based_prediction(business_name)
        clean_input = clean_text(business_name)

        if rule_prediction:
            prediction = rule_prediction
        else:
            prediction = model.predict([clean_input])[0]

        st.markdown("<br>", unsafe_allow_html=True)

        if prediction == "Individual":
            st.markdown(
                """
                <div style='text-align:center;
                            font-size:48px;
                            font-weight:800;
                            color:#4B6A88;
                            margin-bottom:15px;'>
                    👤 Individual
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(
                "This business appears to be operated by an individual professional."
            )

        else:
            st.markdown(
                """
                <div style='text-align:center;
                            font-size:48px;
                            font-weight:800;
                            color:#4B6A88;
                            margin-bottom:15px;'>
                    🏢 Institution
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(
                "This business appears to be operated as an institution or organization."
            )