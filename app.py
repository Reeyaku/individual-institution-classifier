import streamlit as st
import re
from google import genai


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------------
# Rule-Based Fallback
# Used only if Gemini fails
# -----------------------------
def rule_based_fallback(business_name):
    name = clean_text(business_name)

    institution_terms = [
        "academy", "institute", "clinic", "hospital", "salon", "studio",
        "agency", "firm", "group", "club", "centre", "center", "school",
        "tutorials", "classes", "company", "services", "solutions",
        "associates", "partners", "llp", "limited", "ltd", "pvt"
    ]

    individual_terms = [
        "artist", "teacher", "trainer", "coach", "instructor", "reader",
        "astrologer", "consultant", "doctor", "dr", "lawyer", "advocate",
        "chef", "tutor", "photographer", "therapist", "freelancer",
        "dancer", "singer", "plumber", "electrician", "carpenter",
        "technician", "makeup", "mehendi", "nutritionist"
    ]

    for term in institution_terms:
        if term in name:
            return "Institution"

    for term in individual_terms:
        if term in name:
            return "Individual"

    return "Unknown"


# -----------------------------
# Gemini LLM Classification
# -----------------------------
def llm_prediction(business_name):
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
        client = genai.Client(api_key=api_key)

        prompt = f"""
You are an expert business listing classifier for Indian local business names.

Classify the given business name as exactly one of:
Individual
Institution

Definitions:

Individual:
A listing that represents a single person, independent professional, freelancer,
or person-led service. This includes a person offering a skill, talent, service,
teaching, consultation, performance, training, repair, wellness, beauty, legal,
medical, spiritual, creative, or home service.

Institution:
A listing that represents an organization, company, brand, shop, academy,
institute, clinic, hospital, salon, studio, agency, firm, group, club, centre,
center, school, tutorials business, service center, chain, corporate entity,
or establishment.

Reasoning rules:
- If the business name sounds like a person or individual professional offering a service, classify as Individual.
- If the name is a person's name followed by a profession, classify as Individual.
- If the final role describes a person/profession such as dancer, teacher, trainer, coach, instructor, reader, artist, consultant, doctor, lawyer, chef, tutor, photographer, therapist, or freelancer, classify as Individual.
- If the name suggests a place, organization, academy, club, institute, tutorials, clinic, studio, company, firm, group, center, or established business entity, classify as Institution.
- Do not classify an individual service provider as Institution only because they provide a service.
- Do not classify an organization as Individual only because it contains a person's name.
- Classify by intent and meaning, not just by keywords.

Examples:

Riya Dancer -> Individual
Bright Dance Teacher -> Individual
Rahul Stock Market Trainer -> Individual
Pranay Tarot Reader -> Individual
Rajat Astrologer -> Individual
Aakash Career Consultant -> Individual
Sneha Makeup Artist -> Individual
Karan Personal Tutor -> Individual
Meera Yoga Instructor -> Individual
Arjun Legal Consultant -> Individual
Priya Fitness Coach -> Individual

Riya Dance Academy -> Institution
Bright Future Tutorials -> Institution
Karan Tutorials -> Institution
Riya Diving Club -> Institution
Apollo Clinic -> Institution
Urban Company -> Institution
Glow Yoga Institute -> Institution
Pranay Tarot Academy -> Institution
Riya Wellness Studio -> Institution
Elite Dance Studio -> Institution

Business Name:
"{business_name}"

Return only one word:
Individual
or
Institution
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        result = response.text.strip().lower()

        if "individual" in result:
            return "Individual", "Gemini"
        elif "institution" in result:
            return "Institution", "Gemini"
        else:
            return "Unknown", "Gemini"

    except Exception:
        return "LLM Failed", "Fallback"


# -----------------------------
# Final Prediction
# -----------------------------
def final_prediction(business_name):
    llm_result, source = llm_prediction(business_name)

    if llm_result in ["Individual", "Institution"]:
        return llm_result, False

    fallback_result = rule_based_fallback(business_name)

    if fallback_result in ["Individual", "Institution"]:
        return fallback_result, True

    return "Unknown", True


# -----------------------------
# Streamlit UI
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
    <div class="hero-title">Individual vs Institution Classifier</div>
    <div class="hero-subtitle">
        AI-powered semantic business name classification
    </div>
</div>
""", unsafe_allow_html=True)

business_name = st.text_input(
    "",
    placeholder="Enter a business name..."
)

predict_button = st.button("Classify Business", width="stretch")

if predict_button:

    if business_name.strip() == "":
        st.warning("Please enter a business name.")

    else:
        prediction, used_fallback = final_prediction(business_name)
        if used_fallback:
            st.warning(
        "AI classification service is temporarily unavailable due to API quota limits or high usage. A backup classification method was used to generate this result."
    )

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

            st.success("This business appears to be operated by an individual professional.")

        elif prediction == "Institution":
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

            st.success("This business appears to be operated as an institution or organization.")

        else:
            st.warning("Unable to classify this business name clearly.")

        #st.caption(f"Prediction source: {source}")