import streamlit as st
import qrcode
import pyzbar.pyzbar as pyzbar
import json
import io
from PIL import Image
import requests
import torch
from transformers import AutoTokenizer, AutoModel
import googletrans
import speech_recognition as sr
from gtts import gTTS
import os
import tempfile
import time

# --- Part 1: Initial Setup and Model Loading ---
st.title("AI Medical Prescription Verification")
st.markdown("---")

# Load IBM Granite Embedding Model for NLP tasks
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-embedding-english-r2")
    model = AutoModel.from_pretrained("ibm-granite/granite-embedding-english-r2")
    return tokenizer, model

tokenizer, model = load_model()

# --- Part 2: Mock Drug Database and APIs ---
# Using a mock database for demonstration. In a real-world scenario, you'd use a clinical API like RxNorm, DrugBank, or a proprietary one.
MOCK_DRUG_DB = {
    "acetaminophen": {
        "interactions": {
            "warfarin": "Increases risk of bleeding. Consult a doctor.",
            "alcohol": "Increases risk of liver damage."
        },
        "age_dosage": {
            "adult": "500-1000 mg every 4-6 hours.",
            "child": "Consult a pediatrician for weight-based dosage."
        },
        "alternatives": ["ibuprofen", "aspirin"],
        "description": "A common pain reliever and fever reducer."
    },
    "warfarin": {
        "interactions": {
            "acetaminophen": "Increases risk of bleeding. Consult a doctor.",
            "ibuprofen": "Increases risk of serious bleeding.",
            "ginkgo biloba": "Can increase risk of bleeding."
        },
        "age_dosage": {
            "adult": "2-10 mg once daily, as prescribed.",
            "child": "Not recommended for children."
        },
        "alternatives": ["heparin", "dabigatran"],
        "description": "An anticoagulant used to prevent blood clots."
    },
    "amoxicillin": {
        "interactions": {
            "methotrexate": "Increases methotrexate toxicity.",
            "allopurinol": "Increases risk of skin rash."
        },
        "age_dosage": {
            "adult": "250-500 mg every 8 hours.",
            "child": "Consult a pediatrician for weight-based dosage."
        },
        "alternatives": ["cephalexin", "doxycycline"],
        "description": "A penicillin antibiotic used to treat bacterial infections."
    }
}

# Mock API for Pill Recognition (Placeholder)
# This would be a more complex computer vision model. For this demo, it's a simple lookup.
def recognize_pill_from_image(image):
    # This is a placeholder for a real computer vision model.
    # In a real app, you'd process the image to identify the pill's shape, color, and markings.
    st.image(image, caption="Uploaded Pill Image", use_column_width=True)
    st.warning("⚠️ **Pill Recognition is a complex Computer Vision task.** This is a mock function. A real solution requires a trained model (e.g., YOLO, a custom CNN) on a large dataset of pill images.")
    
    # Simple mock logic
    if "acetaminophen" in str(image).lower():
        return "acetaminophen"
    elif "warfarin" in str(image).lower():
        return "warfarin"
    else:
        return "Unknown Pill"

# --- Part 3: Language and Voice Support Functions ---
def speak(text, lang='en'):
    """Converts text to speech and plays it."""
    with tempfile.NamedTemporaryFile(delete=False) as fp:
        tts = gTTS(text=text, lang=lang)
        tts.save(f"{fp.name}.mp3")
    
    audio_file = open(f"{fp.name}.mp3", "rb")
    audio_bytes = audio_file.read()
    st.audio(audio_bytes, format='audio/mp3')
    audio_file.close()
    os.remove(f"{fp.name}.mp3")

def listen_and_transcribe(lang='en-US'):
    """Listens to user's voice and transcribes it."""
    r = sr.Recognizer()
    st.info("Listening... 👂")
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source, timeout=5)
    
    try:
        text = r.recognize_google(audio, language=lang)
        st.success("Transcribed! ✅")
        return text
    except sr.UnknownValueError:
        st.error("Could not understand audio.")
        return ""
    except sr.RequestError as e:
        st.error(f"Could not request results from Google Speech Recognition service; {e}")
        return ""

def translate_text(text, dest_lang):
    """Translates text using Google Translate."""
    if not text:
        return ""
    try:
        translator = googletrans.Translator()
        translated = translator.translate(text, dest=dest_lang)
        return translated.text
    except Exception as e:
        st.error(f"Translation error: {e}")
        return text

# --- Part 4: NLP and Interaction Detection ---
def get_drug_info_nlp(text):
    """Uses NLP to extract drug details."""
    
    # Using a simple keyword-based NLP approach with the IBM Granite model.
    # In a real application, you'd fine-tune the model for NER (Named Entity Recognition).
    
    # Let's create a simplified mapping to our mock DB
    normalized_drugs = {
        "tylenol": "acetaminophen",
        "advil": "ibuprofen",
        "coumadin": "warfarin",
        "amoxil": "amoxicillin"
    }

    detected_drugs = []
    
    # Convert text to embeddings (NLP-like processing)
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)
    
    # This is a highly simplified way of "using" the model.
    # For a real NLP pipeline, you'd train a model to classify and extract entities.
    # We will just check for keywords here for simplicity, as the problem statement focuses on the outcome.
    
    words = text.lower().split()
    for word in words:
        if word in MOCK_DRUG_DB:
            detected_drugs.append(word)
        elif word in normalized_drugs:
            detected_drugs.append(normalized_drugs[word])
    
    # This mock NLP extraction simulates getting dosage and frequency
    if "daily" in text:
        frequency = "once daily"
    elif "8 hours" in text:
        frequency = "every 8 hours"
    else:
        frequency = "as prescribed"
        
    return list(set(detected_drugs)), frequency

def check_drug_interaction(drugs):
    """Checks for harmful drug interactions."""
    interactions = []
    if len(drugs) < 2:
        return interactions

    for i in range(len(drugs)):
        for j in range(i + 1, len(drugs)):
            drug1 = drugs[i]
            drug2 = drugs[j]
            
            if drug1 in MOCK_DRUG_DB and drug2 in MOCK_DRUG_DB[drug1]["interactions"]:
                interactions.append({
                    "drug1": drug1,
                    "drug2": drug2,
                    "warning": MOCK_DRUG_DB[drug1]["interactions"][drug2]
                })
            # Check the interaction in reverse as well
            if drug2 in MOCK_DRUG_DB and drug1 in MOCK_DRUG_DB[drug2]["interactions"]:
                interactions.append({
                    "drug1": drug2,
                    "drug2": drug1,
                    "warning": MOCK_DRUG_DB[drug2]["interactions"][drug1]
                })

    return interactions

# --- Part 5: Streamlit Interface Sections ---
def create_emergency_qr_section():
    """Section for generating and scanning Emergency QR codes."""
    st.header("Emergency Access Card/QR 🚑")
    st.write("Generate a QR code with essential patient info for quick access by healthcare providers.")
    
    with st.form("qr_form"):
        st.subheader("Patient Information for QR Code")
        patient_name = st.text_input("Patient Name", "John Doe")
        allergies = st.text_area("Known Allergies", "Penicillin, Latex")
        current_meds = st.text_area("Current Medications (comma-separated)", "warfarin, atenolol")
        
        qr_data = {
            "name": patient_name,
            "allergies": allergies.split(','),
            "medications": [m.strip() for m in current_meds.split(',')]
        }
        
        submit_button = st.form_submit_button("Generate QR Code")
    
    if submit_button and patient_name:
        qr_text = json.dumps(qr_data)
        img = qrcode.make(qr_text)
        
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        
        st.subheader("Your Emergency QR Card")
        st.image(buffer, caption="Scan this QR code in an emergency.", width=250)
        st.download_button(
            label="Download QR Code",
            data=buffer,
            file_name=f"{patient_name.replace(' ', '_')}_emergency_card.png",
            mime="image/png"
        )
        
    st.subheader("Scan QR Code")
    qr_image = st.file_uploader("Upload an Emergency QR Card to scan", type=["png", "jpg", "jpeg"])
    
    if qr_image:
        image = Image.open(qr_image)
        decoded_objects = pyzbar.decode(image)
        
        if decoded_objects:
            st.success("QR Code scanned successfully!")
            for obj in decoded_objects:
                data = obj.data.decode("utf-8")
                try:
                    patient_data = json.loads(data)
                    st.json(patient_data)
                    st.subheader("QR Code Details")
                    st.write(f"**Name:** {patient_data.get('name', 'N/A')}")
                    st.write(f"**Allergies:** {', '.join(patient_data.get('allergies', []))}")
                    st.write(f"**Current Meds:** {', '.join(patient_data.get('medications', []))}")
                except json.JSONDecodeError:
                    st.error("Invalid QR code format.")
        else:
            st.error("No QR code detected in the image.")

def create_drug_interaction_section(languages):
    """Section for checking drug interactions and NLP extraction."""
    st.header("Drug Interaction & NLP Analysis 🧪")
    st.write("Enter medical text or drug names to get an analysis.")
    
    lang_choice = st.selectbox("Select Language", options=list(languages.keys()))
    
    text_input_method = st.radio("Choose Input Method", ["Text Input", "Voice Input"])
    user_text = ""
    
    if text_input_method == "Text Input":
        user_text = st.text_area("Enter your prescription or query here:",
                                  "I need to take Acetaminophen and Warfarin daily.")
    else:
        if st.button("🎤 Speak now"):
            with st.spinner("Listening..."):
                user_text = listen_and_transcribe(languages[lang_choice]['speech_code'])
                st.session_state.voice_input = user_text # Store for display

    if user_text:
        st.subheader("Original Text")
        st.write(user_text)
        
        # Translate if needed
        if lang_choice != "English":
            translated_text = translate_text(user_text, 'en')
            st.subheader("Translated to English for Analysis")
            st.write(translated_text)
            text_to_analyze = translated_text
        else:
            text_to_analyze = user_text

        # NLP Analysis
        with st.spinner("Analyzing text..."):
            drugs_found, frequency = get_drug_info_nlp(text_to_analyze)
        
        if drugs_found:
            st.subheader("NLP Extraction Results 📝")
            st.success(f"**Detected Drugs:** {', '.join(drugs_found)}")
            st.info(f"**Detected Frequency:** {frequency}")

            # Drug Interaction Check
            interactions = check_drug_interaction(drugs_found)
            if interactions:
                st.subheader("Potential Drug Interactions ⚠️")
                for inter in interactions:
                    warning_text = f"**{inter['drug1'].capitalize()}** and **{inter['drug2'].capitalize()}** interaction: {inter['warning']}"
                    st.warning(warning_text)
                    
                    # Voice Output
                    if st.checkbox(f"Hear the warning for {inter['drug1']} and {inter['drug2']}", key=f"speak_{inter['drug1']}_{inter['drug2']}"):
                         with st.spinner("Generating voice output..."):
                            speak(warning_text, languages[lang_choice]['gtts_code'])
            else:
                st.success("No significant interactions found between the detected drugs.")
        else:
            st.info("No drugs detected in the provided text.")

def create_pill_recognition_section():
    """Section for Digital Pill Recognition."""
    st.header("Digital Pill Recognition 💊")
    st.write("Upload an image of a pill to identify it. This is a mock feature.")
    pill_image = st.file_uploader("Upload a pill image", type=["png", "jpg", "jpeg"])
    
    if pill_image:
        recognized_pill = recognize_pill_from_image(pill_image)
        st.subheader("Recognition Result")
        st.info(f"**Identified Pill:** {recognized_pill.capitalize()}")

def create_age_alternatives_section():
    """Section for age-specific dosage and alternative suggestions."""
    st.header("Dosage & Alternative Suggestions 👨‍⚕️")
    st.write("Get dosage recommendations and alternative drugs based on age.")

    drug_name = st.selectbox("Select a Drug:", list(MOCK_DRUG_DB.keys()))
    age_group = st.radio("Select Age Group:", ["Adult", "Child"])

    if st.button("Get Details"):
        info = MOCK_DRUG_DB.get(drug_name)
        if info:
            st.subheader(f"Dosage for {drug_name.capitalize()} (for {age_group})")
            dosage_info = info["age_dosage"].get(age_group.lower(), "Dosage not available for this age group.")
            st.success(dosage_info)
            
            st.subheader("Alternative Medication Suggestions")
            alternatives = info["alternatives"]
            if alternatives:
                st.info(f"Safer alternatives: {', '.join(alternatives)}")
            else:
                st.info("No alternative suggestions available.")

# --- Part 6: Main Streamlit App Logic ---
def main():
    st.sidebar.title("App Navigation")
    
    languages = {
        "English": {"gtts_code": "en", "speech_code": "en-US"},
        "Hindi": {"gtts_code": "hi", "speech_code": "hi-IN"},
        "Spanish": {"gtts_code": "es", "speech_code": "es-ES"}
    }
    
    features = {
        "Drug Interaction & NLP Analysis": lambda: create_drug_interaction_section(languages),
        "Age-Specific Dosage & Alternatives": create_age_alternatives_section,
        "Digital Pill Recognition": create_pill_recognition_section,
        "Emergency Access QR Card": create_emergency_qr_section
    }
    
    selected_feature = st.sidebar.radio("Go to:", list(features.keys()))
    
    st.header(selected_feature)
    st.write("---")
    
    features[selected_feature]()

if __name__ == "__main__":
    main()