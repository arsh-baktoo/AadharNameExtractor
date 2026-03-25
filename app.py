import streamlit as st
import easyocr
import re
from PIL import Image
import numpy as np

# Cache the model loading so it doesn't reload on every interaction
@st.cache_resource
def get_ocr_model():
    # Load English and Hindi models as Aadhar usually contains both
    return easyocr.Reader(['en', 'hi'], gpu=False)

def extract_name(text_list):
    """
    Heuristic-based extraction of name from Aadhar OCR results.
    Aadhar cards usually have the person's name below the national emblem / Government of India
    and above the Date of Birth or Gender marker.
    """
    # Common patterns found on Aadhar cards
    dob_pattern = re.compile(r'(?:DOB|Year of Birth|YOB|Date of Birth)[\s:]*([0-9/]{4,})', re.IGNORECASE)
    gender_pattern = re.compile(r'(Male|Female|Transgender)', re.IGNORECASE)
    
    # Words to ignore when searching for a name
    bad_keywords = ['government', 'india', 'भारत', 'सरकार', 'aadhaar', 'card', 'father', 'mother', 'uidai', 'dob', 'year', 'male', 'female']
    
    # Find the index of DOB or Gender
    target_idx = -1
    for i, text in enumerate(text_list):
        if dob_pattern.search(text) or gender_pattern.search(text):
            target_idx = i
            break
            
    if target_idx > 0:
        # The name is usually 1 or 2 lines above the DOB/Gender line
        # Trace back up to 2 lines to find a valid name (alphabets and spaces)
        for j in range(1, 3):
            if target_idx - j >= 0:
                candidate = text_list[target_idx - j].strip()
                # A valid English name should mostly be alphabets
                # We check if it contains primarily English characters
                if re.match(r'^[A-Za-z\s\.]+$', candidate) and len(candidate) > 2:
                    if not any(kw in candidate.lower() for kw in bad_keywords):
                        return candidate

    # First Pass Fallback: Look for a line containing 2 to 4 Title Case or ANY UPPERCASE words (typical First/Last name)
    for text in text_list:
        text_clean = text.strip()
        text_lower = text_clean.lower()
        
        if not any(kw in text_lower for kw in bad_keywords):
            words = text_clean.split()
            # Most names have at least two words (First + Last)
            if 2 <= len(words) <= 4 and re.match(r'^[A-Za-z\s\.]+$', text_clean):
                # Ensure it looks like a proper name (Either ALL CAPS or Title Case)
                is_proper_case = all(w.isupper() for w in words) or all(w[0].isupper() for w in words if w)
                if is_proper_case:
                    return text_clean

    # Second Pass Fallback: Accept any valid alphabetical line > 3 chars
    for text in text_list:
        text_clean = text.strip()
        text_lower = text_clean.lower()
        
        if not any(kw in text_lower for kw in bad_keywords):
            if re.match(r'^[A-Za-z\s\.]+$', text_clean) and len(text_clean) > 3:
                return text_clean
                
    return "Could not detect name clearly. Please check the raw text."

def main():
    st.set_page_config(page_title="Aadhar Name Extractor", page_icon="🪪", layout="centered")

    st.title("🪪 Aadhar Card Name Extractor")
    st.markdown("Upload an image of an Aadhar card to automatically extract the person's name using AI (EasyOCR).")

    st.info("Note: The first time you run this, it will download OCR model weights (~30MB).")

    uploaded_file = st.file_uploader("Choose an Aadhar card image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        
        with st.spinner("Extracting text with AI Vision Model..."):
            # Convert PIL Image to slightly processed format for OCR
            # Numpy array is required by EasyOCR
            img_np = np.array(img)
            
            # Load OCR reader
            reader = get_ocr_model()
            
            # Read text from image (detail=0 returns a simple list of text strings)
            result = reader.readtext(img_np, detail=0)
            
            st.subheader("Raw Text Detected:")
            st.write(result)
            
            # Extract name using heuristics
            extracted_name = extract_name(result)
            
            st.success(f"### Extracted Name: {extracted_name}")

if __name__ == "__main__":
    main()
