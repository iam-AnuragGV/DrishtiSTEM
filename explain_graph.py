import cv2
import pytesseract
from PIL import Image
from google import genai

# 1. Tesseract path from your existing setup
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 2. Initialize Gemini client (automatically uses your saved GEMINI_API_KEY)
client = genai.Client()

def analyze_stem_graph(image_path):
    # Extract raw text with Tesseract
    cv_image = cv2.imread(image_path)
    ocr_text = pytesseract.image_to_string(cv_image)

    # Open image for Gemini Vision
    pil_image = Image.open(image_path)

    # Prompt tailored for Drishti STEM
    prompt = f"""
    You are Drishti STEM, an assistive AI tutor explaining visual diagrams to a student.
    Analyze the attached graph and explain it clearly so it can be read aloud.

    Structure your answer as:
    1. Overview: State the type of graph and its main title/topic.
    2. Axes & Labels: Explain what the X-axis and Y-axis represent, including units.
    3. Key Trends & Data: Describe how the data behaves (increases, decreases, peaks, intersections) and cite key numbers.
    4. Takeaway: Summarize the main scientific or mathematical conclusion in one sentence.

    Raw OCR text extracted from the image for number/label verification:
    {ocr_text}
    """

    print("Analyzing graph...")
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[pil_image, prompt]
    )

    return response.text

if __name__ == "__main__":
    # Make sure you have a graph image named sample.png in your folder
    result = analyze_stem_graph("graph-1.jpeg")
    print("\n--- Drishti STEM Explanation ---\n")
    print(result)