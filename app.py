import os, json, base64, tempfile
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import cv2
from vision_parser import parse_diagram
from sonifier import generate_sonification

st.set_page_config(page_title="DrishtiSTEM | Vernacular Diagram Sonifier", page_icon="🔊", layout="wide")

if not os.path.exists("assets/parabola_graph.png"):
    import setup_assets
    setup_assets.create_parabola_asset()
    setup_assets.create_triangle_asset()
    setup_assets.create_circuit_asset()

os.makedirs("output", exist_ok=True)

STEM_GLOSSARY = {
    "Quadratic Parabola (Graph)": {
        "en": "A U-shaped symmetric curve where y equals a x-squared plus b x plus c. The lowest point is the vertex minimum, and where it crosses the horizontal x-axis are the roots.",
        "kn": "ವರ್ಗ ಸಮೀಕರಣದ ಪ್ಯಾರಾಬೋಲಾ (ಯು-ಆಕಾರದ ವಕ್ರರೇಖೆ). ಇದರ ಅತ್ಯಂತ ಕೆಳಗಿನ ಬಿಂದುವನ್ನು ಶೃಂಗ (Vertex) ಎಂದು ಕರೆಯುತ್ತಾರೆ, ಮತ್ತು x-ಅಕ್ಷವನ್ನು ಛೇದಿಸುವ ಬಿಂದುಗಳು ಮೂಲಗಳಾಗಿವೆ.",
        "hi": "द्विघात परवलय (U-आकार का वक्र)। इसका सबसे निचला बिंदु शीर्ष (Vertex) कहलाता है, और x-अक्ष को काटने वाले बिंदु इसके मूल (Roots) हैं।"
    },
    "Right-Angle Triangle Proof (Geometry)": {
        "en": "In right-angled triangle ABC with 90 degrees at vertex B, the square of the hypotenuse AC equals the sum of squares of perpendicular AB and base BC.",
        "kn": "ಲಂಬಕೋನ ತ್ರಿಭುಜ ABC ಯಲ್ಲಿ B ಶೃಂಗದಲ್ಲಿ 90 ಡಿಗ್ರಿ ಕೋನವಿದೆ. ವಿಕರ್ಣ AC ಯ ವರ್ಗವು ಲಂಬ AB ಮತ್ತು ಪಾದ BC ಗಳ ವರ್ಗಗಳ ಮೊತ್ತಕ್ಕೆ ಸಮನಾಗಿರುತ್ತದೆ.",
        "hi": "समकोण त्रिभुज ABC में शीर्ष B पर 90 डिग्री का कोण है। कर्ण AC का वर्ग लंब AB और आधार BC के वर्गों के योग के बराबर होता है।"
    },
    "Series DC Circuit (Physics)": {
        "en": "A closed series loop powered by a 12-volt DC source connected through Resistor R1 (4 Ohms) and Resistor R2 (6 Ohms). Total resistance is 10 Ohms and current is 1.2 Amperes.",
        "kn": "12-ವೋಲ್ಟ್ DC ಮೂಲದಿಂದ ಚಾಲಿತವಾಗುವ ಸರಣಿ ವಿದ್ಯುತ್ ಮಂಡಲ. ರೋಧಕ R1 (4 ಓಮ್) ಮತ್ತು R2 (6 ಓಮ್) ಸರಣಿಯಲ್ಲಿವೆ. ಒಟ್ಟು ರೋಧ 10 ಓಮ್ ಮತ್ತು ವಿದ್ಯುತ್ ಪ್ರವಾಹ 1.2 ಆಂಪಿಯರ್.",
        "hi": "12-वोल्ट DC स्रोत से जुड़ा श्रेणी विद्युत परिपथ। प्रतिरोधक R1 (4 ओम) और R2 (6 ओम) श्रेणीक्रम में हैं। कुल प्रतिरोध 10 ओम और धारा 1.2 एम्पियर है।"
    },
    "Uploaded Textbook Photo": {
        "en": "Custom uploaded STEM diagram parsed via adaptive Otsu computer vision and spatial audio mapping.",
        "kn": "ಕಂಪ್ಯೂಟರ್ ವಿಷನ್ ಮತ್ತು ಆಡಿಯೋ ಮ್ಯಾಪಿಂಗ್ ಮೂಲಕ ವಿಶ್ಲೇಷಿಸಲಾದ ಪಠ್ಯಪುಸ್ತಕದ ಚಿತ್ರ.",
        "hi": "कंप्यूटर विज़न और ऑडियो मैपिंग द्वारा विश्लेषित पाठ्यपुस्तक आरेख।"
    },
}


def file_to_data_uri(path: str, mime: str) -> str:
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode('utf-8')}"


def auto_detect_mode(image_path: str) -> str:
    """Heuristic: long orthogonal X/Y axes => graph; closed contours => geometry/circuit."""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return "graph"
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        min_len = 0.45 * min(img.shape[:2])
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                                minLineLength=int(min_len), maxLineGap=12)
        h = v = 0
        if lines is not None:
            for l in lines[:, 0, :]:
                x1, y1, x2, y2 = l
                dx, dy = x2 - x1, y2 - y1
                ang = abs(np.degrees(np.arctan2(dy, dx)))
                ang = min(ang, 180 - ang)
                if ang < 15:
                    h += 1
                elif abs(ang - 90) < 15:
                    v += 1
        if h >= 1 and v >= 1:
            return "graph"
        return "geometry"
    except Exception:
        return "graph"
def build_interactive_html(diagram_data: dict, image_path: str, wav_path: str, lang_code: str) -> str:
    with open("canvas_ui.html", "r", encoding="utf-8") as f:
        template = f.read()
    return (template
            .replace("__DIAGRAM_JSON__", json.dumps(diagram_data, ensure_ascii=False))
            .replace("__IMAGE_B64__", file_to_data_uri(image_path, "image/png"))
            .replace("__AUDIO_B64__", file_to_data_uri(wav_path, "audio/wav"))
            .replace("__LANG__", lang_code))


st.sidebar.title("🔊 DrishtiSTEM Controls")
lang_label = st.sidebar.selectbox("1. Narration Language", [
    "English (en-IN)", "ಕನ್ನಡ Kannada (kn-IN)", "हिन्दी Hindi (hi-IN)"])
lang_code = "kn" if "Kannada" in lang_label else ("hi" if "Hindi" in lang_label else "en")

source_choice = st.sidebar.selectbox("2. Select Textbook Diagram", [
    "Quadratic Parabola (Graph)", "Right-Angle Triangle Proof (Geometry)",
    "Series DC Circuit (Physics)", "Upload Custom Photo"])
thresh_offset = st.sidebar.slider("3. Lighting Calibration (Otsu Offset)", -45, 45, 0, 5)

# --- Live webcam capture (stage demo) ---
img_path = None
cam_mode = "graph"
with st.sidebar.expander("📷 Live Webcam Capture (stage demo)", expanded=False):
    cam_file = st.camera_input("Capture diagram from webcam")
    if cam_file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        tmp.write(cam_file.read()); tmp.close()
        img_path = tmp.name
        cam_mode = auto_detect_mode(img_path)
        st.sidebar.success("Webcam frame captured")

if source_choice == "Quadratic Parabola (Graph)":
    img_path, mode = "assets/parabola_graph.png", "graph"
    glossary_key = source_choice
elif source_choice == "Right-Angle Triangle Proof (Geometry)":
    img_path, mode = "assets/triangle_proof.png", "geometry"
    glossary_key = source_choice
elif source_choice == "Series DC Circuit (Physics)":
    img_path, mode = "assets/series_circuit.png", "geometry"
    glossary_key = source_choice
else:
    glossary_key = "Uploaded Textbook Photo"
    if img_path is None:
        uploaded = st.sidebar.file_uploader("Upload PNG/JPG Textbook Diagram", type=["png", "jpg", "jpeg"])
        if uploaded:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp.write(uploaded.read()); tmp.close()
            img_path = tmp.name
        else:
            img_path = "assets/parabola_graph.png"
    # Auto-detect as default, with manual override radio
    auto_mode = auto_detect_mode(img_path) if img_path and os.path.exists(img_path) else "graph"
    mode = st.sidebar.radio("Diagram Type (auto-detected)", ["graph", "geometry"],
                            index=0 if auto_mode == "graph" else 1)

diagram_data = parse_diagram(img_path, mode=mode, thresh_offset=thresh_offset)
wav_path = generate_sonification(diagram_data, output_wav="output/sonified_curve.wav", duration=3.5)
interactive_html = build_interactive_html(diagram_data, img_path, wav_path, lang_code)

st.title("DrishtiSTEM: Vernacular Diagram, Graph & Circuit Sonifier")
col_left, col_right = st.columns([1.35, 1.0], gap="large")

with col_left:
    st.subheader("1. Interactive Touch & Keyboard Spatial Canvas")
    components.html(interactive_html, height=580, scrolling=False)

with col_right:
    st.subheader("2. Curve Sonification & Concept Walkthrough")
    st.audio(wav_path, format="audio/wav")
    st.info(STEM_GLOSSARY[glossary_key][lang_code])
    with st.expander("🔍 Computer Vision Segmentation & Landmarks", expanded=True):
        st.image(diagram_data["preview_path"], use_container_width=True)
        st.write(f"**Regions:** {len(diagram_data['regions'])} | **Landmarks:** {len(diagram_data['landmarks'])}")
    st.download_button(
        label="⬇️ Download Offline HTML + Audio Study Pack",
        data=interactive_html.encode("utf-8"),
        file_name=f"DrishtiSTEM_StudyPack_{mode}_{lang_code}.html",
        mime="text/html"
    )

