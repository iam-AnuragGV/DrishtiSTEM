import streamlit as st
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="DrishtiSTEM",
    page_icon="🔊",
    layout="centered"
)

# Application title
st.title("🔊 DrishtiSTEM")
st.subheader("Making STEM Learning Accessible")

st.write(
    "Understand graphs, geometry and circuit diagrams "
    "through audio explanations."
)

st.divider()

# Language selection
language = st.selectbox(
    "Choose your preferred language",
    ["English", "Kannada", "Hindi"]
)

# Image upload
st.subheader("Upload your STEM Diagram")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Diagram",
        use_container_width=True
    )

    if st.button("Analyse Diagram"):

        st.success("Image uploaded successfully!")

        st.subheader("Diagram Analysis")

        st.write("Selected Language:", language)

        st.info(
            "Your diagram is ready for image processing."
        )

        st.write(
            "OCR extraction and audio explanation "
            "will appear here."
        )

else:
    st.info("Please upload a diagram to get started.")

st.divider()

st.caption("DrishtiSTEM | Accessible STEM Education")