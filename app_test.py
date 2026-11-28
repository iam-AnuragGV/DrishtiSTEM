import streamlit as st

st.set_page_config(
    page_title="DrishtiSTEM",
    page_icon="🔊"
)

st.title("DrishtiSTEM")
st.header("Making STEM Learning Accessible")

st.write("Welcome to DrishtiSTEM!")

name = st.text_input("Enter your name")

if st.button("Submit"):
    st.success(f"Welcome, {name}!")

st.write("Streamlit is working successfully!")