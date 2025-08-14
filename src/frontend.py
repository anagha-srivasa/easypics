# frontend.py
import streamlit as st
import requests
import base64

API_BASE = "http://localhost:8000/faces"

st.title("Face Recognition Search")

# Step 1: Process folder
st.header("1. Process Folder")
folder_path = st.text_input("Enter folder path")
confidence = st.slider("Confidence", 0.0, 1.0, 0.8)
if st.button("Process"):
    resp = requests.get(f"{API_BASE}/process_folder/", params={"folder_path": folder_path, "confidence": confidence})
    st.json(resp.json())

# Step 2: Assign names
st.header("2. Assign Names")
face_id = st.text_input("Face ID")
person_name = st.text_input("Person Name")
if st.button("Assign Name"):
    data = {"names": {face_id: person_name}}
    resp = requests.post(f"{API_BASE}/assign_names/", json=data)
    st.json(resp.json())

# Step 3: Search by name
st.header("3. Search")
search_name = st.text_input("Enter name to search")
if st.button("Search"):
    resp = requests.get(f"{API_BASE}/search_by_name/", params={"name": search_name})
    result = resp.json()
    st.json(result)
    if "images" in result:
        for img_info in result["images"]:
            img_bytes = base64.b64decode(img_info["preview_base64"])
            st.image(img_bytes, caption=img_info["path"])
