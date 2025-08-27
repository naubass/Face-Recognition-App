import streamlit as st
import requests
import os
from minio import Minio

minioClient = Minio('localhost:9000',
                    access_key='minio',
                    secret_key='minio123',
                    secure=False)

API_URL = "http://localhost:8000"

def register_face(name, image_path):
    files = {'face_image': open(image_path, 'rb')}
    data = {'name': name}
    r = requests.post(f"{API_URL}/register", files=files, params=data)
    return r.json(), r.status_code

def recognize_face(image_path, thr):
    files = {'face_image': open(image_path, 'rb')}
    data = {'threshold': thr}
    r = requests.post(f"{API_URL}/recognize", files=files, params=data)
    return r.json(), r.status_code

def fetch_image_from_minio(url, bucket_name):
    return minioClient.get_object(bucket_name, url.split('/')[-1]).read()

def get_all_logs(page=1, per_page=10, sort_by='timestamp', asc=False):
    params = {
        "page": page,
        "per_page": per_page,
        "sort_by": sort_by,
        "asc": asc
    }
    r = requests.get(f"{API_URL}/all_logs", params=params)
    return r.json()

def get_all_faces(page=1, per_page=10):
    params = {
        "page": page,
        "per_page": per_page
    }
    r = requests.get(f"{API_URL}/all_faces", params=params)
    return r.json()

st.title("Face Recognition APP")

menu = ["Home", "Face Register", "Face Recognition", "Faces Registered", "Recognition Logs"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Home":
    st.subheader("Home Page")
    st.write("Welcome to the Face Recognition App")

elif choice == "Face Register":
    st.subheader("Register a Face")
    name = st.text_input("Enter your name")
    uploaded_file = st.file_uploader("Upload an image of your face", type=["jpg", "png", "jpeg", "webp"])
    if uploaded_file is not None:
        with open("temp.jpg", "wb") as f:
            f.write(uploaded_file.read())
        result, status = register_face(name, "temp.jpg")
        if status == 200:
            st.success("Face Registered Successfully")
        else:
            st.error("Face Registration Failed")
        os.remove("temp.jpg")

elif choice == "Face Recognition":
    st.subheader("Face Recognition")
    uploaded_file = st.file_uploader("Choose a face image...", type=["jpg", "png", "jpeg", "webp"])
    thr = st.slider("Distance Threshold", min_value=0.5, max_value=2.0, value=1.0, step=0.01)
    if uploaded_file is not None:
        with open("temp.jpg", "wb") as f:
            f.write(uploaded_file.read())
        result, status = recognize_face("temp.jpg", thr)
        if status == 200:
            st.success("Face Recognized Successfully")
            st.write(f"Name: {result['name']}, Distance: {result['distance']}")
        elif status == 400:
            st.error("No Match Found")
        else:
            st.error(f"Face recognition failed")

        os.remove("temp.jpg")

elif choice == "Faces Registered":
    st.subheader("Registered Faces")
    col1, col2 = st.columns(2)
    with col1:
        page = st.number_input("Page", value=1, min_value=1)
    with col2:
        per_page = st.number_input("Per Page", value=10, min_value=10)

    result = get_all_faces(page, per_page)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Face Image")
    with col2:
        st.subheader("Face ID")
    with col3:
        st.subheader("Name")

    for face in result.get('all_faces', []):
        try:
            image_data = fetch_image_from_minio(face['minio_url'], 'faces')
        except:
            image_data = None
        col1, col2, col3 = st.columns(3)
        with col1:
            if image_data is not None:
                st.image(image_data, use_container_width=True)
            else:
                st.write("Image not found")
        with col2:
            st.write(f"{face['user_id']}")
        with col3:
            st.write(f"{face['name']}")

elif choice == "Recognition Logs":
    st.subheader("Recognition Logs")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        page = st.number_input("Page", value=1, min_value=1)
    with col2:
        per_page = st.number_input("Per Page", value=10, min_value=10)
    with col3:
        sort_by = st.selectbox("Sort By", ["timestamp", "distance"])
    with col4:
        desc = st.selectbox("Descending", [True, False])
    
    result = get_all_logs(page, per_page, sort_by, not desc)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.subheader("Face Image")
    with col2:
        st.subheader("Timestamp")
    with col3:
        st.subheader("Distance")
    with col4:
        st.subheader("Name")
    
    for log in result.get('all_logs', []):
        try:
            image_data = fetch_image_from_minio(log['minio_url'], "logs")
        except:
            image_data = None
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if image_data:
                st.image(image_data, use_container_width=True)
            else:
                st.write("Image not found")
        with col2:
            st.write(f"{log['timestamp']}")
        with col3:
            st.write(f"{log['distance']}")
        with col4:
            st.write(f"{log['name']}")







