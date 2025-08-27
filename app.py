from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import JSONResponse
from minio import Minio
from minio.error import S3Error
import psycopg2
import numpy as np
from PIL import Image
from facenet_pytorch import InceptionResnetV1, MTCNN
import io
from datetime import datetime
import uvicorn
import os

app = FastAPI()

minioClient = Minio('localhost:9000',
                    access_key='minio',
                    secret_key='minio123',
                    secure=False)

def create_bucket(bucket_name):
    try:
        if not minioClient.bucket_exists(bucket_name):
            minioClient.make_bucket(bucket_name)
            print(f"bucket {bucket_name} created successfully")
        else:
            print(f"bucket {bucket_name} already exists")
    except S3Error as err:
        print(err)

create_bucket('faces')
create_bucket('logs')

conn = psycopg2.connect(
    host="localhost",
    port="5432",
    dbname="postgres",
    user="postgres",
    password="admin123"
)

cur = conn.cursor()
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
conn.commit()
cur.execute("CREATE TABLE IF NOT EXISTS users (id SERIAL PRIMARY KEY, face_vector vector(512) NOT NULL, image_name TEXT NOT NULL, name TEXT NOT NULL);")
conn.commit()
cur.execute("""
    CREATE TABLE IF NOT EXISTS recognition_logs (
        id SERIAL PRIMARY KEY, 
        image_name TEXT NOT NULL, 
        user_id INTEGER REFERENCES users(id), 
        timestamp TIMESTAMP NOT NULL, 
        distance float NOT NULL
    );
""")
conn.commit()

resnet = InceptionResnetV1(pretrained='vggface2', device='cpu').eval()
mtcnn = MTCNN(image_size=196, margin=0, device='cpu')

@app.post("/register")
async def register(name:str = None ,face_image: UploadFile = File(...)):
    try:
        image_stream = io.BytesIO(await face_image.read())
        image_stream.seek(0)
        image = Image.open(image_stream).convert("RGB")

        face_tensor = mtcnn(image)
        boxes, probs = mtcnn.detect(image)
        if boxes is None or len(boxes) == 0:
            return JSONResponse(status_code=400, content={"error": "No faces detected in  image"})
        elif len(boxes) > 1:
            return JSONResponse(status_code=400, content={"error": "Multiple faces detected"})

        face_embedding = resnet(face_tensor.unsqueeze(0)).detach().numpy().flatten()

        datetime_str = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
        image_name = f"{name}-{datetime_str}.jpg"

        image.save(image_name)
        minioClient.fput_object('faces', image_name, image_name)
        os.remove(image_name)

        cur.execute("INSERT INTO users (face_vector, name, image_name) VALUES (%s, %s, %s)", (face_embedding.tolist(), name, image_name))
        conn.commit()

        return JSONResponse(content={"message": "Registration successful"}, status_code=200)
    
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": "Internal Server Error"}, status_code=500)

@app.post("/recognize")
async def recognize(face_image:UploadFile=File(...), thr:float=1):
    try:
        image_stream = io.BytesIO(await face_image.read())
        image_stream.seek(0)
        image = Image.open(image_stream).convert("RGB")

        face_tensor = mtcnn(image)
        boxes, probs = mtcnn.detect(image)
        if boxes is None or len(boxes) == 0:
            return JSONResponse(content={"error": "No faces detected in  image"}, status_code=400)
        elif len(boxes) > 1:
            return JSONResponse(content={"error": "Multiple faces detected"}, status_code=400, )

        face_embedding = resnet(face_tensor.unsqueeze(0)).detach().numpy().flatten()

        cur.execute(f"SELECT id, (face_vector <-> '{face_embedding.tolist()}') AS euc , name FROM users ORDER BY euc LIMIT 1;")
        rows = cur.fetchall()
        print(rows)
        if len(rows)==0:
            user_id = None 
            distance = 0
            name = None
        else:
            user_id, distance, name = rows[0]
        
        datetime_str = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
        image_name = f"{name}-{datetime_str}.jpg"

        image.save(image_name)
        minioClient.fput_object('logs', image_name, image_name)
        os.remove(image_name)

        if distance < thr:
            cur.execute("INSERT INTO recognition_logs (user_id, image_name, timestamp, distance) VALUES (%s, %s, %s, %s);", (user_id, image_name, datetime.now(), distance))
            conn.commit()
            return JSONResponse(status_code=200, content={"message": "User recognized successfully","user_id": user_id, "name": name, "distance": distance})
        else:
            cur.execute("INSERT INTO recognition_logs (user_id, image_name, timestamp, distance) VALUES (%s, %s, %s, %s);", (None, image_name, datetime.now(), distance))
            conn.commit()
            return JSONResponse(status_code=400, content={"message": "User not recognized", "distance": distance})
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": "Internal Server Error"}, status_code=500)

@app.get("/all_faces")
async def get_all_faces(
    page: int = Query(1 , alias="page"),
    per_page: int = Query(10, alias="per_page"),
):
    try:
        sort_query = "ORDER BY name ASC"
        offset = (page - 1) * per_page
        cur.execute(f"SELECT id, name, image_name FROM users {sort_query} LIMIT {per_page} OFFSET {offset}")
        rows = cur.fetchall()

        all_faces = []
        for row in rows:
            user_id, name, image_name = row
            all_faces.append({
                "user_id": user_id,
                "name": name,
                "image_name": image_name,
                "minio_url": f"http://localhost:9000/faces/{image_name}"
            })
        return JSONResponse(status_code=200, content={"all_faces": all_faces})
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": "Internal Server Error"}, status_code=500)

@app.get("/all_logs")
async def get_all_logs(
    page: int = Query(1 , alias="page"),
    per_page: int = Query(10, alias="per_page"),
    sort_by: str = Query("timestamp", alias="sort_by"),
    asc: bool = Query(False, alias="asc"),
):
    try:
        sort_query = f"ORDER BY rl.{sort_by} ASC" if asc else f"ORDER BY rl.{sort_by} DESC"
        offset = (page - 1) * per_page
        cur.execute(f"""
            SELECT rl.id, rl.image_name, rl.timestamp, rl.distance, u.name
            FROM recognition_logs rl
            LEFT JOIN users u ON rl.user_id = u.id
            {sort_query} LIMIT {per_page} OFFSET {offset}
        """)
        rows = cur.fetchall()

        all_logs = []
        for row in rows:
            log_id, image_name, timestamp, distance, name = row
            all_logs.append({
                "log_id": log_id,
                "image_name": image_name,
                "timestamp": str(timestamp),
                "distance": distance,
                "name": name,
                "minio_url": f"http://localhost:9000/faces/{image_name}"
            })
        return JSONResponse(status_code=200, content={"all_logs": all_logs})
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": "Internal Server Error"}, status_code=500)

@app.delete("/delete_user/{user_id}")
async def delete_user(user_id: int):
    try:
        # Ambil nama file dari user
        cur.execute("SELECT image_name FROM users WHERE id = %s", (user_id,))
        result = cur.fetchone()

        if not result:
            return JSONResponse(status_code=404, content={"error": "User not found"})

        image_name = result[0]

        # Hapus gambar dari MinIO
        try:
            minioClient.remove_object("faces", image_name)
        except S3Error as e:
            print(f"Error deleting from MinIO: {e}")

        # Hapus log pengenalan wajah terkait user
        cur.execute("DELETE FROM recognition_logs WHERE user_id = %s", (user_id,))

        # Hapus user dari database
        cur.execute("DELETE FROM users WHERE id = %s", (user_id,))
        conn.commit()

        return JSONResponse(status_code=200, content={"message": "User deleted successfully"})
    
    except Exception as e:
        print(e)
        return JSONResponse(status_code=500, content={"error": "Internal Server Error"})

@app.delete("/delete_log/{log_id}")
async def delete_log(log_id: int):
    try:
        # Ambil nama file dari log
        cur.execute("SELECT image_name FROM recognition_logs WHERE id = %s", (log_id,))
        result = cur.fetchone()

        if not result:
            return JSONResponse(status_code=404, content={"error": "Log not found"})

        image_name = result[0]

        # Hapus gambar log dari MinIO
        try:
            minioClient.remove_object("logs", image_name)
        except S3Error as e:
            print(f"Error deleting from MinIO: {e}")

        # Hapus log dari database
        cur.execute("DELETE FROM recognition_logs WHERE id = %s", (log_id,))
        conn.commit()

        return JSONResponse(status_code=200, content={"message": "Log deleted successfully"})
    
    except Exception as e:
        print(e)
        return JSONResponse(status_code=500, content={"error": "Internal Server Error"})



if __name__ == '__main__':
    uvicorn.run(app, host='localhost', port=8000)