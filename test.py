import psycopg2

try:
    conn = psycopg2.connect(
        host="localhost",
        port="5432",
        dbname="postgres",
        user="postgres",
        password="admin123"
    )
    print("Connected successfully!")
    conn.close()
except Exception as e:
    print("Connection failed:", e)
