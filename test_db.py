from database.db import get_db_connection

conn = get_db_connection()

if conn.is_connected():
    print("Database connection SUCCESS")
else:
    print("Connection FAILED")