
import sqlite3
import os

db_path = "database.db"

if not os.path.exists(db_path):
    print("Database file not found!")
else:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    # Display all tables
    cursor.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table'
    """)

    tables = cursor.fetchall()

    print("\nDATABASE TABLES:")
    for table in tables:
        print("-", table["name"])

    # Display records from each table
    for table in tables:
        name = table["name"]
        print(f"\n--- {name} ---")

        cursor.execute(f'SELECT * FROM "{name}"')

        for row in cursor.fetchall():
            print(dict(row))

    conn.close()
