
import sqlite3

conn = sqlite3.connect("database.db")
cursor = conn.cursor()

# Count registered users
cursor.execute("SELECT COUNT(*) FROM users")
print("Total registered users:", cursor.fetchone()[0])

# Display users
cursor.execute("SELECT id, username, email FROM users")

print("\nRegistered Users:")
for user in cursor.fetchall():
    print(user)

# Check password reset records
cursor.execute("SELECT COUNT(*) FROM password_reset_tokens")
print("\nTotal password reset records:", cursor.fetchone()[0])

conn.close()
