from utils.nlp_processor import (
    clean_text,
    simplify_text,
    extract_key_sections
)


legal_text = """
The Tenant shall be liable for damages caused to the property.
The agreement may be terminated after thirty days written notice.
The parties shall maintain confidentiality of information.
"""


print("----- ORIGINAL TEXT -----")
print(legal_text)



cleaned = clean_text(legal_text)

print("\n----- CLEANED TEXT -----")
print(cleaned)



simple = simplify_text(cleaned)

print("\n----- SIMPLIFIED TEXT -----")
print(simple)



important = extract_key_sections(cleaned)

print("\n----- IMPORTANT CLAUSES -----")

for clause in important:
    print("-", clause)