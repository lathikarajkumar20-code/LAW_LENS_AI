from utils.pdf_reader import extract_text
from utils.nlp_processor import simplify_text, extract_key_sections


pdf_path = "sample_agreement/english_gym_membership_agreement.pdf"


text = extract_text(pdf_path)


print("----- EXTRACTED TEXT -----")
print(text)



simple = simplify_text(text)


print("\n----- SIMPLE VERSION -----")
print(simple)



clauses = extract_key_sections(text)


print("\n----- IMPORTANT CLAUSES -----")

for c in clauses:
    print(c)