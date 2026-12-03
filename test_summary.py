from utils.ai_summary import summarize_text


legal_text = """
This Lease Agreement is entered into by and between the Landlord and the Tenant.
The security deposit is non-refundable under any circumstances.
The Landlord may terminate this agreement without notice if rent is late.
This agreement shall automatically renew for successive one-year terms unless
the Tenant provides written notice. Tenant agrees to indemnify and hold
harmless the Landlord against any claims. Any dispute arising from this
agreement shall be resolved through binding arbitration.
"""

print("----- ORIGINAL TEXT -----")
print(legal_text)

summary = summarize_text(legal_text)

print("\n----- SUMMARY -----")
print(summary)
