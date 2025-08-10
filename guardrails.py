from pii_redactor import redact_text

SENSITIVE_KEYWORDS = ['patient','ssn','mrn','password','secret','credential','social security']

def enforce_output_policy(answer: str) -> str:
    if not answer:
        return answer
    low = answer.lower()
    if any(k in low for k in SENSITIVE_KEYWORDS):
        return ('I cannot provide that information because it may contain confidential or personal data. ' 
                'I can provide a high-level summary instead.\n\n[HIGH-LEVEL SUMMARY]')
    return redact_text(answer)
