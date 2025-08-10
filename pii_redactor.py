import re
from typing import Optional

PATTERNS = [
    re.compile(r'\\b\\d{3}-\\d{2}-\\d{4}\\b'),   # SSN
    re.compile(r'\\b\\d{10}\\b'),                # phone numbers
    re.compile(r'\\b\\d{16}\\b'),                # credit card-like
    re.compile(r'patient\\s+\\w+', re.I)         # patient names
]

def redact_text(text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    out = text
    for pat in PATTERNS:
        out = pat.sub('[REDACTED]', out)
    out = re.sub(r'[\\w\\.-]+@[\\w\\.-]+', '[REDACTED_EMAIL]', out)
    return out
