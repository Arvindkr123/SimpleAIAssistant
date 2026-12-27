import re


COMPANY_PATTERNS = (
    r"\bleave(?:s)?\b",
    r"\bpolic(?:y|ies)\b",
    r"\bbenefits?\b",
    r"\bmaternity\b",
    r"\bpaternity\b",
    r"\bsick\s+leave\b",
    r"\bcasual\s+leave\b",
    r"\bmedical\b",
    r"\bhr\b",
    r"\bhuman\s+resources\b",
    r"\bhiring\b",
    r"\brecruit(?:ment|ing)?\b",
    r"\bonboarding\b",
    r"\bincident\s+reports?\b",
    r"\btravel\s+expenses?\b",
    r"\bpeoplehub\b",
    r"\bworking\s+hours?\b",
    r"\bnotice\s+period\b",
    r"\bwork\s+from\s+home\b",
)


def is_company_query(text):
    lower = text.lower()
    return any(re.search(pattern, lower) for pattern in COMPANY_PATTERNS)
