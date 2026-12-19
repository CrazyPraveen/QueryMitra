"""Layer 4+12: entity/value linking v2 + Tamil/Tanglish normalisation.

Fuzzy (difflib + phonetic-ish skeleton) matching of question words to real
distinct values and glossary synonyms, incl. Tanglish/Tamil business terms.
"""
import difflib
import re
import unicodedata

# Tanglish / Tamil -> English canonical terms (extend via glossary synonyms)
TRANSLITERATION = {
    "vaadikkaiyaalar": "customer", "vaadikkaiyalar": "customer",
    "வாடிக்கையாளர்": "customer", "வாடிக்கையாளர்கள்": "customers",
    "varumanam": "revenue", "வருமானம்": "revenue", "virpanai": "sales",
    "விற்பனை": "sales", "aanaigal": "orders", "ஆணைகள்": "orders",
    "ordergal": "orders", "porul": "product", "பொருள்": "product",
    "nagar": "city", "நகரம்": "city", "oor": "city", "ஊர்": "city",
    "evvalavu": "how many", "எவ்வளவு": "how many", "ethanai": "how many",
    "எத்தனை": "how many", "kaattu": "show", "காட்டு": "show",
    "maadham": "month", "மாதம்": "month", "indha": "this", "இந்த": "this",
    "selavu": "amount", "செலவு": "amount", "vilai": "price", "விலை": "price",
}


def normalise_whitespace(text: str) -> str:
    """NBSP/tabs/newlines/multiple spaces -> single ordinary spaces.

    Browsers and copy-paste can deliver U+00A0 etc.; scope/mock phrase
    matching (``" month over month " in q``) must not depend on which
    whitespace byte arrived."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


def normalise_question(question: str) -> tuple[str, str]:
    """Return (normalised_question, language). Tamil script -> 'ta'."""
    question = normalise_whitespace(question)
    lang = "ta" if re.search(r"[\u0B80-\u0BFF]", question) else "en"
    out = question
    for src, dst in sorted(TRANSLITERATION.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, out, flags=re.I)
        if lang == "en" and src.isascii() and src in question.lower():
            lang = "tanglish"
    return out, lang


def _skeleton(word: str) -> str:
    """Crude phonetic skeleton: drop vowels after first letter, collapse doubles."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) <= 2:
        return w
    return w[0] + re.sub(r"[aeiou]", "", re.sub(r"(.)\1+", r"\1", w[1:]))


def link_entities(question: str, tables, glossary, threshold: float = 0.82) -> list[dict]:
    """Exact, fuzzy and phonetic matches of question tokens to distinct values."""
    lowered = question.lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", lowered) if len(t) > 2]
    hits, seen = [], set()
    for table in tables:
        for col in table.columns:
            for value in col.distinct_values:
                if not isinstance(value, str) or len(value) <= 2:
                    continue
                key = (table.name, col.name, value)
                if key in seen:
                    continue
                if value.lower() in lowered:
                    hits.append({"table": table.name, "column": col.name,
                                 "value": value, "match": "exact", "score": 1.0})
                    seen.add(key)
                    continue
                for token in tokens:
                    ratio = difflib.SequenceMatcher(None, token, value.lower()).ratio()
                    phonetic = _skeleton(token) == _skeleton(value) and len(token) > 3
                    if ratio >= threshold or phonetic:
                        hits.append({"table": table.name, "column": col.name,
                                     "value": value,
                                     "match": "phonetic" if phonetic and ratio < threshold else "fuzzy",
                                     "score": round(max(ratio, 0.85 if phonetic else 0), 3)})
                        seen.add(key)
                        break
    # glossary synonym -> canonical term linking
    for term in glossary or []:
        for syn in term.synonyms or []:
            if syn and re.search(rf"\b{re.escape(syn.lower())}\b", lowered):
                hits.append({"table": "", "column": "", "value": term.term,
                             "match": "synonym", "score": 0.9, "maps_to": term.maps_to})
                break
    return sorted(hits, key=lambda h: -h["score"])
