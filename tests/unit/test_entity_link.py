import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests, sample_catalog
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import entity_link as el

CAT = sample_catalog()


def test_normalise_tanglish_and_tamil():
    out, lang = el.normalise_question("evvalavu vaadikkaiyaalar Chennai la?")
    assert lang == "tanglish" and "how many" in out and "customer" in out
    out, lang = el.normalise_question("வருமானம் எவ்வளவு?")
    assert lang == "ta" and "revenue" in out
    out, lang = el.normalise_question("how many customers?")
    assert lang == "en" and out == "how many customers?"
    out, _ = el.normalise_question("varumanam by nagar")
    assert "revenue" in out and "city" in out


def test_link_entities_exact_values():
    hits = el.link_entities("customers in Chennai", CAT.tables, [])
    assert hits[0]["value"] == "Chennai" and hits[0]["match"] == "exact"
    assert hits[0]["score"] == 1.0 and hits[0]["column"] == "city"
    assert el.link_entities("frobnicate zanzibar", CAT.tables, []) == []


def test_link_entities_fuzzy_and_phonetic():
    # one-char typo of a real value still links (fuzzy)
    hits = el.link_entities("customers in Chenai", CAT.tables, [])
    assert any(h["value"] == "Chennai" and h["match"] in ("fuzzy", "phonetic")
               for h in hits), hits
    hits = el.link_entities("completed orders only", CAT.tables, [])
    assert any(h["value"] == "completed" for h in hits)


def test_link_entities_glossary_synonyms():
    glossary = [GlossaryTerm("revenue", "money", synonyms=["sales"],
                             maps_to="SUM(orders.total_amount)")]
    hits = el.link_entities("sales by channel", CAT.tables, glossary)
    synonym_hits = [h for h in hits if h["match"] == "synonym"]
    assert synonym_hits and synonym_hits[0]["value"] == "revenue"
    assert synonym_hits[0]["maps_to"] == "SUM(orders.total_amount)"
    # sorted by score descending
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_skeleton_phonetic_helper():
    assert el._skeleton("Chennai") == el._skeleton("Chenai")
    assert el._skeleton("ab") == "ab"
    assert el._skeleton("Mumbai") != el._skeleton("Chennai")


if __name__ == "__main__":
    run_tests(globals())
