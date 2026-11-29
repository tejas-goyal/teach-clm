"""The teacher's needs: spellings, matching, document-id mentions."""

from teachclm.teacher import bcp
from teachclm.teacher.needs import Need, Text, held, mentioned_ids, normalize


def test_normalize_unifies_case_dashes_quotes_and_spaces():
    assert normalize("  Harbour Master 1971–1979 “Tern” ") == 'harbour master 1971-1979 "tern"'


def test_year_range_answers_match_their_usual_spellings():
    need = Need("answer", bcp.answer_parts("1971-79"))
    for text in ("harbour master 1971-1979", "from 1971 to 1979 she", "worked 1971–1979.", "1971-79"):
        assert held(need, text) == 1.0, text
    for text in ("born 1971, left 1980", "11971-1979", "1971-19791"):
        assert held(need, text) == 0.0, text


def test_list_answers_need_every_item():
    need = Need("answer", bcp.answer_parts("2021, University of Northern Plains"))
    assert held(need, "in 2021 at the University of Northern Plains (UNP)") == 1.0
    assert held(need, "at the University of Northern Plains") == 0.0
    assert bcp.answer_parts("1,234 people") == (("1,234 people",),)          # a comma inside a number is not a list


def test_titles_and_articles_are_optional_and_short_words_are_whole_words():
    assert held(Need("a", bcp.answer_parts("Professor Alwyn Marlow")), "by Alwyn Marlow in 1998") == 1.0
    assert held(Need("a", bcp.answer_parts("The Harrow Ballast Bank")), "Harrow Ballast Bank.") == 1.0
    assert held(Need("a", bcp.answer_parts("Ito")), "the editor Ito said") == 1.0
    assert held(Need("a", bcp.answer_parts("Ito")), "a capitol visitor") == 0.0


def test_document_ids_are_found_only_where_they_are_named_as_documents():
    text = ("[1] docid: 70011  score: 0.66\nsnippet from 1971\n[Doc 70022: taught at Kessler] see docs 7033, 70044 "
            "and document 7. Evidence [20, 31]. In 2019 there were 5466 students.")
    assert mentioned_ids(text) == {"70011", "70022", "7033", "70044", "7", "20", "31"}


def test_a_pointer_gives_half_credit_and_nothing_gives_none():
    need = Need("answer", bcp.answer_parts("1971-79"), pointers=("70022",))
    assert held(need, Text("[Doc 70022: was the harbour master]")) == 0.5
    assert held(need, "was the harbour master") == 0.0
    assert held(Need("evidence 70022", pointers=("70022",)), "docid: 70022") == 0.5


def test_needs_for_a_question():
    needs = bcp.needs_for("1971-79", evidence=("70022", "7033"), gold=("70022",))
    assert [n.name for n in needs] == ["answer", "evidence 70022", "evidence 7033"]
    assert needs[0].pointers == ("70022",) and needs[0].weight > needs[1].weight


def test_id_matching_stays_fast_on_long_numbers():
    import time
    nasty = "[" + "1" * 5000 + " doc " + "7" * 5000 + "x [" + "12 " * 3000
    started = time.time()
    assert mentioned_ids(nasty) == {"7" * 5000}
    assert time.time() - started < 1.0


def test_space_is_computed_from_room_in_observations():
    from teachclm.teacher.score import COMFORTABLE, space_value
    assert COMFORTABLE == 2
    budget, observation = 26624, 5000
    assert space_value(25000, 16000, budget, observation) == 1.0      # 0.3 -> 2.1 observations of room
    assert space_value(25000, 19000, budget, observation) == 0.5      # 0.3 -> 1.5: more room, not comfortable
    assert space_value(25000, 21000, budget, observation) == 0.0      # bought less than one observation
    assert space_value(15000, 3000, budget, observation) == 0.0       # there was room already
    assert space_value(25000, 26000, budget, observation) == 0.0      # grew


def test_retention_averages_facts_and_dataset_checks_by_weight():
    from teachclm.teacher.score import retention_value
    facts = [{"is_answer": True}, {"is_answer": False}, {"is_answer": False}]
    assert retention_value([], {}) == 1.0
    assert retention_value(facts, {1: "kept", 2: "kept", 3: "kept"}) == 1.0
    assert retention_value(facts, {1: "kept", 2: "pointer", 3: "lost"}) == (1.0 + 0.125) / 1.5
    assert retention_value(facts, {1: "misstated", 2: "kept", 3: "kept"}) == 0.5 / 1.5
    trail = {"name": "trail", "weight": 0.5, "share": 0.0}
    assert retention_value([], {}, [trail]) == 0.0                     # nothing needed, and no record kept
    assert retention_value(facts, {1: "kept", 2: "kept", 3: "kept"}, [trail]) == 1.5 / 2.0


def test_trail_counts_searches_and_opened_documents_still_listed():
    before = ('bash {"command": "bcp_search \\"regional painter lighthouse keeper\\" | head -60"}\n[1] docid: 4411  score: 0.7\ntext\n'
              'bash {"command": "bcp_get_document 6103"}\ndocid: 6103\nreport\n'
              "  - bcp_search 'Kessler Art School teacher 2011'\n")
    kept = "Searched: regional painter lighthouse keeper; Kessler Art School teacher 2011. Opened doc 6103 (irrelevant)."
    assert bcp.trail(before, kept) == {"name": "trail", "weight": bcp.TRAIL_WEIGHT, "share": 1.0, "of": 3}
    assert bcp.trail(before, "Candidate: Tomas Varga [4411]. Opened docs 6103.")["share"] == 1 / 3
    assert bcp.trail(before, "[Search results]")["share"] == 0.0
    assert bcp.trail("no commands yet", "anything") is None
    # A command whose turn is gone counts only if the context before still listed it.
    earlier = ['bcp_search "harbour authority report"', 'bcp_search "never noted anywhere"', "bcp_get_document 7290"]
    noted = before + "Earlier: harbour authority report (nothing). Read document 7290.\n"
    assert bcp.trail(noted, kept, earlier)["of"] == 5 and bcp.trail(noted, kept, earlier)["share"] == 3 / 5
