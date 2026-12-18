from amgec.baseline import SymSpellCorrector
from amgec.diff import highlight_spans, word_edits

CORPUS = ["ሐኪሞች ስለ በሽታው ምክር ሰጡ።", "ዛሬ ምን እንደተፈፀመብኝ አውቃለሁ።",
          "መካከለኛ አውሮፓ በአውሮፓ መካከል ነው።"] * 5


def test_edit_labels():
    assert word_edits("ሀኪሞች ሰጡ።", "ሐኪሞች ሰጡ።")[0].label == "homophone"
    assert word_edits("ሰጡ::", "ሰጡ።")[0].label == "punctuation"
    assert word_edits("ብኝአውቃለሁ", "ብኝ አውቃለሁ")[0].label == "spacing (split/merge)"
    assert word_edits("ጥረተችን", "ጥረታችን")[0].label == "vowel"
    assert word_edits("ሰላም ነው።", "ሰላም ነው።") == []


def test_highlight_spans_cover_output():
    spans = highlight_spans("ሀኪሞች ምክር ሰጡ::", "ሐኪሞች ምክር ሰጡ።")
    assert "".join(t for t, _ in spans).split() == ["ሐኪሞች", "ምክር", "ሰጡ።"]
    assert any(lbl == "homophone" for _, lbl in spans)


def test_symspell_fixes_common_errors():
    b = SymSpellCorrector(min_count=3).fit(CORPUS)
    assert b.correct("ሐኪሞች ስለ በሽታው ምክር ሰጡ።") == "ሐኪሞች ስለ በሽታው ምክር ሰጡ።"   # untouched
    assert b.correct("ሐኪሞች ስለ በሽታው ምክር ሰጡ፡።") != ""
    assert b.correct("ሐኪሞች ስለ በሽተው ምክር ሰጡ።") == "ሐኪሞች ስለ በሽታው ምክር ሰጡ።"   # vowel
    assert b.correct("ዛሬ ምን እንደተፈፀመብኝአውቃለሁ።") == "ዛሬ ምን እንደተፈፀመብኝ አውቃለሁ።"  # merge
    assert b.correct("መካከለኛ አ ውሮፓ በአውሮፓ መካከል ነው።") == "መካከለኛ አውሮፓ በአውሮፓ መካከል ነው።"  # split

