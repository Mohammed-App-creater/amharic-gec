from collections import Counter

from amgec import fidel
from amgec.noise import NoiseConfig, NoiseGenerator
from amgec.normalize import clean_document, clean_text


# ---------------------------------------------------------------- fidel
def test_split_compose_roundtrip():
    assert fidel.split("ሰ") == (0x1230, 0)
    assert fidel.split("ስ") == (0x1230, 5)
    assert fidel.compose(0x1230, 5) == "ስ"


def test_homophones():
    assert set(fidel.homophone_alternatives("ሀ")) == {"ሃ", "ሐ", "ሓ", "ኀ", "ኃ"}
    assert set(fidel.homophone_alternatives("ሰ")) == {"ሠ"}
    assert set(fidel.homophone_alternatives("ጹ")) == {"ፁ"}
    assert fidel.homophone_alternatives("በ") == []


def test_collapse_homophones():
    assert fidel.collapse_homophones("ሐኪም ሠራተኛ ዐቢይ ፀሐይ") == "ሀኪም ሰራተኛ አቢይ ጸሀይ"


def test_keyboard_keeps_vowel_order():
    for alt in fidel.keyboard_neighbours("ሱ"):
        assert fidel.split(alt)[1] == 1


# -------------------------------------------------------------- cleaning
def test_clean_punctuation_and_noise():
    raw = "ሰላም ነው:: ደህና ነህ፡፡ https://x.com @me 😀 በጣምምም ጥሩ!!!"
    assert clean_text(raw) == "ሰላም ነው። ደህና ነህ። በጣም ጥሩ!"


def test_clean_keeps_standard_spelling():
    s = "ሐኪሞች ሠራተኞች ዐቢይ ፀሐይ ናቸው።"
    assert clean_document(s) == [s]


def test_drops_english_sentences():
    assert clean_document("This is only English text here.") == []


# ----------------------------------------------------------------- noise
SENTS = [
    "የኢትዮጵያ መንግስት አዲስ የትምህርት ፖሊሲ ይፋ አደረገ።",
    "ሐኪሞች ስለ በሽታው መከላከያ መንገዶች ለህዝቡ ምክር ሰጡ።",
    "ተማሪዎች እና መምህራን በጉዳዩ ላይ አስተያየታቸውን ሰጥተዋል።",
]



