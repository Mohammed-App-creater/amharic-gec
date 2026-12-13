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


def test_noise_is_deterministic():
    a = NoiseGenerator(seed=1)
    b = NoiseGenerator(seed=1)
    assert [a(s) for s in SENTS * 5] == [b(s) for s in SENTS * 5]


def test_noise_changes_text_when_ops_reported():
    gen = NoiseGenerator(NoiseConfig(clean_prob=0.0), seed=0)
    for s in SENTS * 50:
        noisy, ops = gen(s)
        assert (noisy != s) == bool(ops)


def test_clean_prob_roughly_respected():
    gen = NoiseGenerator(NoiseConfig(clean_prob=0.3), seed=0)
    clean = sum(1 for s in SENTS * 400 if not gen(s)[1])
    assert 0.25 < clean / 1200 < 0.35


def test_every_error_type_fires():
    gen = NoiseGenerator(NoiseConfig(clean_prob=0.0), seed=0)
    seen = Counter()
    for s in SENTS * 300:
        seen.update(gen(s)[1])
    assert set(seen) == set(NoiseConfig().weights)


def test_single_op_only():
    cfg = NoiseConfig(weights={"homophone": 1.0}, clean_prob=0.0, max_edits=1)
    gen = NoiseGenerator(cfg, seed=0)
    noisy, ops = gen("ሐኪሞች ሰጡ።")
    assert ops == ["homophone"]
    assert fidel.collapse_homophones(noisy) == fidel.collapse_homophones("ሐኪሞች ሰጡ።")


def test_noise_never_crashes_or_leaves_empty_words():
    from amgec.noise import NoiseConfig, NoiseGenerator
    cfg = NoiseConfig(error_rate=0.6, clean_prob=0.0)
    for k in cfg.weights:
        cfg.weights[k] = 1.0
    gen = NoiseGenerator(cfg, seed=0)
    sents = ["ሀ በ ሰ ለ መ።", "እኔ ና አንተ ወደ ቤት ሄድን።", "ው ስ ጥ ።"]
    for _ in range(3000):
        for s in sents:
            noisy, _ = gen(s)
            assert "  " not in noisy and noisy.strip() == noisy
    assert gen._merge(["", "ሀ"]) is None
