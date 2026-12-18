from amgec.metrics import cer, evaluate, word_prf


SRC = ["ሀኪሞች ምክር ሰጡ።", "ልጆቹ ቤት ሄዱ።"]
REF = ["ሐኪሞች ምክር ሰጡ።", "ልጆቹ ቤት ሄዱ።"]


def test_perfect_correction():
    m = evaluate(SRC, REF, REF)
    assert m["exact_match"] == 1.0
    assert m["cer_output"] == 0.0
    assert m["error_reduction"] == 1.0
    assert m["f0.5"] == 1.0
    assert m["false_alarm_rate"] == 0.0


def test_copying_input_fixes_nothing():
    m = evaluate(SRC, SRC, REF)
    assert m["error_reduction"] == 0.0
    assert m["exact_match"] == 0.5


def test_wrong_change_is_penalised():
    pred = ["ሐኪሞች ምክር ሰጡ።", "ልጆቹ ቤቶች ሄዱ።"]  # second sentence was already correct
    m = evaluate(SRC, pred, REF)
    assert m["false_alarm_rate"] == 1.0
    assert word_prf(SRC, pred, REF)["precision"] < 1.0


def test_cer():
    assert cer(["abc"], ["abd"]) == 1 / 3


