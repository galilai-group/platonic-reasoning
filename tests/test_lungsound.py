from platonic.modalities.lungsound import findings, report, score


def test_report_round_trip():
    """Every report the template writes parses back to the findings of its events."""
    assert report(["Normal"]) == "Normal breath sounds." and findings(report(["Normal"])) == {"normal breath sounds"}
    r = report(["Normal", "Fine Crackle", "Wheeze"])
    assert r == "Continuous adventitious sounds: wheezes. Discontinuous adventitious sounds: fine crackles."
    assert findings(r) == {"continuous adventitious sounds", "discontinuous adventitious sounds", "wheezes", "fine crackles"}
    assert findings(report(["Wheeze+Crackle"])) == {"continuous adventitious sounds", "discontinuous adventitious sounds", "wheezes"}


def test_free_text_and_negation():
    assert findings("No wheezes or crackles; normal breath sounds.") == {"normal breath sounds"}
    assert findings("Fine crackles at the bases, no wheezes.") == {"discontinuous adventitious sounds", "fine crackles"}
    assert findings("Wheezes are not heard. Lungs are clear.") == {"normal breath sounds"}
    assert findings("Coarse rales and rhonchi") == {"coarse crackles", "rhonchi", "continuous adventitious sounds",
                                                    "discontinuous adventitious sounds"}  # fmt: skip
    assert findings("Normal breath sounds. Inspiratory stridor.") == {"stridor", "continuous adventitious sounds"}
    assert findings("A recording of breathing.") == set()


def test_score():
    fc, wz, nl = report(["Fine Crackle"]), report(["Wheeze"]), report(["Normal"])
    s = score([{"pred": fc, "refs": [fc]}] * 20 + [{"pred": nl, "refs": [wz]}] * 20 + [{"pred": nl, "refs": [nl]}] * 20)
    assert s["f1"]["fine crackles"] == 1 and s["f1"]["wheezes"] == 0 and abs(s["f1"]["normal breath sounds"] - 2 / 3) < 1e-4
    assert s["n_findings"] == 5 and s["record_acc"] == round(40 / 60, 4) and s["named"] == 1
