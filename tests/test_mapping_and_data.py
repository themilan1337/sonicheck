import json

import numpy as np
import pytest

from sonicheck.data import DEFAULT_CSV, load_noaa_csv, parse_noaa_csv
from sonicheck.mapping import (
    MappingError,
    declared_param_name,
    extract_block,
    parse_mapping,
    read_mapping,
    static_automated_params,
)

from .conftest import PAGES


def test_committed_noaa_file_shape(noaa):
    # facts about the committed file, read from it: 823 monthly rows, March 1958 to September 2026
    assert len(noaa) == 823
    assert noaa.values[0] == pytest.approx(315.71)
    assert noaa.values[-1] == pytest.approx(426.07)
    assert noaa.decimal_date[0] == pytest.approx(1958.2027)
    assert noaa.values.min() > 310 and noaa.values.max() < 435


def test_other_column_and_missing_rows_dropped():
    text = (
        "# comment\nyear,month,decimal date,average,deseasonalized\n"
        "2000,1,2000.04,370.0,368.0\n2000,2,2000.12,-99.99,369.0\n2000,3,2000.20,372.0,370.0\n"
    )
    s = parse_noaa_csv(text, "average")
    assert list(s.values) == [370.0, 372.0]
    assert list(parse_noaa_csv(text, "deseasonalized").values) == [368.0, 369.0, 370.0]
    with pytest.raises(ValueError):
        parse_noaa_csv(text, "nope")


def test_every_page_has_a_valid_block():
    pages = sorted(PAGES.glob("*.html"))
    assert len(pages) == 12
    for p in pages:
        m = read_mapping(p.read_text(encoding="utf-8"))
        assert m.time.duration_s == 60
        assert m.dataset_url.endswith("co2_mm_mlo.csv")


def test_log_mapping_endpoints_and_polarity(pitch_mapping):
    ch = pitch_mapping.channels[0]
    out = ch.to_output(np.array([310.0, 372.5, 435.0]))
    assert out == pytest.approx([220.0, 440.0, 880.0])  # equal steps in octaves
    neg = type(ch)(
        ch.id,
        ch.dimension,
        ch.audio_param,
        ch.data_range,
        ch.output_range,
        ch.unit,
        ch.scale,
        "negative",
    )
    assert neg.to_output(np.array([310.0, 435.0])) == pytest.approx([880.0, 220.0])
    # data outside the declared range is held at the ends
    assert ch.to_output(np.array([100.0, 900.0])) == pytest.approx([220.0, 880.0])


def test_time_map_is_linear_in_sample_index(pitch_mapping):
    ts = pitch_mapping.time.sample_times(823)
    assert ts[0] == 1.0 and ts[-1] == 59.0
    assert np.allclose(np.diff(ts), 58 / 822)


def _raw(pitch_mapping):
    return json.loads(json.dumps(pitch_mapping.raw))


def test_invalid_blocks_are_rejected(pitch_mapping):
    with pytest.raises(MappingError):
        extract_block("<html><script>1</script></html>")
    bad = _raw(pitch_mapping)
    bad["schema"] = "other/9"
    with pytest.raises(MappingError):
        parse_mapping(bad)
    bad = _raw(pitch_mapping)
    bad["channels"][0]["dimension"] = "timbre"
    with pytest.raises(MappingError):
        parse_mapping(bad)
    bad = _raw(pitch_mapping)
    bad["channels"][0]["output_range"] = [0, 880]  # log scale needs positive
    with pytest.raises(MappingError):
        parse_mapping(bad)
    bad = _raw(pitch_mapping)
    bad["time"]["audio_end_s"] = 70
    with pytest.raises(MappingError):
        parse_mapping(bad)
    with pytest.raises(MappingError):
        read_mapping('<script type="application/json" id="sonification-mapping">{oops</script>')


def test_static_param_scan_sees_what_each_page_automates():
    ok = (PAGES / "co2_pitch_ok.html").read_text(encoding="utf-8")
    assert "frequency" in static_automated_params(ok)
    fm = (PAGES / "co2_fm_ok.html").read_text(encoding="utf-8")
    assert static_automated_params(fm) == {"gain"}
    assert declared_param_name("OscillatorNode.frequency") == "frequency"
    assert declared_param_name("gain") == "gain"


def test_load_default_equals_parse():
    a = load_noaa_csv()
    b = parse_noaa_csv(DEFAULT_CSV.read_text(encoding="utf-8"))
    assert np.array_equal(a.values, b.values)


def test_prose_after_the_audio_param_name_is_dropped(pitch_mapping):
    from sonicheck.mapping import parse_mapping

    raw = json.loads(json.dumps(pitch_mapping.raw))
    raw["channels"][0]["audio_param"] = "GainNode.gain (modGain, drives OscillatorNode.frequency)"
    assert parse_mapping(raw).channels[0].audio_param == "GainNode.gain"
    raw["channels"][0]["audio_param"] = "the carrier"  # nothing recognisable: kept as written
    assert parse_mapping(raw).channels[0].audio_param == "the carrier"
