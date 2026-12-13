"""What a correct checker must say about each page in pages/ (used by tests and run_all).

page stem -> {dimension: primary failure reason, or None when the page must pass}
"""

EXPECTED: dict[str, dict[str, str | None]] = {
    "co2_pitch_ok": {"pitch": None},
    "co2_pitch_BROKEN_wrong_mapping": {"pitch": "NO_VARIATION"},
    "co2_pitch_BROKEN_reversed": {"pitch": "REVERSED"},
    "co2_pitch_BROKEN_clipped": {"pitch": "SATURATION"},
    "co2_pitch_BROKEN_time_offset": {"pitch": "TIME_OFFSET"},
    "co2_pitch_BROKEN_time_stretch": {"pitch": "TIME_DRIFT"},
    "co2_pitch_BROKEN_scale_linear_hz": {"pitch": "SCALE_MISMATCH"},
    "co2_pitch_BROKEN_wrong_column": {"pitch": "DETAIL_LOST"},
    "co2_fm_ok": {"brightness": None, "loudness": None},
    "co2_fm_BROKEN_index_constant": {"brightness": "NO_VARIATION", "loudness": None},
    "co2_tempo_ok": {"tempo": None},
    "co2_tempo_BROKEN_reversed": {"tempo": "REVERSED"},
}

# The two FM pages again, with the revised measurements (scripts/revised.py): FM depth as a peak
# deviation in Hz (fitted, carrier and modulator 220 Hz as in the page code) and loudness as the
# amplitude envelope. Same faults, same intended outcomes.
EXPECTED_REVISED: dict[str, dict[str, str | None]] = {
    "co2_fm_ok": {"fm_depth": None, "loudness": None},
    "co2_fm_BROKEN_index_constant": {"fm_depth": "NO_VARIATION", "loudness": None},
}
