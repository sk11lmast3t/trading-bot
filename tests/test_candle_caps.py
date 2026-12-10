from core.exchange import _CANDLE_REQUEST_CAPS


def test_candle_caps_cover_spot_and_futures():
    assert _CANDLE_REQUEST_CAPS["kucoinfutures"] == 200
    assert _CANDLE_REQUEST_CAPS["kucoin"] == 1500
