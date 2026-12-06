"""
Web layer: handler validation (pure functions) and the HTTP contract
(real server on an ephemeral port). The UI is untrusted input, so every
client mistake must come back as a 4xx with a message, never a 500.
"""
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.web import api
from src.web.server import make_server

SMALL = {"seed": 5, "comparables": 120, "targets": 12}


# ----------------------------------------------------------------------
# handlers
# ----------------------------------------------------------------------
def test_market_returns_summary_valuations_and_calibration():
    r = api.run_market({**SMALL, "confidence": 0.9})
    assert r["settings"] == {**SMALL, "confidence": 0.9, "interval": "fair_value"}
    assert len(r["valuations"]) == 12
    assert [c["level"] for c in r["calibration"]] == api.CALIBRATION_LEVELS
    s = r["summary"]
    assert 0 <= s["empirical_coverage"] <= 1
    assert s["mean_absolute_error_bps"] < s["naive_baseline_mae_bps"]
    for v in r["valuations"]:
        assert v["ci_low_bps"] < v["point_estimate_spread_bps"] < v["ci_high_bps"]


def test_market_is_cached_after_first_fit():
    api.CACHE.clear()
    first = api.run_market(SMALL)
    second = api.run_market(SMALL)
    assert first["timing"]["engine_cached"] is False
    assert second["timing"]["engine_cached"] is True
    assert first["valuations"] == second["valuations"]


def test_cache_is_bounded():
    cache = api.EngineCache(size=2)
    for seed in (1, 2, 3):
        cache.get(seed, 100, 3)
    assert len(cache._items) == 2
    assert (1, 100) not in cache._items


@pytest.mark.parametrize("params, message", [
    ({"comparables": 99}, "between 100 and 2000"),
    ({"comparables": 10_000}, "between 100 and 2000"),
    ({"targets": 0}, "between 1 and 1000"),
    ({"seed": -1}, "seed"),
    ({"seed": "42"}, "integer"),
    ({"seed": True}, "integer"),
    ({"seed": 4.5}, "integer"),
    ({"confidence": 1.0}, "between 0.01 and 0.999"),
    ({"confidence": 0}, "between 0.01 and 0.999"),
    ({"confidence": "high"}, "finite number"),
    ({"interval": "both"}, "interval"),
])
def test_market_rejects_bad_settings(params, message):
    with pytest.raises(api.ApiError, match=message):
        api.run_market({**SMALL, **params})


def test_price_handles_ratings_by_name_and_flags_edge_cases():
    r = api.price_bonds({**SMALL, "base_yield": 0.03, "bonds": [
        {"bond_id": "A", "duration": 5, "rating": "bbb", "sector_idx": 1, "liquidity_score": 0.2},
        {"bond_id": "LONG", "duration": 45, "rating_score": 6, "sector_idx": 1, "liquidity_score": 0.2},
        {"bond_id": "NEWSEC", "duration": 5, "rating_score": 3, "sector_idx": 99, "liquidity_score": 0.2},
    ]})
    a, long_, newsec = r["bonds"]
    assert a["rating_score"] == 3 and a["fair_value"]["is_extrapolation"] is False
    assert long_["fair_value"]["is_extrapolation"] and newsec["fair_value"]["is_extrapolation"]
    for b in r["bonds"]:
        assert b["observed_quote"]["std_bps"] > b["fair_value"]["std_bps"]
        assert b["price_low"] <= b["price"] <= b["price_high"]


@pytest.mark.parametrize("bonds, message", [
    ("nope", "must be a list"),
    ([], "between 1 and 200"),
    ([{}] * 201, "between 1 and 200"),
    ([42], "must be an object"),
    ([{"duration": 5, "rating_score": 3, "sector_idx": 1.5, "liquidity_score": 0.2}], "sector_idx"),
    ([{"duration": 5, "rating_score": 9, "sector_idx": 1, "liquidity_score": 0.2}], "rating"),
    ([{"duration": 5, "rating": "ZZ", "sector_idx": 1, "liquidity_score": 0.2}], "rating"),
    ([{"duration": -1, "rating_score": 3, "sector_idx": 1, "liquidity_score": 0.2}], "duration"),
    ([{"duration": 5, "rating_score": 3, "sector_idx": 1, "liquidity_score": 2}], "liquidity_score"),
    ([{"duration": 5, "rating_score": 3, "sector_idx": 1}], "liquidity_score"),
    ([{"bond_id": "x" * 65, "duration": 5, "rating_score": 3, "sector_idx": 1, "liquidity_score": .2}], "bond_id"),
])
def test_price_rejects_bad_bonds(bonds, message):
    with pytest.raises(api.ApiError, match=message):
        api.price_bonds({**SMALL, "bonds": bonds})


def test_sensitivity_rating_sweep_is_monotone():
    r = api.sensitivity({**SMALL, "feature": "rating_score",
                         "base": {"duration": 5, "rating_score": 3, "sector_idx": 1, "liquidity_score": 0.3}})
    means = [p["mean"] for p in r["points"]]
    assert len(means) == 7 and all(b > a for a, b in zip(means, means[1:]))


def test_sensitivity_flags_and_widens_beyond_observed_range():
    r = api.sensitivity({**SMALL, "feature": "duration", "points": 30,
                         "base": {"duration": 5, "rating_score": 3, "sector_idx": 1, "liquidity_score": 0.3}})
    hi = r["observed_range"][1]
    inside = [p for p in r["points"] if p["x"] <= hi and not p["is_extrapolation"]]
    beyond = [p for p in r["points"] if p["x"] > hi + 5]
    assert beyond and all(p["is_extrapolation"] for p in beyond)
    assert min(p["std"] for p in beyond) > max(p["std"] for p in inside)


def test_daycount_and_cashflows():
    dc = api.day_count({"start": "2026-02-28", "end": "2026-03-31"})
    assert dc["fractions"]["30/360"] * 360 == pytest.approx(33)
    assert dc["fractions"]["30/360 US"] * 360 == pytest.approx(30)
    cf = api.cashflows({"face_value": 100, "coupon_rate": 0.05, "coupons_per_year": 2,
                        "issue_date": "2025-01-01", "maturity_date": "2030-01-01",
                        "settlement_date": "2025-01-01", "yield_rate": 0.05, "day_count": "30/360"})
    assert cf["dirty_price"] == pytest.approx(100.0, abs=1e-9)
    assert cf["clean_price"] == pytest.approx(cf["dirty_price"] - cf["accrued_interest"])
    assert len(cf["schedule"]) == 10


@pytest.mark.parametrize("params, message", [
    ({"start": "2026-02-30", "end": "2026-03-01"}, "valid date"),
    ({"start": 20260101, "end": "2026-03-01"}, "date string"),
    ({"start": "2026-03-01", "end": "2026-01-01"}, "before"),
    ({"start": "1900-01-01", "end": "2900-01-01"}, "too long"),
])
def test_daycount_rejects_bad_dates(params, message):
    with pytest.raises(api.ApiError, match=message):
        api.day_count(params)


@pytest.mark.parametrize("override, message", [
    ({"settlement_date": "2031-01-01"}, "settlement_date"),
    ({"maturity_date": "2024-01-01"}, "maturity_date"),
    ({"coupons_per_year": 5}, "coupons_per_year"),
    ({"day_count": "ACT/ACT"}, "day_count"),
    ({"yield_rate": float("nan")}, "finite"),
    ({"maturity_date": "2200-01-01"}, "at most"),
])
def test_cashflows_rejects_bad_term_sheets(override, message):
    params = {"face_value": 100, "coupon_rate": 0.05, "coupons_per_year": 2,
              "issue_date": "2025-01-01", "maturity_date": "2030-01-01",
              "settlement_date": "2026-01-01", "yield_rate": 0.05, "day_count": "30/360"}
    with pytest.raises(api.ApiError, match=message):
        api.cashflows({**params, **override})


def test_live_invariant_checks_all_pass():
    r = api.invariant_checks(SMALL)
    failed = [c for c in r["checks"] if not c["passed"]]
    assert not failed, failed


def test_handlers_reject_non_object_bodies():
    for handler in api.ROUTES.values():
        with pytest.raises(api.ApiError):
            handler([1, 2, 3])


# ----------------------------------------------------------------------
# HTTP contract
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def base_url():
    server = make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _request(url, method="GET", body=None, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_http_serves_ui_health_and_meta(base_url):
    status, headers, body = _request(base_url + "/")
    assert status == 200 and b"Illiquid Asset Valuation Engine" in body
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert _request(base_url + "/api/health")[0] == 200
    meta = json.loads(_request(base_url + "/api/meta")[2])
    assert meta["day_counts"] == ["ACT/360", "ACT/365", "30/360", "30/360 US"]


def test_http_post_market(base_url):
    status, _, body = _request(base_url + "/api/market", "POST", SMALL)
    assert status == 200 and len(json.loads(body)["valuations"]) == 12


@pytest.mark.parametrize("path, method, kwargs, expected", [
    ("/api/market", "POST", {"raw": b"{not json"}, 400),
    ("/api/market", "POST", {"raw": b"\xff\xfe"}, 400),
    ("/api/market", "POST", {"body": {"comparables": 1}}, 400),
    ("/api/market", "POST", {"raw": b"{\"seed\": NaN}"}, 400),
    ("/api/nope", "POST", {"body": {}}, 404),
    ("/../../etc/passwd", "GET", {}, 404),
    ("/static/../server.py", "GET", {}, 404),
    ("/api/market", "POST", {"raw": b"x" * 300_000}, 413),
])
def test_http_client_errors_are_4xx_with_message(base_url, path, method, kwargs, expected):
    status, _, body = _request(base_url + path, method, **kwargs)
    assert status == expected
    payload = json.loads(body)
    assert "error" in payload and "Traceback" not in payload["error"]


def test_http_concurrent_requests_fit_once_and_agree(base_url):
    params = {"seed": 777, "comparables": 150, "targets": 10}
    api.CACHE.clear()
    misses_before = api.CACHE.misses
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: _request(base_url + "/api/market", "POST", params), range(12)))
    assert all(status == 200 for status, _, _ in results)
    valuations = {json.dumps(json.loads(body)["valuations"]) for _, _, body in results}
    assert len(valuations) == 1
    assert api.CACHE.misses - misses_before == 1
