import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mtpond_paper_engine import (
    _engine_reserve_ratio,
    calculate_engine7_targets,
    calculate_engine8_target,
    calculate_engine9_coin_budget,
    calculate_engine9_next_buy_amount,
    calculate_stop_loss_price,
    create_position_state,
    evaluate_3m_reversal,
    evaluate_btc_health,
    evaluate_exit,
    evaluate_market_signal,
    fetch_pattern_rows,
    filter_candidates,
    get_strategy_params,
    process_paper_cycle,
    select_volume_spike_candidates,
    should_add_buy,
)
from papertrade_store import PaperTradeStore


def candles(count, price=100):
    return [
        {
            "trade_price": price,
            "opening_price": price - 1,
            "high_price": price + 1,
        }
        for _ in range(count)
    ]


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        return None

    def json(self):
        return self.value


class FakeMarketClient:
    def __init__(self, market, price):
        self.market = market
        self.price = price
        self.paths = []
        self.btc_candles = candles(25)
        self.pattern_payload: Any = {
            "status": "ok",
            "coins": [
                {
                    "market": market,
                    "price": price,
                    "trade_activity": {"trade_count_10m": 20},
                    "overall_score": 90,
                    "timeframes": {"30m": {"expected_volatility_pct": 2.0}},
                    "volume_radar": {"score": 9.1, "max_vol_pct": 20.3},
                }
            ],
        }

    async def get(self, url, params=None):
        self.paths.append(url)
        if url.endswith("/api/bb-patterns"):
            return FakeResponse(self.pattern_payload)
        if url.endswith("/v1/market/all"):
            return FakeResponse([{"market": self.market, "market_warning": "NONE"}])
        if url.endswith("/v1/ticker"):
            return FakeResponse([{"market": self.market, "trade_price": self.price}])
        if url.endswith("/v1/candles/minutes/60"):
            return FakeResponse(self.btc_candles)
        if url.endswith("/v1/candles/minutes/15"):
            return FakeResponse(candles(22))
        if url.endswith("/v1/candles/minutes/3"):
            rows = candles(8)
            rows[0] = {"trade_price": 103, "opening_price": 100, "high_price": 103}
            rows[1] = {"trade_price": 99, "opening_price": 101, "high_price": 102}
            rows[2] = {"trade_price": 100, "opening_price": 100, "high_price": 101}
            return FakeResponse(rows)
        raise AssertionError(f"Unexpected URL in paper test: {url}")


class MtPondPaperEngineTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = PaperTradeStore(str(Path(self.temp_dir.name) / "paper.sqlite3"))
        await self.store.initialize()

    async def asyncTearDown(self):
        self.temp_dir.cleanup()

    def test_candidate_filters_match_supported_engines(self):
        candidates = [
            {
                "market": "KRW-LOW",
                "price": 100,
                "trade_activity": {"trade_count_10m": 20},
                "overall_score": 90,
            },
            {
                "market": "KRW-HIGH",
                "price": 500,
                "trade_activity": {"trade_count_10m": 20},
                "overall_score": 90,
            },
        ]

        self.assertEqual(
            [row["market"] for row in filter_candidates(8, candidates)],
            ["KRW-LOW", "KRW-HIGH"],
        )
        self.assertEqual(
            [row["market"] for row in filter_candidates(7, candidates)],
            ["KRW-LOW", "KRW-HIGH"],
        )
        with self.assertRaises(ValueError):
            filter_candidates(99, candidates)

    def test_volume_spike_candidates_sort_by_radar_score_then_volume(self):
        candidates = [
            {
                "market": "KRW-VOLUME",
                "trades": 100,
                "score": 99,
                "volume_radar": {"score": 8, "max_vol_pct": 200},
            },
            {
                "market": "KRW-SCORE",
                "trades": 20,
                "score": 10,
                "volume_radar": {"score": 9, "max_vol_pct": 30},
            },
            {"market": "KRW-NORMAL", "trades": 500, "score": 100},
        ]

        selected = select_volume_spike_candidates(candidates)

        self.assertEqual(
            [candidate["market"] for candidate in selected],
            ["KRW-SCORE", "KRW-VOLUME"],
        )

    def test_volume_spike_candidates_exclude_downtrend_coins(self):
        rows = [
            {
                "market": "KRW-DUMP-SCORE",
                "price": 100,
                "trade_activity": {"trade_count_10m": 30},
                "overall_score": -10,
                "volume_radar": {"score": 9.8, "max_vol_pct": 120},
            },
            {
                "market": "KRW-DUMP-SLOPE",
                "price": 100,
                "trade_activity": {"trade_count_10m": 30},
                "overall_score": 80,
                "timeframes": {"3m": {"slope": -0.35}, "30m": {"expected_volatility_pct": 2.0}},
                "volume_radar": {"score": 9.5, "max_vol_pct": 90},
            },
            {
                "market": "KRW-DUMP-TREND",
                "price": 100,
                "trade_activity": {"trade_count_10m": 30},
                "overall_score": 80,
                "volume_radar": {"score": 9.3, "max_vol_pct": 80, "direction": "DOWN"},
            },
            {
                "market": "KRW-UP-SPIKE",
                "price": 100,
                "trade_activity": {"trade_count_10m": 30},
                "overall_score": 85,
                "timeframes": {"3m": {"slope": 0.4}, "30m": {"expected_volatility_pct": 2.0}},
                "volume_radar": {"score": 8.5, "max_vol_pct": 50},
            },
        ]

        filtered = filter_candidates(8, rows)
        selected = select_volume_spike_candidates(filtered)

        self.assertEqual([candidate["market"] for candidate in selected], ["KRW-UP-SPIKE"])

    def test_engine_targets_and_reversal_checks(self):
        first_target, second_target = calculate_engine7_targets(100)
        micro_target = calculate_engine8_target(100)
        reversal_candles = [
            {"trade_price": 103, "opening_price": 100, "high_price": 103},
            {"trade_price": 99, "opening_price": 101, "high_price": 102},
            {"trade_price": 100, "opening_price": 100, "high_price": 101},
            *candles(5),
        ]

        self.assertGreater(first_target, Decimal("100"))
        self.assertGreater(second_target, first_target)
        self.assertGreater(micro_target, Decimal("100"))
        self.assertTrue(evaluate_3m_reversal(reversal_candles)[0])
        self.assertEqual(evaluate_btc_health(candles(25))[0], "NORMAL")

    async def test_market_signal_matches_volume_spike_experiment(self):
        client = FakeMarketClient("KRW-TEST8", 100)
        with patch(
            "mtpond_paper_engine.BB_PATTERNS_API_URL",
            "https://patterns.test/api/bb-patterns",
        ):
            signal = await evaluate_market_signal(8, "KRW-TEST8", client)
            excluded_signal = await evaluate_market_signal(
                8,
                "KRW-TEST8",
                client,
                excluded_markets={"KRW-TEST8"},
            )
            client.pattern_payload["coins"][0]["volume_radar"] = None
            no_spike_signal = await evaluate_market_signal(8, "KRW-TEST8", client)

        self.assertEqual(
            signal,
            {"action": "BUY", "reason": "VOLUME_SPIKE_EXPERIMENT"},
        )
        self.assertEqual(
            excluded_signal,
            {"action": "HOLD", "reason": "CANDIDATE_FILTER"},
        )
        self.assertEqual(
            no_spike_signal,
            {"action": "HOLD", "reason": "NO_VOLUME_SPIKE"},
        )
        self.assertNotIn("https://api.upbit.com/v1/orders", client.paths)

    async def test_pattern_rows_accepts_current_api_envelope_and_legacy_list(self):
        client = FakeMarketClient("KRW-TEST", 100)

        self.assertEqual(len(await fetch_pattern_rows(client)), 1)
        client.pattern_payload = [{"market": "KRW-LEGACY"}]
        self.assertEqual(
            await fetch_pattern_rows(client),
            [{"market": "KRW-LEGACY"}],
        )
        client.pattern_payload = {"coins": None}
        with self.assertRaisesRegex(ValueError, "'coins' 필드"):
            await fetch_pattern_rows(client)

    async def test_engine7_and_engine8_entries_use_paper_ledger_only(self):
        for engine_version, market, price in (
            (7, "KRW-TEST7", 1000),
            (8, "KRW-TEST8", 100),
        ):
            await self.store.save_setup(
                engine_version,
                {
                    "activeVer": engine_version,
                    "initAmt": 10000,
                    "addAmt": 10000,
                    "limitAmt": 100000,
                    "maxCoincnt": 5,
                    "initialCapital": 100000,
                },
            )
            client = FakeMarketClient(market, price)

            with patch(
                "mtpond_paper_engine.BB_PATTERNS_API_URL",
                "https://patterns.test/api/bb-patterns",
            ):
                events = await process_paper_cycle(
                    self.store,
                    engine_version,
                    {
                        "activeVer": engine_version,
                        "initAmt": 10000,
                        "addAmt": 10000,
                        "limitAmt": 100000,
                        "maxCoincnt": 5,
                        "stopYN": "Y",
                    },
                    client,
                    timestamp=1000,
                )

            self.assertEqual(events, [
                {
                    "market": market,
                    "action": "BUY",
                    "reason": "VOLUME_SPIKE_EXPERIMENT",
                }
            ])
            self.assertGreater(
                {row[5]: row[9] for row in await self.store.get_wallet(engine_version)}[market],
                0,
            )
            self.assertNotIn(
                "https://api.upbit.com/v1/orders",
                client.paths,
            )

    async def test_paper_volume_spike_entry_bypasses_btc_and_candle_gates(self):
        market = "KRW-SPIKE"
        await self.store.save_setup(8, {"initialCapital": 100000})
        client = FakeMarketClient(market, 100)
        client.btc_candles[0]["trade_price"] = 100
        client.btc_candles[1]["trade_price"] = 101
        client.btc_candles[4]["trade_price"] = 104

        with patch(
            "mtpond_paper_engine.BB_PATTERNS_API_URL",
            "https://patterns.test/api/bb-patterns",
        ):
            events = await process_paper_cycle(
                self.store,
                8,
                {
                    "activeVer": 8,
                    "initAmt": 10000,
                    "addAmt": 10000,
                    "limitAmt": 100000,
                    "maxCoincnt": 5,
                    "stopYN": "Y",
                },
                client,
                timestamp=1000,
            )

        self.assertEqual(
            events,
            [
                {
                    "market": market,
                    "action": "BUY",
                    "reason": "VOLUME_SPIKE_EXPERIMENT",
                }
            ],
        )
        self.assertFalse(any("/minutes/15" in url or "/minutes/3" in url for url in client.paths))
        self.assertNotIn("https://api.upbit.com/v1/orders", client.paths)

    async def test_strategy_state_round_trips_per_engine_and_market(self):
        state = create_position_state(8, "KRW-LOW", Decimal("100"), Decimal("10"), 10)

        await self.store.save_strategy_state(4, 8, "KRW-LOW", state)
        restored = await self.store.get_strategy_states(4, 8)

        self.assertEqual(restored["KRW-LOW"], state)
        self.assertEqual(await self.store.get_strategy_states(4, 7), {})
        await self.store.delete_strategy_state(4, 8, "KRW-LOW")
        self.assertEqual(await self.store.get_strategy_states(4, 8), {})

    def test_engine7_tier_exit_and_engine8_tranche_exit(self):
        version7 = create_position_state(7, "KRW-TEST", Decimal("100"), Decimal("200"), 0)
        tier1 = evaluate_exit(
            7,
            version7,
            Decimal(version7["tier1_target"]),
            Decimal("100"),
            Decimal("200"),
            {"stopYN": "N"},
        )
        self.assertEqual(tier1["reason"], "TIER1_TAKE_PROFIT")
        self.assertEqual(tier1["volume"], Decimal(version7["tier1_volume"]))

        version8 = create_position_state(8, "KRW-LOW", Decimal("100"), Decimal("10"), 0)
        tranche = version8["tranches"][0]
        take_profit = evaluate_exit(
            8,
            version8,
            Decimal(tranche["target_price"]),
            Decimal("100"),
            Decimal("10"),
            {"stopYN": "N"},
        )
        self.assertEqual(take_profit["reason"], "TRANCHE_TAKE_PROFIT")
        self.assertEqual(take_profit["volume"], Decimal("10"))

    def test_stop_loss_is_two_times_take_profit(self):
        state = create_position_state(8, "KRW-TEST", Decimal("10000"), Decimal("2"), 0)
        tranche = state["tranches"][0]
        stop_price = calculate_stop_loss_price(
            Decimal(tranche["buy_price"]),
            Decimal(tranche["target_price"]),
        )

        self.assertEqual(Decimal(tranche["target_price"]), Decimal("10030"))
        self.assertEqual(stop_price, Decimal("9940"))
        stop = evaluate_exit(
            8,
            state,
            stop_price,
            Decimal("10000"),
            Decimal("2"),
            {"stopYN": "Y"},
        )
        self.assertEqual(stop["reason"], "TARGET_RATIO_STOP")
        self.assertEqual(stop["volume"], Decimal("2"))
        self.assertEqual(stop["tranche_id"], tranche["id"])
        self.assertIsNone(
            evaluate_exit(
                8,
                state,
                stop_price,
                Decimal("10000"),
                Decimal("2"),
                {"stopYN": "N"},
            )
        )

    def test_engine7_stop_uses_two_times_first_target(self):
        state = create_position_state(7, "KRW-TEST", Decimal("100"), Decimal("200"), 0)
        stop_price = calculate_stop_loss_price(
            Decimal("100"),
            Decimal(state["tier1_target"]),
        )

        stop = evaluate_exit(
            7,
            state,
            stop_price,
            Decimal("100"),
            Decimal("200"),
            {"stopYN": "Y"},
        )
        self.assertEqual(stop["reason"], "TARGET_RATIO_STOP")
        self.assertEqual(stop["volume"], Decimal("200"))

    def test_engine9_martingale_budget_wait_and_take_profit(self):
        setup = {
            "activeVer": 9,
            "initAmt": 10000,
            "limitAmt": 400000,
            "initialCapital": 1000000,
            "maxCoincnt": 5,
            "stopYN": "Y",
        }
        self.assertEqual(calculate_engine9_coin_budget(setup), Decimal("200000"))
        self.assertEqual(calculate_engine9_next_buy_amount(setup, 1), Decimal("20000"))
        self.assertEqual(calculate_engine9_next_buy_amount(setup, 2), Decimal("40000"))
        self.assertEqual(calculate_engine9_next_buy_amount(setup, 3), Decimal("80000"))

        state = create_position_state(9, "KRW-TEST", Decimal("10000"), Decimal("1"), 0)
        self.assertEqual(Decimal(state["target_price"]), Decimal("10030"))

        # Does not immediate stop-loss on drop
        self.assertIsNone(
            evaluate_exit(9, state, Decimal("9800"), Decimal("10000"), Decimal("1"), setup)
        )

        # Waits on crash (BTC not NORMAL or rebound not confirmed)
        self.assertFalse(
            should_add_buy(
                9, state, Decimal("9940"), Decimal("10000"), Decimal("1"),
                setup, "EMERGENCY", True, 120,
            )
        )
        self.assertFalse(
            should_add_buy(
                9, state, Decimal("9940"), Decimal("10000"), Decimal("1"),
                setup, "NORMAL", False, 120,
            )
        )

        # Triggers martingale add-buy up to 3 times when >= 3 ticks / 0.45% down and rebound confirmed
        self.assertTrue(
            should_add_buy(
                9, state, Decimal("9940"), Decimal("10000"), Decimal("1"),
                setup, "NORMAL", True, 120,
            )
        )
        state_third_add = {**state, "buy_count": 3}
        self.assertTrue(
            should_add_buy(
                9, state_third_add, Decimal("9940"), Decimal("10000"), Decimal("1"),
                setup, "NORMAL", True, 120,
            )
        )
        state_maxed = {**state, "buy_count": 4}
        self.assertFalse(
            should_add_buy(
                9, state_maxed, Decimal("9940"), Decimal("10000"), Decimal("1"),
                setup, "NORMAL", True, 120,
            )
        )

        # Exits entire position at 3-tick target
        tp = evaluate_exit(9, state, Decimal("10030"), Decimal("10000"), Decimal("1"), setup)
        self.assertEqual(tp, {"action": "SELL", "volume": Decimal("1"), "reason": "MARTINGALE_TAKE_PROFIT"})

    def test_v1_through_v6_engines_and_custom_strategy_params(self):
        custom_setup = {
            "activeVer": 1,
            "stopYN": "Y",
            "strategyParams": {
                "tp1Pct": 1.2,
                "tp2Pct": 2.4,
                "tpSplitCount": 2,
                "maxAddBuys": 3,
                "waterStepPct": -1.0,
                "reserveRatioPct": 25,
            },
        }
        params = get_strategy_params(1, custom_setup)
        self.assertEqual(params["tp1Pct"], 1.2)
        self.assertEqual(params["maxAddBuys"], 3)

        for ver in range(1, 7):
            s = {**custom_setup, "activeVer": ver}
            st = create_position_state(ver, "KRW-TEST", Decimal("10000"), Decimal("10"), 0, setup=s)
            self.assertGreater(Decimal(st["tier1_target"]), Decimal("10000"))
            ex = evaluate_exit(ver, st, Decimal(st["tier1_target"]), Decimal("10000"), Decimal("10"), s)
            self.assertIsNotNone(ex)
            self.assertEqual(ex["action"], "SELL")
            self.assertTrue(
                should_add_buy(ver, st, Decimal("9850"), Decimal("10000"), Decimal("10"), s, "NORMAL", True, 120)
            )
            self.assertFalse(
                should_add_buy(ver, {**st, "buy_count": 4}, Decimal("9850"), Decimal("10000"), Decimal("10"), s, "NORMAL", True, 120)
            )

    def test_v9_reserve_ratio_can_be_adjusted(self):
        self.assertEqual(_engine_reserve_ratio(9, {}), Decimal("0.50"))
        self.assertEqual(
            _engine_reserve_ratio(9, {"strategyParams": {"reserveRatioPct": 30}}),
            Decimal("0.30"),
        )
        self.assertEqual(
            _engine_reserve_ratio(9, {"strategyParams": {"reserveRatioPct": 70}}),
            Decimal("0.70"),
        )

    async def test_v8_does_not_immediately_rebuy_in_same_cycle_after_exit(self):
        market = "KRW-TRUST"
        await self.store.save_setup(8, {"activeVer": 8, "initialCapital": 500000, "initAmt": 100000, "maxCoincnt": 5})
        await self.store.execute_trade(8, market, 108, 925.92592593, "BUY")
        state = create_position_state(8, market, Decimal("108"), Decimal("925.92592593"), 1000)
        await self.store.save_strategy_state(8, 8, market, state)

        client = FakeMarketClient(market, 109)
        with patch("mtpond_paper_engine.BB_PATTERNS_API_URL", "https://patterns.test/api/bb-patterns"):
            events = await process_paper_cycle(
                self.store,
                8,
                {"activeVer": 8, "initAmt": 100000, "addAmt": 100000, "limitAmt": 200000, "maxCoincnt": 5, "stopYN": "Y"},
                client,
                timestamp=2000,
            )

        self.assertEqual(events, [{"market": market, "action": "SELL", "reason": "TRANCHE_TAKE_PROFIT"}])
        wallet = {row[5]: row[9] for row in await self.store.get_wallet(8)}
        self.assertAlmostEqual(wallet.get(market, 0.0), 0.0, places=8)

    def test_v10_uses_v8_entry_tp_and_v9_two_step_martingale_escape(self):
        # Candidate filter matches v8 (<500 KRW)
        rows = [
            {"market": "KRW-COIN", "price": 100, "trade_activity": {"trade_count_10m": 20}, "overall_score": 80},
            {"market": "KRW-MID", "price": 1000, "trade_activity": {"trade_count_10m": 20}, "overall_score": 80},
        ]
        self.assertEqual([r["market"] for r in filter_candidates(10, rows)], ["KRW-COIN"])

        setup = {
            "activeVer": 10,
            "initAmt": 10000,
            "limitAmt": 200000,
            "initialCapital": 1000000,
            "maxCoincnt": 5,
            "stopYN": "Y",
        }
        st = create_position_state(10, "KRW-COIN", Decimal("100"), Decimal("100"), 0)
        self.assertEqual(Decimal(st["target_price"]), Decimal("101"))

        # No immediate stop-loss
        self.assertIsNone(evaluate_exit(10, st, Decimal("95"), Decimal("100"), Decimal("100"), setup))

        # Allows up to 2 martingale buys (buy_count 1 and 2), blocks 3rd (buy_count 3)
        self.assertTrue(should_add_buy(10, st, Decimal("98"), Decimal("100"), Decimal("100"), setup, "NORMAL", True, 120))
        self.assertTrue(should_add_buy(10, {**st, "buy_count": 2}, Decimal("98"), Decimal("100"), Decimal("100"), setup, "NORMAL", True, 120))
        self.assertFalse(should_add_buy(10, {**st, "buy_count": 3}, Decimal("98"), Decimal("100"), Decimal("100"), setup, "NORMAL", True, 120))

        # Exits at v8 target
        tp = evaluate_exit(10, st, Decimal("101"), Decimal("100"), Decimal("100"), setup)
        self.assertEqual(tp, {"action": "SELL", "volume": Decimal("100"), "reason": "MARTINGALE_TAKE_PROFIT"})

    async def test_v11_buys_additional_coins_down_to_20pct_reserve_when_stagnant(self):
        # Candidate filter matches v8/v10 (<500 KRW)
        rows = [
            {"market": "KRW-HOLD", "price": 100, "trade_activity": {"trade_count_10m": 20}, "overall_score": 90},
            {"market": "KRW-ADD1", "price": 100, "trade_activity": {"trade_count_10m": 20}, "overall_score": 85},
            {"market": "KRW-ADD2", "price": 100, "trade_activity": {"trade_count_10m": 20}, "overall_score": 80},
            {"market": "KRW-ADD3", "price": 100, "trade_activity": {"trade_count_10m": 20}, "overall_score": 75},
            {"market": "KRW-HIGH", "price": 1000, "trade_activity": {"trade_count_10m": 20}, "overall_score": 95},
        ]
        self.assertEqual(
            [r["market"] for r in filter_candidates(11, rows)],
            ["KRW-HOLD", "KRW-ADD1", "KRW-ADD2", "KRW-ADD3"],
        )

        # Hold 1 coin with maxCoincnt=1, initialCapital=100,000, initAmt=20,000 -> KRW remaining 80,000
        # At 20% reserve, spendable = 80,000 - 20,000 = 60,000 -> buys ADD1, ADD2, ADD3 (leaves >=20% reserve)
        setup = {
            "activeVer": 11,
            "initAmt": 20000,
            "limitAmt": 200000,
            "initialCapital": 100000,
            "maxCoincnt": 1,
            "stopYN": "Y",
            "strategyParams": {"stagnantMinutes": 60, "reserveRatioPct": 10.0},
        }
        await self.store.save_setup(11, setup)
        await self.store.execute_trade(11, "KRW-HOLD", 100.0, 200.0, "BUY")
        st = create_position_state(11, "KRW-HOLD", Decimal("100"), Decimal("200"), 1000)
        await self.store.save_strategy_state(11, 11, "KRW-HOLD", st)

        class MultiCoinClient:
            async def get(self, url, params=None):
                if "bb-patterns" in url:
                    return FakeResponse({"data": rows})
                if "market/all" in url:
                    return FakeResponse([{"market": r["market"], "market_warning": "NONE"} for r in rows])
                if "ticker" in url:
                    return FakeResponse([{"market": r["market"], "trade_price": r["price"]} for r in rows])
                if "/minutes/60" in url:
                    return FakeResponse([{"trade_price": 100000000} for _ in range(25)])
                if "/minutes/15" in url:
                    return FakeResponse([{"trade_price": 100 - i} for i in range(22)])
                if "/minutes/3" in url:
                    return FakeResponse([
                        {"opening_price": 99, "trade_price": 100, "low_price": 98, "candle_acc_trade_volume": 10}
                        for _ in range(8)
                    ])
                raise AssertionError(f"Unexpected URL: {url}")

        with patch("mtpond_paper_engine.BB_PATTERNS_API_URL", "https://patterns.test/api/bb-patterns"):
            # Not stagnant yet (elapsed 30 min < 60 min)
            events_early = await process_paper_cycle(
                self.store, 11, setup, MultiCoinClient(), timestamp=1000 + 1800
            )
            self.assertEqual(events_early, [])

            # Stagnant (elapsed 61 min >= 60 min): buys up to 20% reserve floor
            events_stagnant = await process_paper_cycle(
                self.store, 11, setup, MultiCoinClient(), timestamp=1000 + 3660
            )

        self.assertGreaterEqual(len(events_stagnant), 2)
        self.assertTrue(all(e["reason"] == "STAGNANT_RESERVE_BUY" for e in events_stagnant))
        wallet = {row[5]: row[9] for row in await self.store.get_wallet(11)}
        krw_left = wallet.get("KRW", 0.0)
        total_eq = krw_left + sum(
            amt * (1000.0 if m == "KRW-HIGH" else 100.0)
            for m, amt in wallet.items()
            if m != "KRW"
        )
        self.assertGreaterEqual(krw_left, total_eq * 0.20)

    async def test_engine9_new_entry_checks_15m_uptrend_and_3m_reversal(self):
        market = "KRW-TEST9"
        await self.store.save_setup(
            9,
            {
                "activeVer": 9,
                "initAmt": 10000,
                "limitAmt": 200000,
                "maxCoincnt": 5,
                "initialCapital": 100000,
            },
        )
        client = FakeMarketClient(market, 100)
        with patch(
            "mtpond_paper_engine.BB_PATTERNS_API_URL",
            "https://patterns.test/api/bb-patterns",
        ):
            events = await process_paper_cycle(
                self.store,
                9,
                {
                    "activeVer": 9,
                    "initAmt": 10000,
                    "limitAmt": 200000,
                    "maxCoincnt": 5,
                    "stopYN": "Y",
                },
                client,
                timestamp=1000,
            )
            signal = await evaluate_market_signal(9, market, client)

        self.assertEqual(
            events,
            [{"market": market, "action": "BUY", "reason": "VOLUME_SPIKE_EXPERIMENT"}],
        )
        self.assertEqual(signal, {"action": "BUY", "reason": "VOLUME_SPIKE_EXPERIMENT"})
        self.assertTrue(any("/minutes/15" in url for url in client.paths))
        self.assertTrue(any("/minutes/3" in url for url in client.paths))

    async def test_advisor_endpoints_used_first_with_upbit_fallback(self):
        from mtpond_paper_engine import fetch_candles, fetch_prices, fetch_tradable_markets

        class AdvisorClient:
            def __init__(self, fail_advisor: bool = False):
                self.fail_advisor = fail_advisor
                self.paths = []

            async def get(self, url, params=None):
                self.paths.append(url)
                if "/api/advisor/market-states" in url:
                    if self.fail_advisor:
                        raise httpx.ConnectError("advisor down")
                    return FakeResponse(
                        {
                            "tradable_markets": ["KRW-BTC", "KRW-ETH"],
                            "prices": {"KRW-BTC": 150000000},
                        }
                    )
                if "/api/advisor/candles/" in url:
                    if self.fail_advisor:
                        raise httpx.ConnectError("advisor down")
                    return FakeResponse(
                        {
                            "candles": [
                                {
                                    "market": "KRW-BTC",
                                    "opening_price": 150000000,
                                    "trade_price": 150100000,
                                    "high_price": 150200000,
                                    "low_price": 149900000,
                                    "candle_acc_trade_volume": 12.5,
                                }
                            ]
                        }
                    )
                if url == "https://api.upbit.com/v1/market/all":
                    return FakeResponse([{"market": "KRW-BTC", "market_warning": "NONE"}])
                if url == "https://api.upbit.com/v1/ticker":
                    return FakeResponse([{"market": "KRW-ETH", "trade_price": 5000000}])
                if "/v1/candles/minutes/" in url:
                    return FakeResponse([{"market": "KRW-BTC", "trade_price": 149000000}])
                raise AssertionError(f"Unexpected URL: {url}")

        with patch(
            "mtpond_paper_engine.BB_PATTERNS_API_URL",
            "https://advisor-ok.test/api/bb-patterns",
        ):
            ok_client = AdvisorClient(fail_advisor=False)
            markets = await fetch_tradable_markets(ok_client)
            prices = await fetch_prices(ok_client, ["KRW-BTC", "KRW-ETH"])
            candles = await fetch_candles(ok_client, "KRW-BTC", 3, 1)

        self.assertEqual(markets, {"KRW-BTC", "KRW-ETH"})
        self.assertEqual(prices["KRW-BTC"], Decimal("150000000"))
        self.assertEqual(prices["KRW-ETH"], Decimal("5000000"))
        self.assertEqual(candles[0]["trade_price"], 150100000)
        self.assertTrue(any("/api/advisor/market-states" in p for p in ok_client.paths))
        self.assertTrue(any("/api/advisor/candles/3/KRW-BTC" in p for p in ok_client.paths))

        with patch(
            "mtpond_paper_engine.BB_PATTERNS_API_URL",
            "https://advisor-down.test/api/bb-patterns",
        ):
            down_client = AdvisorClient(fail_advisor=True)
            fb_markets = await fetch_tradable_markets(down_client)
            fb_prices = await fetch_prices(down_client, ["KRW-ETH"])
            fb_candles = await fetch_candles(down_client, "KRW-BTC", 3, 1)

        self.assertEqual(fb_markets, {"KRW-BTC"})
        self.assertEqual(fb_prices["KRW-ETH"], Decimal("5000000"))
        self.assertEqual(fb_candles[0]["trade_price"], 149000000)

    async def test_v12_limits_additional_stagnant_buys_to_configured_count_default_3(self):
        self.assertEqual(get_strategy_params(12, {})["stagnantMaxBuyCount"], 3)
        self.assertEqual(
            get_strategy_params(12, {"strategyParams": {"stagnantMaxBuyCount": 2}})["stagnantMaxBuyCount"],
            2,
        )

        # Verify stagnant expansion in v12 buys at most 3 coins by default
        await self.store.save_setup(
            12,
            {
                "activeVer": 12,
                "initAmt": 10000,
                "limitAmt": 100000,
                "maxCoincnt": 1,
                "initialCapital": 200000,
            },
        )
        # Seed 1 holding so maxCoincnt=1 blocks normal entry, and stagnant check triggers
        await self.store.execute_trade(12, "KRW-HOLD", 100, 100, "BUY")

        class FiveCoinAdvisorClient:
            async def get(self, url, params=None):
                if "/api/advisor/market-states" in url:
                    return FakeResponse(
                        {
                            "tradable_markets": ["KRW-HOLD", "KRW-A", "KRW-B", "KRW-C", "KRW-D", "KRW-E"],
                            "prices": {
                                "KRW-HOLD": 100,
                                "KRW-A": 100,
                                "KRW-B": 100,
                                "KRW-C": 100,
                                "KRW-D": 100,
                                "KRW-E": 100,
                            },
                        }
                    )
                if "api/bb-patterns" in url:
                    return FakeResponse(
                        {
                            "btc_regime": {"is_crash": False},
                            "coins": [
                                {"market": m, "radar_score": 90 - idx, "volume_spike_ratio": 5.0, "rsi_14": 50}
                                for idx, m in enumerate(["KRW-A", "KRW-B", "KRW-C", "KRW-D", "KRW-E"])
                            ],
                        }
                    )
                raise AssertionError(f"Unexpected URL: {url}")

        with patch("mtpond_paper_engine.BB_PATTERNS_API_URL", "https://v12.test/api/bb-patterns"):
            events = await process_paper_cycle(
                self.store,
                12,
                {
                    "activeVer": 12,
                    "initAmt": 10000,
                    "limitAmt": 100000,
                    "maxCoincnt": 1,
                    "stopYN": "N",
                },
                FiveCoinAdvisorClient(),
                timestamp=10**10,
            )

        stagnant_buys = [e for e in events if e.get("reason") == "STAGNANT_RESERVE_BUY"]
        self.assertEqual(len(stagnant_buys), 3)


if __name__ == "__main__":
    unittest.main()
