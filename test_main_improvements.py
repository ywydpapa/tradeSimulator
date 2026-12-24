import unittest
from unittest.mock import AsyncMock, patch

import main


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeAsyncClient:
    def __init__(self, payload):
        self._payload = payload
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    async def get(self, url, params=None):
        self.calls.append((url, params))
        return FakeResponse(self._payload)


class MainConfigTest(unittest.TestCase):
    def test_security_and_external_url_defaults(self):
        self.assertNotEqual(main.SESSION_SECRET_KEY, "supersecretkey")
        self.assertTrue(len(main.SESSION_SECRET_KEY) >= 16)
        self.assertNotIn("*", main.CORS_ALLOW_ORIGINS)
        self.assertTrue(main.ORDERBOOK_SYNC_API_URL)

    def test_djkim_admin_check(self):
        class FakeRequest:
            def __init__(self, session):
                self.session = session

        self.assertTrue(main._is_djkim_admin(FakeRequest({"user_Id": "djkim", "user_Name": "홍길동"})))
        self.assertTrue(main._is_djkim_admin(FakeRequest({"user_Id": "other", "user_Name": "DJKIM"})))
        self.assertFalse(main._is_djkim_admin(FakeRequest({"user_Id": "tester1", "user_Name": "테스터1"})))


class MainImprovementsTest(unittest.IsolatedAsyncioTestCase):

    async def test_get_current_prices_and_single_coin_use_async_httpx(self):
        payload = [
            {"market": "KRW-BTC", "trade_price": 100000000},
            {"market": "KRW-ETH", "trade_price": 4000000},
            {"market": "KRW-NONE", "trade_price": None},
        ]
        client = FakeAsyncClient(payload)

        with patch.object(main.httpx, "AsyncClient", return_value=client):
            all_prices = await main.get_current_prices()
            btc_only = await main.get_current_price("KRW-BTC")

        self.assertEqual(
            all_prices,
            [
                {"market": "KRW-BTC", "trade_price": 100000000},
                {"market": "KRW-ETH", "trade_price": 4000000},
            ],
        )
        self.assertEqual(btc_only, [{"market": "KRW-BTC", "trade_price": 100000000}])
        self.assertEqual(len(client.calls), 2)

    async def test_sync_orderbook_get_skips_when_url_disabled(self):
        mock_client = AsyncMock()
        with patch.object(main, "ORDERBOOK_SYNC_API_URL", ""):
            result = await main.add_amt(100, 200, client=mock_client)

        self.assertIsNone(result)
        mock_client.get.assert_not_called()

    async def test_sync_orderbook_get_uses_configured_base_url(self):
        mock_client = AsyncMock()
        with patch.object(main, "ORDERBOOK_SYNC_API_URL", "https://sync.example.com"):
            await main.add_orderbook("20261206000000", 1, "KRW-BTC", 10, 20, 30, 50.0, client=mock_client)

        mock_client.get.assert_awaited_once_with(
            "https://sync.example.com/restaddorderbookamt/20261206000000/1/KRW-BTC/10/20/30/50.0"
        )

    async def test_background_cycle_runs_for_active_users_without_login_session(self):
        fake_setup = {"activeVer": 7, "activeYN": "Y"}
        with (
            patch.object(
                main.paper_store,
                "get_active_setups",
                new=AsyncMock(return_value=[(7, fake_setup)]),
            ),
            patch.object(
                main,
                "get_production_excluded_markets",
                new=AsyncMock(return_value=set()),
            ),
            patch.object(
                main,
                "process_paper_cycle",
                new=AsyncMock(return_value=[]),
            ) as mock_cycle,
        ):
            await main.run_mtpond_virtual_cycle()

        mock_cycle.assert_awaited_once()
        self.assertEqual(mock_cycle.await_args.args[1], 7)
        self.assertEqual(mock_cycle.await_args.args[2], fake_setup)

    async def test_get_pending_paper_sell_orders_returns_v9_and_v8_orders(self):
        wallet = [(0, 7, "BUY-KRW-BTC", 10000, 1.5, "KRW-BTC", 0, "", "paper-7", 1.5)]
        states_v9 = {
            "KRW-BTC": {
                "entry_ts": 1700000000,
                "last_buy_ts": 1700000100,
                "target_price": "10030",
            }
        }
        with (
            patch.object(main, "get_mtpond_db_setup", new=AsyncMock(return_value={"activeVer": 9})),
            patch.object(main.paper_store, "get_wallet", new=AsyncMock(return_value=wallet)),
            patch.object(main.paper_store, "get_strategy_states", new=AsyncMock(return_value=states_v9)),
        ):
            orders = await main.get_pending_paper_sell_orders(7)

        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["market"], "KRW-BTC")
        self.assertEqual(orders[0]["side"], "ask")
        self.assertEqual(orders[0]["price"], "10030.0")
        self.assertEqual(orders[0]["volume"], "1.5")
