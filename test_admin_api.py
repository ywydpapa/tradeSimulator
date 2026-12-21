import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
from papertrade_store import PaperTradeStore


class AdminApiTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_admin.sqlite3"
        self.store = PaperTradeStore(str(self.db_path))
        self.store._initialize()

        # Seed user #1 (settings-only user, e.g. from trUser)
        self.store._save_setup(
            1,
            {
                "activeYN": "Y",
                "activeVer": 9,
                "initialCapital": 1000000.0,
                "initAmt": 20000.0,
                "addAmt": 50000.0,
                "limitAmt": 140000.0,
                "maxCoincnt": 7,
            },
        )
        self.store._execute_trade(1, "KRW-BTC", 100000000.0, 0.002, "BUY")
        self.store._execute_trade(1, "KRW-BTC", 101000000.0, 0.001, "SELL")
        now = datetime.now().astimezone()
        self.store._save_asset_snapshot(1, now - timedelta(hours=2), 1000000.0, 1000000.0, 1000000.0)
        self.store._save_asset_snapshot(1, now - timedelta(hours=1), 1005000.0, 899000.0, 1000000.0)

        # Seed paper user via create_user
        self.created_user = self.store._create_user(
            user_id="tester",
            password="password123",
            user_name="테스터",
            initial_capital=2000000.0,
            active_ver=7,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_admin_overview_and_user_detail_without_login(self):
        fake_prices = [
            {"market": "KRW-BTC", "trade_price": 102000000.0},
        ]
        with (
            patch.object(main, "paper_store", self.store),
            patch.object(main, "get_current_prices", new=AsyncMock(return_value=fake_prices)),
            patch.object(main, "_enrich_admin_user_names", new=AsyncMock()),
        ):
            client = TestClient(main.app)
            overview_res = client.get("/api/admin/overview")
            self.assertEqual(overview_res.status_code, 200)
            overview = overview_res.json()
            self.assertTrue(overview["success"])
            self.assertEqual(overview["totals"]["userCount"], 2)
            self.assertEqual(overview["totals"]["activeCount"], 1)
            self.assertEqual(overview["totals"]["stoppedCount"], 1)

            detail_res = client.get("/api/admin/users/1")
            self.assertEqual(detail_res.status_code, 200)
            detail = detail_res.json()["user"]
            self.assertEqual(detail["userNo"], 1)
            self.assertEqual(detail["setup"]["activeVer"], 9)
            self.assertEqual(len(detail["snapshots"]), 2)
            self.assertGreaterEqual(len(detail["dailyTrades"]), 1)
            holdings_markets = [h["currency"] for h in detail["holdings"]]
            self.assertIn("KRW", holdings_markets)
            self.assertIn("KRW-BTC", holdings_markets)

    def test_admin_toggle_status_and_save_setup_without_login(self):
        with (
            patch.object(main, "paper_store", self.store),
            patch.object(main, "_enrich_admin_user_names", new=AsyncMock()),
        ):
            client = TestClient(main.app)

            # Stop user 1
            status_res = client.post(
                "/api/admin/users/1/status",
                json={"activeYN": "N", "martinYN": "Y"},
            )
            self.assertEqual(status_res.status_code, 200)
            self.assertEqual(status_res.json()["setup"]["activeYN"], "N")
            self.assertEqual(status_res.json()["setup"]["martinYN"], "Y")

            # Update user 1 setup
            uno2 = self.created_user["userNo"]
            setup_res = client.put(
                f"/api/admin/users/{uno2}/setup",
                json={
                    "activeYN": "Y",
                    "activeVer": 8,
                    "initialCapital": 3000000,
                    "maxCoincnt": 6,
                    "limitAmt": 500000,
                    "initAmt": 100000,
                    "addAmt": 200000,
                    "minMargin": 0.4,
                    "lcRate": -3.5,
                    "martinYN": "Y",
                    "stopYN": "Y",
                    "stopAutoYN": "N",
                    "strategyParams": {
                        "tp1Pct": 0.3,
                        "tp2Pct": 0.6,
                        "tpSplitCount": 2,
                        "maxAddBuys": 3,
                        "waterStepPct": -1.2,
                        "rescueEnabled": "Y",
                        "rescueProfitPct": 0.25,
                        "reserveRatioPct": 25,
                        "pyramidingPct": 0.5,
                    },
                },
            )
            self.assertEqual(setup_res.status_code, 200)
            saved = setup_res.json()["setup"]
            self.assertEqual(saved["activeYN"], "Y")
            self.assertEqual(saved["activeVer"], 8)
            self.assertEqual(saved["maxCoincnt"], 6)
            self.assertEqual(saved["strategyParams"]["tp1Pct"], 0.3)
            self.assertEqual(saved["strategyParams"]["rescueEnabled"], "Y")

            # Create user via admin endpoint
            create_res = client.post(
                "/api/admin/users",
                json={
                    "userId": "bot_alpha",
                    "userName": "알파봇",
                    "initialCapital": 1500000,
                    "activeVer": 9,
                },
            )
            self.assertEqual(create_res.status_code, 201)
            self.assertEqual(create_res.json()["user"]["userName"], "알파봇")
