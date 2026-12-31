import asyncio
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

            # Login page hides registration link and /register is disabled
            login_res = client.get("/")
            self.assertEqual(login_res.status_code, 200)
            self.assertNotIn("/register", login_res.text)

            reg_get = client.get("/register", follow_redirects=False)
            self.assertEqual(reg_get.status_code, 303)

            reg_post = client.post("/register", data={"uid": "intruder", "upw": "1234", "upw_confirm": "1234"})
            self.assertEqual(reg_post.status_code, 403)

            # Admin user creation validates passwordConfirm when password is supplied
            mismatch_res = client.post(
                "/api/admin/users",
                json={
                    "userId": "bot_beta",
                    "userName": "베타봇",
                    "password": "secret123",
                    "passwordConfirm": "wrong123",
                    "initialCapital": 1000000,
                    "activeVer": 9,
                },
            )
            self.assertEqual(mismatch_res.status_code, 400)

            match_res = client.post(
                "/api/admin/users",
                json={
                    "userId": "bot_beta",
                    "userName": "베타봇",
                    "password": "secret123",
                    "passwordConfirm": "secret123",
                    "initialCapital": 1000000,
                    "activeVer": 9,
                },
            )
            self.assertEqual(match_res.status_code, 201)

            # Login as bot_beta and test /userEdit password change
            login_ok = client.post(
                "/loginchk",
                data={"uid": "bot_beta", "upw": "secret123"},
                follow_redirects=False,
            )
            self.assertEqual(login_ok.status_code, 303)

            edit_page = client.get("/userEdit")
            self.assertEqual(edit_page.status_code, 200)
            self.assertIn("bot_beta", edit_page.text)

            bad_confirm = client.post(
                "/userEdit",
                data={
                    "current_password": "secret123",
                    "new_password": "newpass456",
                    "new_password_confirm": "diff456",
                },
            )
            self.assertEqual(bad_confirm.status_code, 400)

            bad_current = client.post(
                "/userEdit",
                data={
                    "current_password": "wrong_current",
                    "new_password": "newpass456",
                    "new_password_confirm": "newpass456",
                },
            )
            self.assertEqual(bad_current.status_code, 400)

            good_change = client.post(
                "/userEdit",
                data={
                    "current_password": "secret123",
                    "new_password": "newpass456",
                    "new_password_confirm": "newpass456",
                },
            )
            self.assertEqual(good_change.status_code, 200)
            self.assertIn("비밀번호가 성공적으로 변경되었습니다.", good_change.text)

            relogin_ok = client.post(
                "/loginchk",
                data={"uid": "bot_beta", "upw": "newpass456"},
                follow_redirects=False,
            )
            self.assertEqual(relogin_ok.status_code, 303)

            # Hide (soft-delete) bot_beta and verify it is excluded from overview & blocked from login
            beta_no = match_res.json()["user"]["userNo"]
            hide_res = client.post(f"/api/admin/users/{beta_no}/hide")
            self.assertEqual(hide_res.status_code, 200)
            self.assertTrue(hide_res.json()["isHidden"])

            ov_after_hide = client.get("/api/admin/overview").json()
            self.assertFalse(any(u["userNo"] == beta_no for u in ov_after_hide["users"]))
            self.assertTrue(any(u["userNo"] == beta_no for u in ov_after_hide["hiddenUsers"]))

            hidden_login = client.post(
                "/loginchk",
                data={"uid": "bot_beta", "upw": "newpass456"},
                follow_redirects=False,
            )
            self.assertEqual(hidden_login.status_code, 200)
            self.assertIn("비활성화(숨김)된 계정입니다.", hidden_login.text)

            # Hidden user detail is still accessible to admin
            hidden_detail = client.get(f"/api/admin/users/{beta_no}")
            self.assertEqual(hidden_detail.status_code, 200)
            self.assertTrue(hidden_detail.json()["user"]["isHidden"])

            # Restore bot_beta and verify it reappears & can log in again
            restore_res = client.post(f"/api/admin/users/{beta_no}/restore")
            self.assertEqual(restore_res.status_code, 200)
            self.assertFalse(restore_res.json()["isHidden"])

            ov_after_restore = client.get("/api/admin/overview").json()
            self.assertTrue(any(u["userNo"] == beta_no for u in ov_after_restore["users"]))

            restored_login = client.post(
                "/loginchk",
                data={"uid": "bot_beta", "upw": "newpass456"},
                follow_redirects=False,
            )
            self.assertEqual(restored_login.status_code, 303)

            # Record trades for beta_no, reset wallet, and verify previous session archive is saved
            self.assertTrue(
                self.store._execute_trade(beta_no, "KRW-BTC", 100000, 1.0, "BUY")
            )
            self.assertTrue(
                self.store._execute_trade(beta_no, "KRW-BTC", 101000, 1.0, "SELL")
            )
            reset_res = client.post(
                f"/api/admin/users/{beta_no}/reset",
                json={"initialCapital": 1500000},
            )
            self.assertEqual(reset_res.status_code, 200)

            archives_res = client.get(f"/api/admin/users/{beta_no}/archives")
            self.assertEqual(archives_res.status_code, 200)
            archives = archives_res.json()["archives"]
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0]["winCount"], 1)
            self.assertGreater(archives[0]["realizedProfitKrw"], 0)

            archive_id = archives[0]["archiveId"]
            archive_detail = client.get(f"/api/admin/users/{beta_no}/archives/{archive_id}")
            self.assertEqual(archive_detail.status_code, 200)
            detail_obj = archive_detail.json()["archive"]
            self.assertEqual(len(detail_obj["trades"]), 2)
            self.assertEqual(len(detail_obj["dailyTrades"]), 1)

            # Verify v12 is supported with default stagnantMaxBuyCount=3 and accepts custom value
            ov_v12 = client.get("/api/admin/overview").json()
            self.assertIn(12, ov_v12["supportedVersions"])
            self.assertEqual(ov_v12["defaultStrategyParams"]["12"]["stagnantMaxBuyCount"], 3)

            v12_setup_res = client.put(
                f"/api/admin/users/{uno2}/setup",
                json={
                    "activeVer": 12,
                    "strategyParams": {"stagnantMinutes": 45, "stagnantMaxBuyCount": 5},
                },
            )
            self.assertEqual(v12_setup_res.status_code, 200)
            v12_saved = v12_setup_res.json()["setup"]
            self.assertEqual(v12_saved["activeVer"], 12)
            self.assertEqual(v12_saved["strategyParams"]["stagnantMaxBuyCount"], 5)
