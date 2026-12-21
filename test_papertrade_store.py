import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from papertrade_store import PaperTradeStore


class PaperTradeStoreTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = PaperTradeStore(str(Path(self.temp_dir.name) / "paper.sqlite3"))
        await self.store.initialize()

    async def asyncTearDown(self):
        self.temp_dir.cleanup()

    async def test_saving_setup_seeds_an_isolated_virtual_wallet(self):
        setup = await self.store.save_setup(
            7,
            {
                "initAmt": 50000,
                "initialCapital": 1000000,
            },
        )

        wallet = await self.store.get_wallet(7)
        other_user_wallet = await self.store.get_wallet(8)

        self.assertEqual(setup["initAmt"], 50000)
        self.assertEqual(setup["initialCapital"], 1000000)
        self.assertEqual([(row[5], row[9]) for row in wallet], [("KRW", 1000000)])
        self.assertEqual(other_user_wallet, [])

    async def test_initial_capital_adjusts_seed_only_before_trading(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})

        await self.store.save_setup(7, {"initialCapital": 1500000})

        wallet = await self.store.get_wallet(7)
        self.assertEqual(wallet[0][9], 1500000)

    async def test_paper_trade_updates_balance_and_average_cost(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})

        self.assertTrue(await self.store.execute_trade(7, "KRW-BTC", 100, 10, "BUY"))
        self.assertTrue(await self.store.execute_trade(7, "KRW-BTC", 120, 5, "SELL"))

        wallet = await self.store.get_wallet(7)
        balances = {row[5]: row[9] for row in wallet}
        self.assertAlmostEqual(balances["KRW"], 999599.2)
        self.assertEqual(balances["KRW-BTC"], 5)
        self.assertEqual(await self.store.get_average_prices(7), {"KRW-BTC": 100})

    async def test_saving_settings_does_not_overwrite_a_traded_wallet(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})
        await self.store.execute_trade(7, "KRW-BTC", 100, 10, "BUY")

        await self.store.save_setup(7, {"initialCapital": 2000000})

        wallet = {row[5]: row[9] for row in await self.store.get_wallet(7)}
        self.assertAlmostEqual(wallet["KRW"], 998999.5)
        self.assertEqual(await self.store.get_initial_capital(7), 1000000)

    async def test_strategy_settings_are_isolated_per_user(self):
        setup_no = await self.store.insert_strategy_setup(7, "KRW-BTC", 50000)

        self.assertEqual(await self.store.get_strategy_setups(8), [])
        self.assertTrue(await self.store.update_strategy_setup(7, setup_no, "Y"))
        setups = await self.store.get_strategy_setups(7)
        self.assertEqual(setups[0]["coinName"], "KRW-BTC")
        self.assertEqual(setups[0]["useYN"], "Y")
        self.assertTrue(await self.store.delete_strategy_setup(7, setup_no))
        self.assertEqual(await self.store.get_strategy_setups(7), [])

    async def test_rejected_trade_does_not_change_virtual_wallet(self):
        await self.store.save_setup(7, {"initialCapital": 1000})
        before = await self.store.get_wallet(7)

        executed = await self.store.execute_trade(7, "KRW-BTC", 100, 20, "BUY")

        self.assertFalse(executed)
        self.assertEqual(await self.store.get_wallet(7), before)

    async def test_asset_snapshots_are_hourly_and_isolated_per_user(self):
        await self.store.save_setup(7, {"initialCapital": 1000})
        await self.store.save_setup(8, {"initialCapital": 2000})

        await self.store.save_asset_snapshot(
            7, datetime(2026, 1, 1, 10, 5), 1200, 1000
        )
        await self.store.save_asset_snapshot(
            7, datetime(2026, 1, 1, 10, 55), 1300, 1000
        )
        await self.store.save_asset_snapshot(
            7, datetime(2026, 1, 1, 11, 5), 1400, 900
        )

        snapshots = await self.store.get_asset_snapshots(
            7, reference_time=datetime(2026, 1, 1, 12, 0)
        )
        other_user_snapshots = await self.store.get_asset_snapshots(8)

        self.assertEqual(await self.store.get_wallet_user_numbers(), [7, 8])
        self.assertEqual(len(snapshots), 2)
        self.assertEqual(
            [snapshot["totalKrw"] for snapshot in snapshots],
            [1300, 1400],
        )
        self.assertEqual(snapshots[0]["capturedAt"], "2026-01-01T10:55:00")
        self.assertEqual(other_user_snapshots, [])

    async def test_reset_wallet_clears_asset_snapshots_and_strategy_state_for_user(self):
        await self.store.save_setup(7, {"initialCapital": 1000})
        await self.store.save_setup(8, {"initialCapital": 2000})
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 1, 10, 5), 1200, 1000)
        await self.store.save_asset_snapshot(8, datetime(2026, 1, 1, 10, 5), 2200, 2000)
        await self.store.save_strategy_state(7, 7, "KRW-BTC", {"buy_count": 1})
        await self.store.save_strategy_state(8, 7, "KRW-BTC", {"buy_count": 2})

        await self.store.reset_wallet(7, 500000)

        self.assertEqual(await self.store.get_asset_snapshots(7), [])
        self.assertEqual(len(await self.store.get_asset_snapshots(8)), 1)
        self.assertEqual(await self.store.get_strategy_states(7, 7), {})
        self.assertEqual(await self.store.get_strategy_states(8, 7), {"KRW-BTC": {"buy_count": 2}})
        self.assertEqual(await self.store.get_initial_capital(7), 500000)

    async def test_average_prices_preserve_sub_won_precision(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})
        await self.store.execute_trade(7, "KRW-SHIB", 0.01234, 1000000, "BUY")

        avg_prices = await self.store.get_average_prices(7)
        self.assertAlmostEqual(avg_prices["KRW-SHIB"], 0.01234, places=8)

    async def test_asset_snapshots_store_and_return_cost_krw(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})
        await self.store.save_asset_snapshot(
            7, datetime(2026, 1, 1, 10, 5), 1050000, 500000, cost_krw=1000000
        )

        snapshots = await self.store.get_asset_snapshots(7)
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["totalKrw"], 1050000)
        self.assertEqual(snapshots[0]["costKrw"], 1000000)

    async def test_asset_snapshots_keep_recent_two_days_hourly_and_older_daily(self):
        await self.store.save_setup(7, {"initialCapital": 1000000})
        # Day 1 (older than 2 days): multiple hourly snapshots -> collapsed to 1 daily snapshot (latest of day)
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 1, 10, 0), 1010000, 500000, cost_krw=1000000)
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 1, 22, 0), 1030000, 500000, cost_krw=1000000)
        # Day 2 (older than 2 days): multiple hourly snapshots -> collapsed to 1 daily snapshot
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 2, 9, 0), 1040000, 500000, cost_krw=1000000)
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 2, 18, 0), 1060000, 500000, cost_krw=1000000)
        # Recent 2 days (within 48h of latest 2026-01-05 12:00): kept hourly
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 4, 15, 0), 1070000, 500000, cost_krw=1000000)
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 5, 11, 0), 1080000, 500000, cost_krw=1000000)
        await self.store.save_asset_snapshot(7, datetime(2026, 1, 5, 12, 0), 1090000, 500000, cost_krw=1000000)

        snapshots = await self.store.get_asset_snapshots(
            7, reference_time=datetime(2026, 1, 5, 12, 0)
        )
        self.assertEqual(len(snapshots), 5)
        self.assertEqual([s["granularity"] for s in snapshots], ["daily", "daily", "hourly", "hourly", "hourly"])
        self.assertEqual([s["totalKrw"] for s in snapshots], [1030000, 1060000, 1070000, 1080000, 1090000])

    async def test_create_and_authenticate_paper_users(self):
        user1 = await self.store.create_user("tester1", "pass1234", user_name="테스터1", initial_capital=1000000, active_ver=9)
        user2 = await self.store.create_user("tester2", "pass5678")

        self.assertGreaterEqual(user1["userNo"], 900001)
        self.assertEqual(user2["userNo"], user1["userNo"] + 1)
        self.assertIsNotNone(await self.store.authenticate_user("tester1", "pass1234"))
        self.assertIsNone(await self.store.authenticate_user("tester1", "wrong"))

        with self.assertRaises(ValueError):
            await self.store.create_user("tester1", "pass1234")

        users = await self.store.list_users()
        self.assertEqual([u["userId"] for u in users], ["tester1", "tester2"])
        self.assertNotIn("password_hash", users[0])

    async def test_kst_migration_shifts_existing_utc_rows_once(self):
        import sqlite3
        db_path = Path(self.temp_dir.name) / "legacy_utc.sqlite3"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE paper_wallet_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_no INTEGER NOT NULL,
                change_type TEXT NOT NULL,
                currency TEXT NOT NULL,
                unit_price REAL NOT NULL,
                in_amt REAL NOT NULL DEFAULT 0,
                out_amt REAL NOT NULL DEFAULT 0,
                remain_amt REAL NOT NULL,
                reg_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "INSERT INTO paper_wallet_ledger (user_no, change_type, currency, unit_price, in_amt, remain_amt, reg_date) "
            "VALUES (7, 'BUY-KRW-BTC', 'KRW-BTC', 100, 1, 1, '2026-12-21 14:30:00')"
        )
        conn.commit()
        conn.close()

        migrated_store = PaperTradeStore(str(db_path))
        await migrated_store.initialize()
        await migrated_store.initialize()  # idempotent: must not shift twice

        ledger = await migrated_store.get_ledger(7)
        self.assertEqual(ledger[0]["regDate"], "2026-12-21 23:30:00")


if __name__ == "__main__":
    unittest.main()
