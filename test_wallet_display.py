import json
import unittest
from unittest.mock import AsyncMock, patch

import main


def wallet_row(currency, balance):
    row = [0] * 10
    row[5] = currency
    row[9] = balance
    return tuple(row)


class WalletDisplayTest(unittest.TestCase):
    def test_balance_page_hides_assets_with_zero_rounded_valuation(self):
        wallet_rows = [
            wallet_row("KRW", 0),
            wallet_row("KRW-BTC", 0.00000001),
            wallet_row("KRW-NO-PRICE", 10),
            wallet_row("KRW-DUST", 0.49),
            wallet_row("KRW-ROUND-UP", 0.5),
        ]
        current_prices = {
            "KRW": 1.0,
            "KRW-BTC": 50000000.0,
            "KRW-NO-PRICE": 0.0,
            "KRW-DUST": 1.0,
            "KRW-ROUND-UP": 1.0,
        }

        self.assertEqual(
            [
                row[5]
                for row in main.visible_wallet_assets(wallet_rows, current_prices)
            ],
            ["KRW", "KRW-BTC", "KRW-ROUND-UP"],
        )


class FakeAsyncClientContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


class PaperAssetSnapshotTest(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_values_use_only_paper_wallet_and_current_prices(self):
        wallet = [
            wallet_row("KRW", 100000),
            wallet_row("KRW-BTC", 0.002),
            wallet_row("KRW-ETH", 1),
        ]
        with (
            patch.object(
                main.paper_store,
                "get_wallet_user_numbers",
                new=AsyncMock(return_value=[7]),
            ),
            patch.object(
                main.paper_store,
                "get_wallet",
                new=AsyncMock(return_value=wallet),
            ),
            patch.object(
                main.paper_store,
                "save_asset_snapshot",
                new=AsyncMock(),
            ) as save_snapshot,
            patch.object(
                main,
                "fetch_prices",
                new=AsyncMock(
                    return_value={
                        "KRW-BTC": 50000000,
                        "KRW-ETH": 2000000,
                    }
                ),
            ),
            patch.object(
                main.httpx,
                "AsyncClient",
                return_value=FakeAsyncClientContext(),
            ),
        ):
            await main.collect_paper_asset_snapshots()

        args = save_snapshot.await_args.args
        self.assertEqual(args[0], 7)
        self.assertEqual(args[2:], (2200000, 100000))

    async def test_snapshot_is_skipped_when_a_held_coin_has_no_price(self):
        wallet = [
            wallet_row("KRW", 100000),
            wallet_row("KRW-UNKNOWN", 1),
        ]
        with (
            patch.object(
                main.paper_store,
                "get_wallet_user_numbers",
                new=AsyncMock(return_value=[7]),
            ),
            patch.object(
                main.paper_store,
                "get_wallet",
                new=AsyncMock(return_value=wallet),
            ),
            patch.object(
                main.paper_store,
                "save_asset_snapshot",
                new=AsyncMock(),
            ) as save_snapshot,
            patch.object(
                main,
                "fetch_prices",
                new=AsyncMock(return_value={}),
            ),
            patch.object(
                main.httpx,
                "AsyncClient",
                return_value=FakeAsyncClientContext(),
            ),
        ):
            await main.collect_paper_asset_snapshots()

        save_snapshot.assert_not_awaited()

    async def test_history_api_returns_paper_data_and_rejects_other_users(self):
        snapshots = [
            {
                "capturedAt": "2026-01-01T10:00:00+09:00",
                "totalKrw": 2200000,
                "cashKrw": 100000,
            }
        ]
        with patch.object(
            main.paper_store,
            "get_asset_snapshots",
            new=AsyncMock(return_value=snapshots),
        ) as get_snapshots:
            response = await main.paper_balance_graph_data(7, 7)
            unauthorized = await main.paper_balance_graph_data(7, 8)

        payload = json.loads(response.body)
        self.assertEqual(payload["mode"], "PAPER")
        self.assertEqual(payload["intervalHours"], 1)
        self.assertEqual(payload["snapshots"], snapshots)
        self.assertEqual(unauthorized.status_code, 403)
        get_snapshots.assert_awaited_once_with(7, limit=168)


if __name__ == "__main__":
    unittest.main()
