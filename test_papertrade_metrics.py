import unittest
from datetime import datetime

from papertrade_metrics import calculate_paper_metrics
from mtpond_virtual_adapter import build_mtpond_setup, resolve_engine_version


class PaperTradeMetricsTest(unittest.TestCase):
    def test_mtpond_engine_version_selection(self):
        self.assertEqual(resolve_engine_version({"tradeType": "8"}), 8)
        self.assertEqual(resolve_engine_version({"activeVer": "7"}), 7)
        self.assertEqual(resolve_engine_version({"activeVer": "9"}), 9)
        with self.assertRaises(ValueError):
            resolve_engine_version({"activeVer": "6"})
        with self.assertRaises(ValueError):
            resolve_engine_version({"activeVer": "99"})

    def test_mtpond_paper_setup(self):
        setup = build_mtpond_setup(1, [
            {"useYN": "Y", "stepAmt": 40000, "maxAmt": 40000, "tradeType": "8"},
        ])
        self.assertEqual(setup["activeVer"], 8)
        self.assertEqual(setup["activeYN"], "Y")
        self.assertFalse(setup["lcRate"] >= 0)

    def test_mtpond_real_fapi_setup_fields(self):
        setup = build_mtpond_setup(100001, [{
            "activeYN": "Y",
            "initAmt": 80000,
            "addAmt": 160000,
            "limitAmt": 400000,
            "maxCoincnt": 5,
            "lcRate": -4.5,
            "martinYN": "Y",
            "stopYN": "Y",
            "activeVer": 7,
        }])
        self.assertEqual(setup["activeVer"], 7)
        self.assertEqual(setup["initAmt"], 80000)
        self.assertEqual(setup["addAmt"], 160000)
        self.assertEqual(setup["limitAmt"], 400000)
        self.assertEqual(setup["maxCoincnt"], 5)
        self.assertEqual(setup["martinYN"], "Y")

    def test_profitable_round_trip(self):
        trades = [
            {
                "changeType": "BUY-KRW-BTC",
                "currency": "KRW-BTC",
                "unitPrice": 100,
                "inAmt": 1,
                "outAmt": 0,
                "remainAmt": 1,
                "regDate": datetime(2026, 1, 1),
            },
            {
                "changeType": "SELL-KRW-BTC",
                "currency": "KRW-BTC",
                "unitPrice": 120,
                "inAmt": 0,
                "outAmt": 1,
                "remainAmt": 0,
                "regDate": datetime(2026, 1, 2),
            },
        ]

        metrics = calculate_paper_metrics(trades, {"KRW-BTC": 120}, 1000)

        self.assertEqual(metrics["winCount"], 1)
        self.assertEqual(metrics["lossCount"], 0)
        self.assertEqual(metrics["realizedProfit"], 20)
        self.assertEqual(metrics["totalFee"], 0.11)

    def test_average_cost_and_unrealized_profit(self):
        trades = [
            {
                "changeType": "BUY-KRW-BTC",
                "currency": "KRW-BTC",
                "unitPrice": 100,
                "inAmt": 1,
                "outAmt": 0,
                "remainAmt": 1,
                "regDate": datetime(2026, 1, 1),
            },
            {
                "changeType": "BUY-KRW-BTC",
                "currency": "KRW-BTC",
                "unitPrice": 200,
                "inAmt": 1,
                "outAmt": 0,
                "remainAmt": 2,
                "regDate": datetime(2026, 1, 2),
            },
        ]

        metrics = calculate_paper_metrics(trades, {"KRW-BTC": 180}, 1000)

        holding = metrics["holdings"]["KRW-BTC"]
        self.assertEqual(holding["volume"], 2)
        self.assertEqual(holding["averageCost"], 150)
        self.assertEqual(metrics["unrealizedProfit"], 60)


if __name__ == "__main__":
    unittest.main()
