import unittest

from production_setup import read_excluded_markets, read_mtpond_setup


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def mappings(self):
        return self

    def first(self):
        if isinstance(self.rows, list):
            return self.rows[0] if self.rows else None
        return self.rows

    def __iter__(self):
        if isinstance(self.rows, list):
            return iter(self.rows)
        return iter([self.rows] if self.rows is not None else [])


class FakeSession:
    def __init__(self, row):
        self.row = row
        self.statement = None
        self.parameters = None
        self.rows = []

    async def execute(self, statement, parameters):
        self.statement = str(statement)
        self.parameters = parameters
        if "FROM exCoinlist" in self.statement:
            return FakeResult(self.rows)
        return FakeResult(self.row)


class ProductionSetupTest(unittest.IsolatedAsyncioTestCase):
    async def test_reads_operational_settings_without_writing(self):
        source_row = {
            "activeVer": 8,
            "activeYN": "Y",
            "initAmt": 10000,
            "addAmt": 10000,
            "limitAmt": 100000,
            "maxCoincnt": 5,
            "stopYN": "Y",
        }
        session = FakeSession(source_row)

        setup = await read_mtpond_setup(session, 17)

        self.assertEqual(setup, source_row)
        self.assertIn("SELECT", session.statement.upper())
        self.assertEqual(
            session.parameters,
            {"user_no": 17, "excluded": "%XXX%"},
        )

    async def test_returns_none_when_no_operational_setting_exists(self):
        setup = await read_mtpond_setup(FakeSession(None), 17)

        self.assertIsNone(setup)

    async def test_reads_shared_and_user_excluded_markets(self):
        session = FakeSession(None)
        session.rows = [
            {"market": "KRW-BTC"},
            {"market": ""},
            {"market": "KRW-ETH"},
        ]

        markets = await read_excluded_markets(session, 17)

        self.assertEqual(markets, {"KRW-BTC", "KRW-ETH"})
        self.assertIn("userNo IN (0, :user_no)", session.statement)
        self.assertEqual(
            session.parameters,
            {"user_no": 17, "excluded": "%XXX%"},
        )


if __name__ == "__main__":
    unittest.main()
