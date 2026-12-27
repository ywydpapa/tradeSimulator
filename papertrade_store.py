import asyncio
import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from papertrade_metrics import calculate_daily_trade_summary, calculate_paper_metrics


KST = timezone(timedelta(hours=9))


def _kst_now_str() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


SETTING_COLUMNS = {
    "activeYN": "active_yn",
    "initAmt": "init_amt",
    "addAmt": "add_amt",
    "limitAmt": "limit_amt",
    "minMargin": "min_margin",
    "lcRate": "lc_rate",
    "maxCoincnt": "max_coin_count",
    "martinYN": "martin_yn",
    "stopYN": "stop_yn",
    "stopAutoYN": "stop_auto_yn",
    "activeVer": "active_version",
    "initialCapital": "initial_capital",
    "strategyParams": "strategy_params_json",
}

DEFAULT_SETUP = {
    "activeYN": "N",
    "initAmt": 80000.0,
    "addAmt": 160000.0,
    "limitAmt": 400000.0,
    "minMargin": 0.5,
    "lcRate": -4.5,
    "maxCoincnt": 5,
    "martinYN": "N",
    "stopYN": "Y",
    "stopAutoYN": "N",
    "activeVer": 7,
    "initialCapital": 2000000.0,
    "strategyParams": {},
}


class PaperTradeStore:
    def __init__(self, path: Optional[str] = None):
        configured_path = path or os.getenv("PAPER_DB_PATH")
        if configured_path:
            db_path = Path(configured_path)
            self.path = db_path if db_path.is_absolute() else Path(__file__).resolve().parent / db_path
        else:
            self.path = Path(__file__).resolve().parent / "data" / "papertrade.sqlite3"

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_settings (
                    user_no INTEGER PRIMARY KEY,
                    active_yn TEXT NOT NULL DEFAULT 'N',
                    init_amt REAL NOT NULL DEFAULT 80000,
                    add_amt REAL NOT NULL DEFAULT 160000,
                    limit_amt REAL NOT NULL DEFAULT 400000,
                    min_margin REAL NOT NULL DEFAULT 0.5,
                    lc_rate REAL NOT NULL DEFAULT -4.5,
                    max_coin_count INTEGER NOT NULL DEFAULT 5,
                    martin_yn TEXT NOT NULL DEFAULT 'N',
                    stop_yn TEXT NOT NULL DEFAULT 'Y',
                    stop_auto_yn TEXT NOT NULL DEFAULT 'N',
                    active_version INTEGER NOT NULL DEFAULT 6,
                    initial_capital REAL NOT NULL DEFAULT 2000000,
                    strategy_params_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            settings_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(paper_settings)").fetchall()
            }
            if "strategy_params_json" not in settings_columns:
                connection.execute(
                    "ALTER TABLE paper_settings ADD COLUMN strategy_params_json TEXT NOT NULL DEFAULT '{}'"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_wallet_ledger (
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
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_strategy_setups (
                    setup_no INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_no INTEGER NOT NULL,
                    coin_name TEXT NOT NULL,
                    step_amt REAL NOT NULL,
                    trade_type TEXT NOT NULL DEFAULT '',
                    max_amt REAL NOT NULL,
                    use_yn TEXT NOT NULL DEFAULT 'N'
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_strategy_state (
                    user_no INTEGER NOT NULL,
                    engine_version INTEGER NOT NULL,
                    market TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_no, engine_version, market)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_asset_snapshots (
                    user_no INTEGER NOT NULL,
                    hour_bucket TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    total_krw REAL NOT NULL,
                    cash_krw REAL NOT NULL,
                    cost_krw REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_no, hour_bucket)
                )
                """
            )
            snapshot_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(paper_asset_snapshots)").fetchall()
            }
            if "cost_krw" not in snapshot_columns:
                connection.execute(
                    "ALTER TABLE paper_asset_snapshots ADD COLUMN cost_krw REAL NOT NULL DEFAULT 0"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_users (
                    user_no INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL UNIQUE,
                    user_name TEXT NOT NULL,
                    user_role TEXT NOT NULL DEFAULT 'PAPER',
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            seq_row = connection.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'paper_users'"
            ).fetchone()
            if seq_row is None:
                connection.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('paper_users', 900000)"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_hidden_users (
                    user_no INTEGER PRIMARY KEY,
                    hidden_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_trade_archives (
                    archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_no INTEGER NOT NULL,
                    started_at TEXT,
                    ended_at TEXT NOT NULL,
                    initial_capital REAL NOT NULL DEFAULT 0,
                    final_equity_krw REAL NOT NULL DEFAULT 0,
                    realized_profit_krw REAL NOT NULL DEFAULT 0,
                    trade_count INTEGER NOT NULL DEFAULT 0,
                    win_count INTEGER NOT NULL DEFAULT 0,
                    loss_count INTEGER NOT NULL DEFAULT 0,
                    active_version INTEGER NOT NULL DEFAULT 9,
                    setup_json TEXT NOT NULL DEFAULT '{}',
                    ledger_json TEXT NOT NULL DEFAULT '[]',
                    snapshots_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS ix_paper_trade_archives_user "
                "ON paper_trade_archives (user_no, archive_id DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS ix_paper_wallet_user_currency "
                "ON paper_wallet_ledger (user_no, currency, id)"
            )
            user_version = connection.execute("PRAGMA user_version").fetchone()[0]
            if user_version < 1:
                connection.execute(
                    "UPDATE paper_wallet_ledger SET reg_date = datetime(reg_date, '+9 hours') "
                    "WHERE reg_date IS NOT NULL AND length(reg_date) = 19"
                )
                connection.execute(
                    "UPDATE paper_settings SET updated_at = datetime(updated_at, '+9 hours') "
                    "WHERE updated_at IS NOT NULL AND length(updated_at) = 19"
                )
                connection.execute(
                    "UPDATE paper_users SET created_at = datetime(created_at, '+9 hours') "
                    "WHERE created_at IS NOT NULL AND length(created_at) = 19"
                )
                connection.execute("PRAGMA user_version = 1")

    async def initialize(self):
        await asyncio.to_thread(self._initialize)

    @staticmethod
    def _setup_dict(row):
        if row is None:
            return None
        raw_params = row["strategy_params_json"] if "strategy_params_json" in row.keys() else "{}"
        try:
            strategy_params = json.loads(raw_params or "{}")
            if not isinstance(strategy_params, dict):
                strategy_params = {}
        except (TypeError, ValueError):
            strategy_params = {}
        return {
            "activeYN": row["active_yn"],
            "initAmt": row["init_amt"],
            "addAmt": row["add_amt"],
            "limitAmt": row["limit_amt"],
            "minMargin": row["min_margin"],
            "lcRate": row["lc_rate"],
            "maxCoincnt": row["max_coin_count"],
            "martinYN": row["martin_yn"],
            "stopYN": row["stop_yn"],
            "stopAutoYN": row["stop_auto_yn"],
            "activeVer": row["active_version"],
            "initialCapital": row["initial_capital"],
            "strategyParams": strategy_params,
        }

    def _get_setup(self, user_no):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM paper_settings WHERE user_no = ?",
                (user_no,),
            ).fetchone()
            return self._setup_dict(row)

    async def get_setup(self, user_no):
        return await asyncio.to_thread(self._get_setup, user_no)

    def _save_setup(self, user_no, setup):
        normalized = dict(DEFAULT_SETUP)
        normalized.update(setup)
        if not isinstance(normalized.get("strategyParams"), str):
            normalized["strategyParams"] = json.dumps(
                normalized.get("strategyParams") or {},
                allow_nan=False,
            )
        columns = ", ".join(SETTING_COLUMNS.values())
        placeholders = ", ".join("?" for _ in SETTING_COLUMNS)
        values = [normalized[key] for key in SETTING_COLUMNS]
        with self._connection() as connection:
            connection.execute(
                f"INSERT INTO paper_settings (user_no, {columns}) "
                f"VALUES (?, {placeholders}) "
                f"ON CONFLICT(user_no) DO UPDATE SET "
                + ", ".join(f"{column}=excluded.{column}" for column in SETTING_COLUMNS.values())
                + ", updated_at=CURRENT_TIMESTAMP",
                [user_no, *values],
            )
            wallet_rows = connection.execute(
                "SELECT id, change_type, currency FROM paper_wallet_ledger "
                "WHERE user_no = ? ORDER BY id",
                (user_no,),
            ).fetchall()
            if not wallet_rows:
                initial_capital = float(normalized["initialCapital"])
                connection.execute(
                    """
                    INSERT INTO paper_wallet_ledger
                        (user_no, change_type, currency, unit_price, in_amt, remain_amt, reg_date)
                    VALUES (?, 'INITAMT', 'KRW', 1, ?, ?, ?)
                    """,
                    (user_no, initial_capital, initial_capital, _kst_now_str()),
                )
            elif len(wallet_rows) == 1 and wallet_rows[0]["change_type"] == "INITAMT":
                initial_capital = float(normalized["initialCapital"])
                connection.execute(
                    """
                    UPDATE paper_wallet_ledger SET in_amt = ?, remain_amt = ?
                    WHERE id = ?
                    """,
                    (initial_capital, initial_capital, wallet_rows[0]["id"]),
                )
            row = connection.execute(
                "SELECT * FROM paper_settings WHERE user_no = ?",
                (user_no,),
            ).fetchone()
            return self._setup_dict(row)

    async def save_setup(self, user_no, setup):
        return await asyncio.to_thread(self._save_setup, user_no, setup)

    def _update_setting(self, user_no, field, value):
        column = SETTING_COLUMNS.get(field)
        if column is None:
            raise ValueError(f"Unsupported paper setting: {field}")
        if field == "strategyParams" and not isinstance(value, str):
            value = json.dumps(value or {}, allow_nan=False)
        with self._connection() as connection:
            cursor = connection.execute(
                f"UPDATE paper_settings SET {column} = ?, updated_at=CURRENT_TIMESTAMP WHERE user_no = ?",
                (value, user_no),
            )
            if cursor.rowcount == 0:
                return None
            row = connection.execute(
                "SELECT * FROM paper_settings WHERE user_no = ?",
                (user_no,),
            ).fetchone()
            return self._setup_dict(row)

    async def update_setting(self, user_no, field, value):
        return await asyncio.to_thread(self._update_setting, user_no, field, value)

    def _get_active_setups(self):
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM paper_settings WHERE active_yn = 'Y' ORDER BY user_no"
            ).fetchall()
            return [(row["user_no"], self._setup_dict(row)) for row in rows]

    async def get_active_setups(self):
        return await asyncio.to_thread(self._get_active_setups)

    def _get_strategy_setups(self, user_no):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT setup_no, coin_name, step_amt, trade_type, max_amt, use_yn
                FROM paper_strategy_setups
                WHERE user_no = ?
                ORDER BY setup_no
                """,
                (user_no,),
            ).fetchall()
            return [
                {
                    "setupNo": row["setup_no"],
                    "coinName": row["coin_name"],
                    "stepAmt": row["step_amt"],
                    "tradeType": row["trade_type"],
                    "maxAmt": row["max_amt"],
                    "useYN": row["use_yn"],
                }
                for row in rows
            ]

    async def get_strategy_setups(self, user_no):
        return await asyncio.to_thread(self._get_strategy_setups, user_no)

    def _get_strategy_states(self, user_no, engine_version):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT market, state_json
                FROM paper_strategy_state
                WHERE user_no = ? AND engine_version = ?
                """,
                (user_no, engine_version),
            ).fetchall()
            return {row["market"]: json.loads(row["state_json"]) for row in rows}

    async def get_strategy_states(self, user_no, engine_version):
        return await asyncio.to_thread(
            self._get_strategy_states,
            user_no,
            engine_version,
        )

    def _save_strategy_state(self, user_no, engine_version, market, state):
        state_json = json.dumps(state, allow_nan=False, default=str)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO paper_strategy_state
                    (user_no, engine_version, market, state_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_no, engine_version, market) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_no, engine_version, market, state_json),
            )

    async def save_strategy_state(self, user_no, engine_version, market, state):
        await asyncio.to_thread(
            self._save_strategy_state,
            user_no,
            engine_version,
            market,
            state,
        )

    def _delete_strategy_state(self, user_no, engine_version, market):
        with self._connection() as connection:
            connection.execute(
                """
                DELETE FROM paper_strategy_state
                WHERE user_no = ? AND engine_version = ? AND market = ?
                """,
                (user_no, engine_version, market),
            )

    async def delete_strategy_state(self, user_no, engine_version, market):
        await asyncio.to_thread(
            self._delete_strategy_state,
            user_no,
            engine_version,
            market,
        )

    def _update_strategy_setup(self, user_no, setup_no, use_yn):
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE paper_strategy_setups SET use_yn = ?
                WHERE user_no = ? AND setup_no = ?
                """,
                (use_yn, user_no, setup_no),
            )
            return cursor.rowcount > 0

    async def update_strategy_setup(self, user_no, setup_no, use_yn):
        return await asyncio.to_thread(
            self._update_strategy_setup, user_no, setup_no, use_yn
        )

    def _delete_strategy_setup(self, user_no, setup_no):
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM paper_strategy_setups WHERE user_no = ? AND setup_no = ?",
                (user_no, setup_no),
            )
            return cursor.rowcount > 0

    async def delete_strategy_setup(self, user_no, setup_no):
        return await asyncio.to_thread(self._delete_strategy_setup, user_no, setup_no)

    def _insert_strategy_setup(self, user_no, coin_name, amount):
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO paper_strategy_setups (user_no, coin_name, step_amt, max_amt)
                VALUES (?, ?, ?, ?)
                """,
                (user_no, coin_name, amount, amount),
            )
            return cursor.lastrowid

    async def insert_strategy_setup(self, user_no, coin_name, amount):
        if (
            not isinstance(coin_name, str)
            or not coin_name.startswith("KRW-")
            or not math.isfinite(amount)
            or amount <= 0
        ):
            raise ValueError("A valid market and positive amount are required")
        return await asyncio.to_thread(
            self._insert_strategy_setup, user_no, coin_name, amount
        )

    @staticmethod
    def _latest_balances(connection, user_no):
        rows = connection.execute(
            """
            SELECT ledger.*
            FROM paper_wallet_ledger AS ledger
            JOIN (
                SELECT currency, MAX(id) AS latest_id
                FROM paper_wallet_ledger
                WHERE user_no = ?
                GROUP BY currency
            ) AS latest ON latest.latest_id = ledger.id
            WHERE ledger.user_no = ?
            ORDER BY ledger.currency
            """,
            (user_no, user_no),
        ).fetchall()
        return rows

    def _get_wallet(self, user_no):
        with self._connection() as connection:
            rows = self._latest_balances(connection, user_no)
            return [
                (
                    row["id"],
                    user_no,
                    row["change_type"],
                    row["unit_price"],
                    row["in_amt"],
                    row["currency"],
                    row["out_amt"],
                    row["reg_date"],
                    f"paper-{user_no}",
                    row["remain_amt"],
                )
                for row in rows
            ]

    async def get_wallet(self, user_no):
        return await asyncio.to_thread(self._get_wallet, user_no)

    def _get_wallet_user_numbers(self):
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT user_no FROM paper_settings ORDER BY user_no"
            ).fetchall()
            return [row["user_no"] for row in rows]

    async def get_wallet_user_numbers(self):
        return await asyncio.to_thread(self._get_wallet_user_numbers)

    def _save_asset_snapshot(
        self,
        user_no,
        captured_at,
        total_krw,
        cash_krw,
        cost_krw=None,
    ):
        effective_cost_krw = total_krw if cost_krw is None else cost_krw
        timezone_aware_time = (
            captured_at.astimezone()
            if captured_at.tzinfo is not None
            else captured_at
        )
        hour_bucket = timezone_aware_time.replace(
            minute=0,
            second=0,
            microsecond=0,
        ).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO paper_asset_snapshots
                    (user_no, hour_bucket, captured_at, total_krw, cash_krw, cost_krw)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_no, hour_bucket) DO UPDATE SET
                    captured_at = excluded.captured_at,
                    total_krw = excluded.total_krw,
                    cash_krw = excluded.cash_krw,
                    cost_krw = excluded.cost_krw
                """,
                (
                    user_no,
                    hour_bucket,
                    timezone_aware_time.isoformat(timespec="seconds"),
                    total_krw,
                    cash_krw,
                    effective_cost_krw,
                ),
            )

    async def save_asset_snapshot(
        self,
        user_no,
        captured_at: datetime,
        total_krw: float,
        cash_krw: float,
        cost_krw: Optional[float] = None,
    ):
        if (
            not isinstance(captured_at, datetime)
            or not math.isfinite(total_krw)
            or not math.isfinite(cash_krw)
            or total_krw < 0
            or cash_krw < 0
            or (cost_krw is not None and (not math.isfinite(cost_krw) or cost_krw < 0))
        ):
            raise ValueError("A valid timestamp and non-negative finite asset values are required")
        await asyncio.to_thread(
            self._save_asset_snapshot,
            user_no,
            captured_at,
            total_krw,
            cash_krw,
            cost_krw,
        )

    def _get_asset_snapshots(self, user_no, limit, reference_time=None):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT captured_at, total_krw, cash_krw, cost_krw
                FROM paper_asset_snapshots
                WHERE user_no = ?
                ORDER BY hour_bucket ASC
                """,
                (user_no,),
            ).fetchall()

        if not rows:
            return []

        parsed = []
        for row in rows:
            dt = datetime.fromisoformat(row["captured_at"])
            parsed.append((dt, row))

        now_dt = (reference_time or datetime.now()).replace(tzinfo=None)
        cutoff_cmp = now_dt - timedelta(days=2)

        daily_by_date = {}
        hourly_items = []
        for dt, row in parsed:
            item = {
                "capturedAt": row["captured_at"],
                "totalKrw": row["total_krw"],
                "cashKrw": row["cash_krw"],
                "costKrw": row["cost_krw"],
            }
            dt_cmp = dt.replace(tzinfo=None)
            if dt_cmp < cutoff_cmp:
                item["granularity"] = "daily"
                daily_by_date[dt_cmp.date().isoformat()] = item
            else:
                item["granularity"] = "hourly"
                hourly_items.append(item)

        combined = list(daily_by_date.values()) + hourly_items
        return combined[-limit:]

    async def get_asset_snapshots(
        self,
        user_no,
        limit=168,
        reference_time: Optional[datetime] = None,
    ):
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("Snapshot limit must be between 1 and 500")
        return await asyncio.to_thread(
            self._get_asset_snapshots,
            user_no,
            limit,
            reference_time,
        )

    def _execute_trade(self, user_no, currency, price, volume, trade_type):
        if (
            trade_type not in {"BUY", "SELL", "CUT"}
            or not isinstance(currency, str)
            or not currency.startswith("KRW-")
            or not math.isfinite(price)
            or not math.isfinite(volume)
            or price <= 0
            or volume <= 0
        ):
            return False

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            latest = {
                row["currency"]: row["remain_amt"]
                for row in self._latest_balances(connection, user_no)
            }
            krw_balance = float(latest.get("KRW", 0) or 0)
            coin_balance = float(latest.get(currency, 0) or 0)
            gross = price * volume
            fee = gross * 0.0005
            if trade_type == "BUY":
                total_cost = gross + fee
                if krw_balance < total_cost:
                    return False
                new_krw = krw_balance - total_cost
                new_coin = coin_balance + volume
                krw_in, krw_out = 0, total_cost
                coin_in, coin_out = volume, 0
            else:
                if coin_balance < volume:
                    return False
                net_proceeds = gross - fee
                new_krw = krw_balance + net_proceeds
                new_coin = coin_balance - volume
                krw_in, krw_out = net_proceeds, 0
                coin_in, coin_out = 0, volume

            now_kst = _kst_now_str()
            connection.executemany(
                """
                INSERT INTO paper_wallet_ledger
                    (user_no, change_type, currency, unit_price, in_amt, out_amt, remain_amt, reg_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (user_no, f"{trade_type}-{currency}", "KRW", 1, krw_in, krw_out, new_krw, now_kst),
                    (user_no, f"{trade_type}-{currency}", currency, price, coin_in, coin_out, new_coin, now_kst),
                ],
            )
            return True

    async def execute_trade(self, user_no, currency, price, volume, trade_type):
        return await asyncio.to_thread(
            self._execute_trade,
            user_no,
            currency,
            float(price),
            float(volume),
            trade_type,
        )

    def _get_ledger(self, user_no, currency=None):
        with self._connection() as connection:
            if currency is None:
                rows = connection.execute(
                    "SELECT * FROM paper_wallet_ledger WHERE user_no = ? ORDER BY id",
                    (user_no,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM paper_wallet_ledger WHERE user_no = ? AND currency = ? ORDER BY id",
                    (user_no, currency),
                ).fetchall()
            return [
                {
                    "changeType": row["change_type"],
                    "currency": row["currency"],
                    "unitPrice": row["unit_price"],
                    "inAmt": row["in_amt"],
                    "outAmt": row["out_amt"],
                    "remainAmt": row["remain_amt"],
                    "regDate": row["reg_date"],
                }
                for row in rows
            ]

    async def get_ledger(self, user_no, currency=None):
        return await asyncio.to_thread(self._get_ledger, user_no, currency)

    def _get_initial_capital(self, user_no):
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT in_amt FROM paper_wallet_ledger
                WHERE user_no = ? AND currency = 'KRW' AND change_type = 'INITAMT'
                ORDER BY id LIMIT 1
                """,
                (user_no,),
            ).fetchone()
            return float(row["in_amt"]) if row else None

    async def get_initial_capital(self, user_no):
        return await asyncio.to_thread(self._get_initial_capital, user_no)

    def _get_average_prices(self, user_no):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM paper_wallet_ledger
                WHERE user_no = ? AND currency != 'KRW'
                ORDER BY id
                """,
                (user_no,),
            ).fetchall()
        holdings = {}
        for row in rows:
            currency = row["currency"]
            state = holdings.setdefault(currency, {"volume": 0.0, "cost": 0.0})
            change_type = row["change_type"].split("-", 1)[0]
            if change_type == "BUY":
                quantity = float(row["in_amt"] or 0)
                state["volume"] += quantity
                state["cost"] += quantity * float(row["unit_price"] or 0)
            elif change_type in {"SELL", "CUT"}:
                quantity = min(float(row["out_amt"] or 0), state["volume"])
                if state["volume"]:
                    state["cost"] -= quantity * state["cost"] / state["volume"]
                    state["volume"] -= quantity
        return {
            currency: round(state["cost"] / state["volume"], 8)
            for currency, state in holdings.items()
            if state["volume"] > 1e-12
        }

    async def get_average_prices(self, user_no):
        return await asyncio.to_thread(self._get_average_prices, user_no)

    @staticmethod
    def _ledger_row_to_trade_dict(row):
        return {
            "tradeNo": row["id"],
            "userNo": row["user_no"],
            "changeType": row["change_type"],
            "currency": row["currency"],
            "unitPrice": float(row["unit_price"] or 0),
            "inAmt": float(row["in_amt"] or 0),
            "outAmt": float(row["out_amt"] or 0),
            "remainAmt": float(row["remain_amt"] or 0),
            "feeAmt": float(row["fee_amt"] or 0) if "fee_amt" in row.keys() else 0.0,
            "regDate": row["reg_date"],
        }

    def _reset_wallet(self, user_no, initial_capital):
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now_kst = _kst_now_str()
            ledger_rows = connection.execute(
                "SELECT * FROM paper_wallet_ledger WHERE user_no = ? ORDER BY id",
                (user_no,),
            ).fetchall()
            has_trades = any(
                str(r["change_type"] or "").split("-", 1)[0] in ("BUY", "SELL")
                for r in ledger_rows
            )
            if has_trades:
                snapshot_rows = connection.execute(
                    """
                    SELECT captured_at, total_krw, cash_krw, cost_krw
                    FROM paper_asset_snapshots
                    WHERE user_no = ?
                    ORDER BY captured_at
                    """,
                    (user_no,),
                ).fetchall()
                settings_row = connection.execute(
                    "SELECT * FROM paper_settings WHERE user_no = ?",
                    (user_no,),
                ).fetchone()
                setup_dict = self._setup_dict(settings_row) or dict(DEFAULT_SETUP)
                prev_initial = float(setup_dict.get("initialCapital") or 0)
                if prev_initial <= 0:
                    prev_initial = sum(
                        float(r["in_amt"] or 0)
                        for r in ledger_rows
                        if r["change_type"] == "INITAMT" and r["currency"] == "KRW"
                    )
                trades_list = [self._ledger_row_to_trade_dict(r) for r in ledger_rows]
                metrics = calculate_paper_metrics(trades_list, {}, prev_initial)
                realized_profit = float(metrics.get("realizedProfit", 0) or 0)
                final_equity = (
                    float(snapshot_rows[-1]["total_krw"] or 0)
                    if snapshot_rows
                    else prev_initial + realized_profit
                )
                snapshots_list = [
                    {
                        "capturedAt": r["captured_at"],
                        "totalKrw": float(r["total_krw"] or 0),
                        "cashKrw": float(r["cash_krw"] or 0),
                        "costKrw": float(r["cost_krw"] or 0),
                    }
                    for r in snapshot_rows
                ]
                connection.execute(
                    """
                    INSERT INTO paper_trade_archives (
                        user_no, started_at, ended_at, initial_capital,
                        final_equity_krw, realized_profit_krw, trade_count,
                        win_count, loss_count, active_version,
                        setup_json, ledger_json, snapshots_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_no,
                        ledger_rows[0]["reg_date"] if ledger_rows else now_kst,
                        now_kst,
                        prev_initial,
                        round(final_equity, 2),
                        round(realized_profit, 2),
                        int(metrics.get("buyCount", 0) or 0) + int(metrics.get("sellCount", 0) or 0),
                        int(metrics.get("winCount", 0) or 0),
                        int(metrics.get("lossCount", 0) or 0),
                        int(setup_dict.get("activeVer") or 9),
                        json.dumps(setup_dict, ensure_ascii=False),
                        json.dumps(trades_list, ensure_ascii=False),
                        json.dumps(snapshots_list, ensure_ascii=False),
                    ),
                )

            connection.execute("DELETE FROM paper_wallet_ledger WHERE user_no = ?", (user_no,))
            connection.execute("DELETE FROM paper_asset_snapshots WHERE user_no = ?", (user_no,))
            connection.execute("DELETE FROM paper_strategy_state WHERE user_no = ?", (user_no,))
            connection.execute(
                """
                INSERT INTO paper_wallet_ledger
                    (user_no, change_type, currency, unit_price, in_amt, remain_amt, reg_date)
                VALUES (?, 'INITAMT', 'KRW', 1, ?, ?, ?)
                """,
                (user_no, initial_capital, initial_capital, now_kst),
            )
            connection.execute(
                "UPDATE paper_settings SET initial_capital = ?, updated_at = ? WHERE user_no = ?",
                (initial_capital, now_kst, user_no),
            )
            return True

    async def reset_wallet(self, user_no, initial_capital):
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Initial paper capital must be positive and finite")
        return await asyncio.to_thread(self._reset_wallet, user_no, initial_capital)

    @staticmethod
    def _hash_password(password: str, salt: Optional[str] = None) -> str:
        used_salt = salt or secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            used_salt.encode("utf-8"),
            100_000,
        ).hex()
        return f"{used_salt}${digest}"

    @classmethod
    def _verify_password(cls, password: str, stored_hash: str) -> bool:
        if "$" not in stored_hash:
            return False
        salt, _ = stored_hash.split("$", 1)
        expected = cls._hash_password(password, salt=salt)
        return hmac.compare_digest(expected, stored_hash)

    def _create_user(self, user_id, password, user_name=None, initial_capital=None, active_ver=None):
        clean_id = str(user_id or "").strip()
        clean_name = str(user_name or clean_id).strip() or clean_id
        if not clean_id or len(clean_id) < 2 or len(clean_id) > 50:
            raise ValueError("사용자 아이디는 2자 이상 50자 이하로 입력해 주세요.")
        if not password or len(password) < 4:
            raise ValueError("비밀번호는 4자 이상으로 입력해 주세요.")

        pw_hash = self._hash_password(password)
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT 1 FROM paper_users WHERE user_id = ?",
                (clean_id,),
            ).fetchone()
            if existing is not None:
                raise ValueError(f"이미 존재하는 사용자 아이디입니다: {clean_id}")
            cursor = connection.execute(
                """
                INSERT INTO paper_users (user_id, user_name, user_role, password_hash)
                VALUES (?, ?, 'PAPER', ?)
                """,
                (clean_id, clean_name, pw_hash),
            )
            user_no = int(cursor.lastrowid)

        if initial_capital is not None or active_ver is not None:
            setup_payload = {}
            if initial_capital is not None:
                setup_payload["initialCapital"] = float(initial_capital)
            if active_ver is not None:
                setup_payload["activeVer"] = int(active_ver)
            self._save_setup(user_no, setup_payload)

        return {
            "userNo": user_no,
            "userId": clean_id,
            "userName": clean_name,
            "userRole": "PAPER",
        }

    async def create_user(
        self,
        user_id: str,
        password: str,
        user_name: Optional[str] = None,
        initial_capital: Optional[float] = None,
        active_ver: Optional[int] = None,
    ):
        return await asyncio.to_thread(
            self._create_user,
            user_id,
            password,
            user_name,
            initial_capital,
            active_ver,
        )

    def _authenticate_user(self, user_id, password):
        clean_id = str(user_id or "").strip()
        if not clean_id or not password:
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT user_no, user_id, user_name, user_role, password_hash FROM paper_users WHERE user_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            if not self._verify_password(password, row["password_hash"]):
                return None
            hidden = connection.execute(
                "SELECT 1 FROM paper_hidden_users WHERE user_no = ?",
                (int(row["user_no"]),),
            ).fetchone()
            if hidden is not None:
                return None
            return {
                "userNo": int(row["user_no"]),
                "userId": row["user_id"],
                "userName": row["user_name"],
                "userRole": row["user_role"],
            }

    async def authenticate_user(self, user_id: str, password: str):
        return await asyncio.to_thread(self._authenticate_user, user_id, password)

    def _get_user_by_no(self, user_no: int):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT user_no, user_id, user_name, user_role FROM paper_users WHERE user_no = ?",
                (int(user_no),),
            ).fetchone()
            if row is None:
                return None
            return {
                "userNo": int(row["user_no"]),
                "userId": row["user_id"],
                "userName": row["user_name"],
                "userRole": row["user_role"],
            }

    async def get_user_by_no(self, user_no: int):
        return await asyncio.to_thread(self._get_user_by_no, user_no)

    def _change_password(self, user_no: int, current_password: str, new_password: str) -> bool:
        if not new_password or len(new_password) < 4:
            raise ValueError("새 비밀번호는 4자 이상으로 입력해 주세요.")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT password_hash FROM paper_users WHERE user_no = ?",
                (int(user_no),),
            ).fetchone()
            if row is None:
                return False
            if not self._verify_password(current_password, row["password_hash"]):
                raise ValueError("현재 비밀번호가 올바르지 않습니다.")
            new_hash = self._hash_password(new_password)
            connection.execute(
                "UPDATE paper_users SET password_hash = ? WHERE user_no = ?",
                (new_hash, int(user_no)),
            )
            return True

    async def change_password(
        self,
        user_no: int,
        current_password: str,
        new_password: str,
    ) -> bool:
        return await asyncio.to_thread(
            self._change_password,
            user_no,
            current_password,
            new_password,
        )

    def _hide_user(self, user_no: int):
        now_kst = _kst_now_str()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO paper_hidden_users (user_no, hidden_at)
                VALUES (?, ?)
                ON CONFLICT(user_no) DO UPDATE SET hidden_at = excluded.hidden_at
                """,
                (int(user_no), now_kst),
            )
            connection.execute(
                "UPDATE paper_settings SET active_yn = 'N', updated_at = ? WHERE user_no = ?",
                (now_kst, int(user_no)),
            )
            return {"userNo": int(user_no), "isHidden": True, "hiddenAt": now_kst}

    async def hide_user(self, user_no: int):
        return await asyncio.to_thread(self._hide_user, user_no)

    def _restore_user(self, user_no: int):
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM paper_hidden_users WHERE user_no = ?",
                (int(user_no),),
            )
            return {"userNo": int(user_no), "isHidden": False, "hiddenAt": None}

    async def restore_user(self, user_no: int):
        return await asyncio.to_thread(self._restore_user, user_no)

    def _is_user_hidden(self, user_no: int) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM paper_hidden_users WHERE user_no = ?",
                (int(user_no),),
            ).fetchone()
            return row is not None

    async def is_user_hidden(self, user_no: int) -> bool:
        return await asyncio.to_thread(self._is_user_hidden, user_no)

    def _is_user_id_hidden(self, user_id: str) -> bool:
        clean_id = str(user_id or "").strip()
        if not clean_id:
            return False
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM paper_users u
                JOIN paper_hidden_users h ON h.user_no = u.user_no
                WHERE u.user_id = ?
                """,
                (clean_id,),
            ).fetchone()
            return row is not None

    async def is_user_id_hidden(self, user_id: str) -> bool:
        return await asyncio.to_thread(self._is_user_id_hidden, user_id)

    def _list_trade_archives(self, user_no: int):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT archive_id, user_no, started_at, ended_at,
                       initial_capital, final_equity_krw, realized_profit_krw,
                       trade_count, win_count, loss_count, active_version
                FROM paper_trade_archives
                WHERE user_no = ?
                ORDER BY archive_id DESC
                """,
                (int(user_no),),
            ).fetchall()
            return [
                {
                    "archiveId": int(row["archive_id"]),
                    "userNo": int(row["user_no"]),
                    "startedAt": row["started_at"],
                    "endedAt": row["ended_at"],
                    "initialCapital": float(row["initial_capital"] or 0),
                    "finalEquityKrw": float(row["final_equity_krw"] or 0),
                    "realizedProfitKrw": float(row["realized_profit_krw"] or 0),
                    "tradeCount": int(row["trade_count"] or 0),
                    "winCount": int(row["win_count"] or 0),
                    "lossCount": int(row["loss_count"] or 0),
                    "activeVer": int(row["active_version"] or 9),
                }
                for row in rows
            ]

    async def list_trade_archives(self, user_no: int):
        return await asyncio.to_thread(self._list_trade_archives, user_no)

    def _get_trade_archive(self, user_no: int, archive_id: int):
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM paper_trade_archives
                WHERE user_no = ? AND archive_id = ?
                """,
                (int(user_no), int(archive_id)),
            ).fetchone()
            if row is None:
                return None
            trades = json.loads(row["ledger_json"] or "[]")
            snapshots = json.loads(row["snapshots_json"] or "[]")
            setup = json.loads(row["setup_json"] or "{}")
            initial_cap = float(row["initial_capital"] or 0)
            metrics = calculate_paper_metrics(trades, {}, initial_cap)
            daily_trades = calculate_daily_trade_summary(trades)
            return {
                "archiveId": int(row["archive_id"]),
                "userNo": int(row["user_no"]),
                "startedAt": row["started_at"],
                "endedAt": row["ended_at"],
                "initialCapital": initial_cap,
                "finalEquityKrw": float(row["final_equity_krw"] or 0),
                "realizedProfitKrw": float(row["realized_profit_krw"] or 0),
                "tradeCount": int(row["trade_count"] or 0),
                "winCount": int(row["win_count"] or 0),
                "lossCount": int(row["loss_count"] or 0),
                "activeVer": int(row["active_version"] or 9),
                "setup": setup,
                "metrics": metrics,
                "dailyTrades": daily_trades,
                "snapshots": snapshots,
                "trades": [
                    t for t in reversed(trades)
                    if str(t.get("changeType") or "").split("-", 1)[0] in ("BUY", "SELL")
                    and t.get("currency") != "KRW"
                ],
            }

    async def get_trade_archive(self, user_no: int, archive_id: int):
        return await asyncio.to_thread(self._get_trade_archive, user_no, archive_id)

    def _list_users(self, include_hidden: bool = False):
        with self._connection() as connection:
            hidden_rows = connection.execute(
                "SELECT user_no, hidden_at FROM paper_hidden_users"
            ).fetchall()
            hidden_map = {int(r["user_no"]): r["hidden_at"] for r in hidden_rows}
            rows = connection.execute(
                """
                SELECT user_no, user_id, user_name, user_role, created_at
                FROM paper_users
                ORDER BY user_no
                """
            ).fetchall()
            result = []
            for row in rows:
                uno = int(row["user_no"])
                if not include_hidden and uno in hidden_map:
                    continue
                result.append(
                    {
                        "userNo": uno,
                        "userId": row["user_id"],
                        "userName": row["user_name"],
                        "userRole": row["user_role"],
                        "createdAt": row["created_at"],
                        "isHidden": uno in hidden_map,
                        "hiddenAt": hidden_map.get(uno),
                    }
                )
            return result

    async def list_users(self, include_hidden: bool = False):
        return await asyncio.to_thread(self._list_users, include_hidden)

    def _get_all_setups(self):
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM paper_settings ORDER BY user_no"
            ).fetchall()
            return [
                (int(row["user_no"]), self._setup_dict(row), row["updated_at"])
                for row in rows
            ]

    async def get_all_setups(self):
        return await asyncio.to_thread(self._get_all_setups)

    def _list_admin_users(self, include_hidden: bool = False):
        with self._connection() as connection:
            hidden_rows = connection.execute(
                "SELECT user_no, hidden_at FROM paper_hidden_users"
            ).fetchall()
            hidden_map = {int(r["user_no"]): r["hidden_at"] for r in hidden_rows}

            paper_users_rows = connection.execute(
                """
                SELECT user_no, user_id, user_name, user_role, created_at
                FROM paper_users
                """
            ).fetchall()
            users_by_no = {
                int(row["user_no"]): {
                    "userNo": int(row["user_no"]),
                    "userId": row["user_id"],
                    "userName": row["user_name"],
                    "userRole": row["user_role"],
                    "createdAt": row["created_at"],
                }
                for row in paper_users_rows
            }

            settings_rows = connection.execute(
                "SELECT * FROM paper_settings ORDER BY user_no"
            ).fetchall()
            settings_by_no = {
                int(row["user_no"]): (self._setup_dict(row), row["updated_at"])
                for row in settings_rows
            }

            ledger_user_rows = connection.execute(
                "SELECT DISTINCT user_no FROM paper_wallet_ledger ORDER BY user_no"
            ).fetchall()
            all_user_nos = sorted(
                set(users_by_no.keys())
                | set(settings_by_no.keys())
                | {int(row["user_no"]) for row in ledger_user_rows}
            )

            result = []
            for user_no in all_user_nos:
                is_hidden = user_no in hidden_map
                if not include_hidden and is_hidden:
                    continue
                user_info = users_by_no.get(user_no)
                setup_pair = settings_by_no.get(user_no)
                result.append(
                    {
                        "userNo": user_no,
                        "userId": user_info["userId"] if user_info else f"user-{user_no}",
                        "userName": user_info["userName"] if user_info else f"사용자 #{user_no}",
                        "userRole": user_info["userRole"] if user_info else "PAPER",
                        "createdAt": user_info["createdAt"] if user_info else None,
                        "hasSetup": setup_pair is not None,
                        "setup": setup_pair[0] if setup_pair else dict(DEFAULT_SETUP),
                        "updatedAt": setup_pair[1] if setup_pair else None,
                        "isHidden": is_hidden,
                        "hiddenAt": hidden_map.get(user_no),
                    }
                )
            return result

    async def list_admin_users(self, include_hidden: bool = False):
        return await asyncio.to_thread(self._list_admin_users, include_hidden)

