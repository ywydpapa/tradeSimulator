import asyncio
import secrets
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
import math
import aiohttp
from fastapi import FastAPI, Depends, Request, Form, Response, HTTPException, status, File, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from starlette.middleware.sessions import SessionMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy import text
import dotenv
import os
import jinja2
from datetime import datetime, timedelta, timezone
from fastapi import WebSocket, WebSocketDisconnect
import httpx
import websockets
import json
from collections import defaultdict
from papertrade_metrics import calculate_daily_trade_summary, calculate_paper_metrics
from mtpond_virtual_adapter import build_mtpond_setup
from papertrade_store import DEFAULT_SETUP, PaperTradeStore
from mtpond_paper_engine import (
    DEFAULT_VERSION_STRATEGY_PARAMS,
    SUPPORTED_ENGINE_VERSIONS,
    evaluate_market_signal,
    fetch_prices,
    get_strategy_params,
    process_paper_cycle,
    resolve_advisor_base_url,
)
from production_setup import read_excluded_markets, read_mtpond_setup

dotenv.load_dotenv()
DATABASE_URL = os.getenv("dburl")
SESSION_SECRET_KEY = (
    os.getenv("SESSION_SECRET_KEY")
    or os.getenv("SECRET_KEY")
    or secrets.token_urlsafe(32)
)
_raw_cors_origins = os.getenv(
    "CORS_ALLOW_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000",
)
CORS_ALLOW_ORIGINS = [
    origin.strip()
    for origin in _raw_cors_origins.split(",")
    if origin.strip()
]
ORDERBOOK_SYNC_API_URL = os.getenv(
    "ORDERBOOK_SYNC_API_URL",
    "http://ywydpapa.iptime.org:8000",
).rstrip("/")

engine = create_async_engine(DATABASE_URL, echo=True)
async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

app = FastAPI()

app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET_KEY)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials="*" not in CORS_ALLOW_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

paper_trade_locks = defaultdict(asyncio.Lock)
mtpond_virtual_status: Dict[str, Dict] = {}
background_tasks: set[asyncio.Task] = set()
paper_store = PaperTradeStore()


def format_currency(value):
    if isinstance(value, (int, float)):
        return "{:,.0f}".format(value)
    return value


templates.env.filters['currency'] = format_currency


# 데이터베이스 세션 생성
async def get_db():
    async with async_session() as session:
        yield session


async def get_current_prices():
    advisor_base = resolve_advisor_base_url()
    async with httpx.AsyncClient(timeout=10.0) as client:
        if advisor_base:
            try:
                res = await client.get(f"{advisor_base}/api/advisor/market-states")
                res.raise_for_status()
                payload = res.json()
                advisor_prices = payload.get("prices") if isinstance(payload, dict) else None
                if isinstance(advisor_prices, dict) and advisor_prices:
                    return [
                        {"market": market, "trade_price": price}
                        for market, price in advisor_prices.items()
                        if market and price
                    ]
            except Exception:
                pass

        server_url = "https://api.upbit.com/v1/ticker/all"
        params = {"quote_currencies": "KRW"}
        res = await client.get(server_url, params=params)
        res.raise_for_status()
        data = res.json()
    result = []
    for item in data:
        market = item.get("market")
        trade_price = item.get("trade_price")
        if market and trade_price:
            result.append({"market": market, "trade_price": trade_price})
    return result


async def get_current_price(coinn):
    prices = await get_current_prices()
    return [item for item in prices if item["market"] == coinn]


async def get_krw_tickers():
    url = "https://api.upbit.com/v1/market/all"
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            data = await resp.json()
            krw_tickers = [item for item in data if item['market'].startswith('KRW-')]
            return krw_tickers


async def run_mtpond_virtual_cycle():
    active_setups = await paper_store.get_active_setups()
    async with httpx.AsyncClient(timeout=5.0) as client:
        for uno, setup in active_setups:
            try:
                async with paper_trade_locks[uno]:
                    events = await process_paper_cycle(
                        paper_store,
                        uno,
                        setup,
                        client,
                        excluded_markets=await get_production_excluded_markets(uno),
                    )
                for event in events:
                    print(
                        f"[PAPER][v{setup['activeVer']}] "
                        f"{event['action']} {event['market']} ({event['reason']})"
                    )
            except Exception as exc:
                print(f"Paper engine failed for user {uno}: {exc}")


async def run_mtpond_virtual_processor():
    while True:
        try:
            await run_mtpond_virtual_cycle()
        except Exception as exc:
            print(f"mtPond virtual processor error: {exc}")
        await asyncio.sleep(15)


async def collect_paper_asset_snapshots():
    user_numbers = await paper_store.get_wallet_user_numbers()
    wallets = {
        user_no: await paper_store.get_wallet(user_no)
        for user_no in user_numbers
    }
    markets = {
        row[5]
        for wallet in wallets.values()
        for row in wallet
        if row[5] != "KRW" and float(row[9]) > 0
    }
    prices = {}
    if markets:
        async with httpx.AsyncClient(timeout=10.0) as client:
            prices = await fetch_prices(client, markets)

    captured_at = datetime.now(timezone(timedelta(hours=9)))
    for user_no, wallet in wallets.items():
        try:
            cash_krw = 0.0
            total_krw = 0.0
            cost_krw = 0.0
            average_prices = await paper_store.get_average_prices(user_no)
            missing_markets = []
            for row in wallet:
                currency = row[5]
                amount = float(row[9])
                if currency == "KRW":
                    cash_krw += amount
                    total_krw += amount
                    cost_krw += amount
                elif amount > 0:
                    price = prices.get(currency)
                    if price is None:
                        missing_markets.append(currency)
                    else:
                        total_krw += amount * float(price)
                        avg_price = float(average_prices.get(currency, 0) or 0)
                        cost_krw += amount * (avg_price if avg_price > 0 else float(price))

            if missing_markets:
                print(
                    f"Paper asset snapshot skipped for user {user_no}; "
                    f"missing prices: {', '.join(sorted(missing_markets))}"
                )
                continue
            await paper_store.save_asset_snapshot(
                user_no,
                captured_at,
                total_krw,
                cash_krw,
                cost_krw=cost_krw,
            )
        except Exception as exc:
            print(f"Paper asset snapshot failed for user {user_no}: {exc}")


async def run_paper_asset_snapshot_collector():
    while True:
        try:
            await collect_paper_asset_snapshots()
        except Exception as exc:
            print(f"Paper asset snapshot collector error: {exc}")
        await asyncio.sleep(3600)


def get_signal_class(slope: float) -> dict:
    if slope < -44.9:
        return {'cls': 'black', 'label': '⚫'}
    elif slope > 45:
        return {'cls': 'black', 'label': '⚫'}
    elif slope < 0:
        return {'cls': 'red', 'label': '🔴'}
    elif slope < 0.2:
        return {'cls': 'orange', 'label': '🟠'}
    else:
        return {'cls': 'green', 'label': '🟢'}


def make_signal_bulbs(tfs: dict) -> str:
    bulbs = ""
    tf_order = ['1d', '4h', '1h', '30m', '3m', '1m']
    tf_label = {'1d': '1D', '4h': '4H', '1h': '1H', '30m': '30', '3m': '3', '1m': '1'}
    for tf in tf_order:
        if tf in tfs:
            slope = tfs[tf]['slope']
            sig = get_signal_class(slope)
            bulbs += f'<span class="signal-bulb {sig["cls"]}" title="{tf}"></span>'
    return bulbs


async def buy_crypto(uno, coinn, price, volum):
    return await execute_paper_trade(uno, coinn, price, volum, "BUY")


async def execute_paper_trade(
    uno: int,
    coinn: str,
    price: float,
    volum: float,
    trade_type: str,
) -> bool:
    if not coinn or not isinstance(price, (int, float)) or not isinstance(volum, (int, float)):
        return False
    if price <= 0 or volum <= 0 or not math.isfinite(price) or not math.isfinite(volum):
        return False

    async with paper_trade_locks[uno]:
        try:
            return await paper_store.execute_trade(uno, coinn, price, volum, trade_type)
        except Exception as exc:
            print(f"Paper trade failed for user {uno}, {trade_type} {coinn}: {exc}")
            return False


async def sell_crypto(uno, coinn, price, volum):
    return await execute_paper_trade(uno, coinn, price, volum, "SELL")


async def rest_sell_crypto(uno, coinn, price, volum):
    return await execute_paper_trade(uno, coinn, price, volum, "SELL")


async def rest_cut_crypto(uno, coinn, price, volum):
    return await execute_paper_trade(uno, coinn, price, volum, "CUT")


async def rest_buy_crypto(uno, coinn, price, volum):
    return await execute_paper_trade(uno, coinn, price, volum, "BUY")


async def rest_add_trade_amt(bidamt, askamt, db):
    try:
        query = text("INSERT INTO tradeAmt (bidAmt, askAmt) VALUES (:bidamt, :askamt)")
        await db.execute(query, {"bidamt": bidamt, "askamt": askamt})
        await db.commit()
        return True
    except Exception as e:
        print("Error!!", e)
        return False


async def rest_add_orderbook_amt(datetag, idxrow, coinn, bidamt, askamt, totalamt, amtdiff, db):
    try:
        query = text(
            "INSERT INTO orderbookAmt (dateTag, idxRow, coinName, bidAmt, askAmt, totalAmt, amtDiff) values (:dateTag, :idxRow, :coinName, :bidAmt, :askAmt, :totalAmt, :amtDiff)")
        await db.execute(query,
                         {"dateTag": datetag, "idxRow": idxrow, "coinName": coinn, "bidAmt": bidamt, "askAmt": askamt,
                          "totalAmt": totalamt, "amtDiff": amtdiff})
        await db.commit()
        return True
    except Exception as e:
        print("Error!!", e)
        return False


async def rest_predict(dateTag,coinName,avgUprate,avgDownrate,currentPrice,predictA,predictB,predictC,predictD,rateA,rateB,rateC,rateD,intV,db):
    try:
        query = text("INSERT into predictPrice (dateTag,coinName,avgUprate,avgDownrate,currentPrice,predictA,predictB,predictC,predictD,rateA,rateB,rateC,rateD,intV) values (:dateTag,:coinName,:avgUprate,:avgDownrate,:currentPrice,:predictA,:predictB,:predictC,:predictD,:rateA,:rateB,:rateC,:rateD,:intv)")
        await db.execute(query,{"dateTag":dateTag, "coinName": coinName, "avgUprate": avgUprate, "avgDownrate": avgDownrate, "currentPrice": currentPrice, "predictA": predictA,"predictB": predictB,"predictC": predictC,"predictD": predictD, "rateA":rateA,"rateB":rateB,"rateC":rateC,"rateD":rateD,"intv":intV})
        await db.commit()
        return True
    except Exception as e:
        print("Error!!", e)
        return False


async def get_hotcoins(request, db):
    try:
        query = text("SELECT * FROM orderbookAmt where dateTag = (select max(dateTag) from orderbookAmt)")
        result = await db.execute(query)
        orderbooks = result.fetchall()
        return orderbooks
    except Exception as e:
        print("Error!!", e)
        return False


async def get_predicts(request, db):
    try:
        query = text("SELECT * FROM predictPrice where dateTag = (select max(dateTag) from predictPrice)")
        result = await db.execute(query)
        predicts = result.fetchall()
        return predicts
    except Exception as e:
        print("Error!!", e)
        return False


async def get_hotamt(request, db):
    try:
        query = text("select * from tradeAmt order by regDate desc limit 1")
        result = await db.execute(query)
        hotamt = result.fetchone()
        return hotamt
    except Exception as e:
        print("Error!!", e)
        return False


async def get_current_balance(uno):
    try:
        mycoins = await paper_store.get_wallet(uno)
        current_prices = await get_current_prices()
        price_dict = {item["market"]: item["trade_price"] for item in current_prices}
        coinprice = {
            coin[5]: 1.0 if coin[5] == "KRW" else price_dict.get(coin[5], 0)
            for coin in mycoins
        }
        return mycoins, coinprice
    except Exception as exc:
        print(f"Paper wallet read failed for user {uno}: {exc}")
        return [], {}


def visible_wallet_assets(
    wallet_rows: Iterable[Tuple[Any, ...]],
    current_prices: Mapping[str, float],
) -> List[Tuple[Any, ...]]:
    visible_rows = []
    for row in wallet_rows:
        currency = row[5]
        if currency == "KRW":
            visible_rows.append(row)
            continue
        balance = float(row[9] or 0)
        price = float(current_prices.get(currency, 0) or 0)
        valuation = balance * price
        if math.isfinite(valuation) and math.floor(valuation + 0.5) > 0:
            visible_rows.append(row)
    return visible_rows


async def get_trsetups(uno):
    try:
        return await paper_store.get_strategy_setups(uno)
    except Exception as exc:
        print(f"Paper strategy setup read failed for user {uno}: {exc}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


async def get_logbook(uno, coinn):
    try:
        return await paper_store.get_ledger(uno, coinn)
    except Exception as exc:
        print(f"Paper wallet history read failed for user {uno}: {exc}")
        return []


async def get_avg_price(uno, setkey, coinn):
    try:
        average_prices = await paper_store.get_average_prices(uno)
        return average_prices.get(coinn, 0)
    except Exception as exc:
        print(f"Paper average price read failed for user {uno}: {exc}")
        return None


async def get_avg_by_coin(uno):
    try:
        return await paper_store.get_average_prices(uno)
    except Exception as exc:
        print(f"Paper average price read failed for user {uno}: {exc}")
        return {}


async def _sync_orderbook_get(path: str, client: Optional[httpx.AsyncClient] = None):
    if not ORDERBOOK_SYNC_API_URL:
        return None
    url = f"{ORDERBOOK_SYNC_API_URL}{path}"
    if client is not None:
        return await client.get(url)
    async with httpx.AsyncClient(timeout=10.0) as owned_client:
        return await owned_client.get(url)


async def add_amt(bidamt, askamt, client: Optional[httpx.AsyncClient] = None):
    return await _sync_orderbook_get(f"/restaddtradeamt/{bidamt}/{askamt}", client=client)


async def add_orderbook(
    datetag,
    idxrow,
    coinn,
    bidamt,
    askamt,
    totalamt,
    amtdiff,
    client: Optional[httpx.AsyncClient] = None,
):
    return await _sync_orderbook_get(
        f"/restaddorderbookamt/{datetag}/{idxrow}/{coinn}/{bidamt}/{askamt}/{totalamt}/{amtdiff}",
        client=client,
    )


async def get_new_orderbook_and_save():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            markets_res = await client.get("https://api.upbit.com/v1/market/all")
            markets_res.raise_for_status()
            markets = markets_res.json()
            krw_markets = [m['market'] for m in markets if m['market'].startswith('KRW-')]
            results = []
            for market in krw_markets:
                try:
                    orderbook_res = await client.get(
                        "https://api.upbit.com/v1/orderbook",
                        params={"markets": market},
                    )
                    orderbook_res.raise_for_status()
                    res = orderbook_res.json()
                    units = res[0]['orderbook_units']
                    total_bid_amount = sum(u['bid_price'] * u['bid_size'] for u in units)
                    total_ask_amount = sum(u['ask_price'] * u['ask_size'] for u in units)
                    total_amount = total_bid_amount + total_ask_amount
                    total_diff = (total_bid_amount / total_ask_amount * 100) if total_ask_amount > 0 else 0.0
                    results.append({
                        'market': market,
                        'total_bid_amount': total_bid_amount,
                        'total_ask_amount': total_ask_amount,
                        'total_amount': total_amount,
                        'total_diff': total_diff
                    })
                    await asyncio.sleep(0.1)  # API rate limit 대응
                except Exception as e:
                    print(f"Error for {market}: {e}")

            sorted_results = sorted(results, key=lambda x: x['total_amount'], reverse=True)

            total_bid_all = sum(r['total_bid_amount'] for r in results)
            total_ask_all = sum(r['total_ask_amount'] for r in results)
            await add_amt(int(total_bid_all), int(total_ask_all), client=client)
            now = datetime.now()
            datetag = now.strftime("%Y%m%d%H%M%S")
            for idxr, r in enumerate(sorted_results[:25], start=1):
                await add_orderbook(
                    datetag,
                    idxr,
                    r['market'],
                    int(r['total_bid_amount']),
                    int(r['total_ask_amount']),
                    int(r['total_amount']),
                    r['total_diff'],
                    client=client,
                )
        return True
    except Exception as e:
        print(e)
        return False


async def rest_get_avg_by_coin(uno):
    try:
        return await paper_store.get_average_prices(uno)
    except Exception as exc:
        print(f"Paper average price read failed for user {uno}: {exc}")
        return {}


def require_login(request: Request):
    user_no = request.session.get("user_No")
    if not user_no:
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/"},
            detail="로그인이 필요합니다."
        )
    return user_no  # 필요하다면 user_Name, user_Role도 반환 가능


async def get_mtpond_db_setup(uno: int):
    return await paper_store.get_setup(uno)


async def get_production_mtpond_setup(uno: int):
    async with async_session() as session:
        return await read_mtpond_setup(session, uno)


async def get_production_excluded_markets(uno: int):
    async with async_session() as session:
        return await read_excluded_markets(session, uno)


@app.get("/mymtpondSet/{uno}")
async def my_mtpond_setup_page(
    request: Request,
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    production_setup = await get_production_mtpond_setup(uno)
    setup = await get_mtpond_db_setup(uno)
    if setup is None:
        setup = {**DEFAULT_SETUP, **(production_setup or {})}
        setup["activeYN"] = "N"
        setup["initialCapital"] = DEFAULT_SETUP["initialCapital"]
    active_ver = int(setup.get("activeVer") or 7)
    if active_ver not in SUPPORTED_ENGINE_VERSIONS:
        active_ver = 7
    effective_strategy_params = get_strategy_params(active_ver, setup)
    return templates.TemplateResponse(
        "/trade/setmtpond.html",
        {
            "request": request,
            "user_No": uno,
            "user_Name": request.session.get("user_Name"),
            "user_Role": request.session.get("user_Role"),
            "server_No": request.session.get("server_No", 21),
            "setkey": "paper",
            "trcnt": request.session.get("License"),
            "coinlist": await get_krw_tickers(),
            "current_setup": setup,
            "production_setup": production_setup,
            "strategy_params": effective_strategy_params,
            "default_strategy_params": DEFAULT_VERSION_STRATEGY_PARAMS,
        },
    )


@app.post("/setupmtponds")
async def save_mtpond_setup(
    request: Request,
    userno: str = Form(...),
    initprice: str = Form(...),
    addprice: str = Form(...),
    limitamt: str = Form(...),
    minmargin: str = Form(...),
    lcrate: Optional[str] = Form(None),
    activeVer: int = Form(...),
    maxcoincnt: Optional[str] = Form(None),
    totalamt: Optional[str] = Form(None),
    tp1_pct: Optional[str] = Form(None),
    tp2_pct: Optional[str] = Form(None),
    tp_split_count: Optional[str] = Form(None),
    max_add_buys: Optional[str] = Form(None),
    water_step_pct: Optional[str] = Form(None),
    rescue_enabled: Optional[str] = Form(None),
    rescue_profit_pct: Optional[str] = Form(None),
    reserve_ratio_pct: Optional[str] = Form(None),
    pyramiding_pct: Optional[str] = Form(None),
    stagnant_minutes: Optional[str] = Form(None),
    stagnant_max_buy_count: Optional[str] = Form(None),
    user_session: int = Depends(require_login),
):
    uno = int(userno)
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if activeVer not in SUPPORTED_ENGINE_VERSIONS:
        raise HTTPException(
            status_code=422,
            detail="현재 시뮬레이터는 1~12버전 엔진을 지원합니다.",
        )
    try:
        init_amount = int(initprice.replace(",", "").replace(".", ""))
        add_amount = int(addprice.replace(",", "").replace(".", ""))
        limit_amount = int(limitamt.replace(",", "").replace(".", ""))
        min_margin = float(minmargin.replace(",", "") or "0")
        loss_cut = float(lcrate or "-4.5")
        max_coins = int(maxcoincnt or "5")
        initial_capital = int((totalamt or "2000000").replace(",", "").replace(".", ""))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="매매 설정 값이 올바르지 않습니다.") from exc
    if not 10000 <= init_amount <= 100000000:
        raise HTTPException(status_code=422, detail="시작 매수 금액 범위를 확인해 주세요.")
    if not 10000 <= add_amount <= 200000000:
        raise HTTPException(status_code=422, detail="추가 매수 금액 범위를 확인해 주세요.")
    if not 50000 <= limit_amount <= 500000000:
        raise HTTPException(status_code=422, detail="코인당 총 투자 예산 범위를 확인해 주세요.")
    if not 1 <= max_coins <= 30:
        raise HTTPException(status_code=422, detail="최대 매수 코인 수는 1부터 30까지 설정할 수 있습니다.")
    if not 50000 <= initial_capital <= 500000000:
        raise HTTPException(status_code=422, detail="가상 시작 자금은 50,000원부터 500,000,000원까지 설정할 수 있습니다.")
    if not math.isfinite(min_margin) or min_margin < 0:
        raise HTTPException(status_code=422, detail="최소 익절 목표율을 확인해 주세요.")
    if not math.isfinite(loss_cut) or not -10 <= loss_cut <= -1:
        raise HTTPException(status_code=422, detail="손절 설정치는 -10%부터 -1%까지 설정할 수 있습니다.")

    current = await get_mtpond_db_setup(uno)
    if current is None:
        current = {
            **DEFAULT_SETUP,
            **(await get_production_mtpond_setup(uno) or {}),
        }
        current["activeYN"] = "N"
        current["initialCapital"] = DEFAULT_SETUP["initialCapital"]
    raw_strategy_params = {
        "tp1Pct": tp1_pct,
        "tp2Pct": tp2_pct,
        "tpSplitCount": tp_split_count,
        "maxAddBuys": max_add_buys,
        "waterStepPct": water_step_pct,
        "rescueEnabled": rescue_enabled or "N",
        "rescueProfitPct": rescue_profit_pct,
        "reserveRatioPct": reserve_ratio_pct,
        "pyramidingPct": pyramiding_pct,
        "stagnantMinutes": stagnant_minutes,
        "stagnantMaxBuyCount": stagnant_max_buy_count,
    }
    normalized_strategy_params = get_strategy_params(
        activeVer,
        {"strategyParams": {k: v for k, v in raw_strategy_params.items() if v is not None}},
    )
    await paper_store.save_setup(
        uno,
        {
            "activeYN": str(current["activeYN"]).upper(),
            "initAmt": init_amount,
            "addAmt": add_amount,
            "limitAmt": limit_amount,
            "minMargin": min_margin,
            "lcRate": loss_cut,
            "maxCoincnt": max_coins,
            "martinYN": str(current["martinYN"]).upper(),
            "stopYN": str(current["stopYN"]).upper(),
            "stopAutoYN": str(current["stopAutoYN"]).upper(),
            "activeVer": activeVer,
            "initialCapital": initial_capital,
            "strategyParams": normalized_strategy_params,
        },
    )
    return RedirectResponse(url=f"/mymtpondstat/{uno}/paper", status_code=303)


async def get_pending_paper_sell_orders(uno: int) -> List[Dict[str, Any]]:
    setup = await get_mtpond_db_setup(uno)
    if not setup:
        return []
    engine_version = int(setup.get("activeVer", 7) or 7)
    wallet_rows = await paper_store.get_wallet(uno)
    holdings = {
        row[5]: float(row[9] or 0)
        for row in wallet_rows
        if len(row) > 9 and row[5] != "KRW" and float(row[9] or 0) > 0
    }
    if not holdings:
        return []

    states = await paper_store.get_strategy_states(uno, engine_version)
    orders: List[Dict[str, Any]] = []

    for market, held_vol in holdings.items():
        state = states.get(market)
        if not isinstance(state, dict):
            continue
        base_ts = float(state.get("last_buy_ts") or state.get("entry_ts") or time.time())
        created_at = datetime.fromtimestamp(base_ts, tz=timezone(timedelta(hours=9))).isoformat(timespec="seconds")

        if 1 <= engine_version <= 7:
            tier1_done = bool(state.get("tier1_done"))
            if (state.get("defense_mode") or state.get("rescue_active")) and state.get("rescue_target"):
                r_price = float(state.get("rescue_target") or 0)
                if held_vol > 0 and r_price > 0:
                    orders.append({
                        "uuid": f"paper-{uno}-v{engine_version}-{market}-rescue",
                        "created_at": created_at,
                        "market": market,
                        "side": "ask",
                        "price": str(r_price),
                        "volume": str(round(held_vol, 8)),
                        "remaining_volume": str(round(held_vol, 8)),
                    })
                continue
            if not tier1_done:
                t1_vol = min(held_vol, float(state.get("tier1_volume") or held_vol))
                t1_price = float(state.get("tier1_target") or 0)
                if t1_vol > 0 and t1_price > 0:
                    orders.append({
                        "uuid": f"paper-{uno}-v{engine_version}-{market}-t1",
                        "created_at": created_at,
                        "market": market,
                        "side": "ask",
                        "price": str(t1_price),
                        "volume": str(round(t1_vol, 8)),
                        "remaining_volume": str(round(t1_vol, 8)),
                    })
                t2_vol = min(max(0.0, held_vol - t1_vol), float(state.get("tier2_volume") or 0))
            else:
                t2_vol = held_vol
            t2_price = float(state.get("tier2_target") or 0)
            if t2_vol > 0 and t2_price > 0:
                orders.append({
                    "uuid": f"paper-{uno}-v{engine_version}-{market}-t2",
                    "created_at": created_at,
                    "market": market,
                    "side": "ask",
                    "price": str(t2_price),
                    "volume": str(round(t2_vol, 8)),
                    "remaining_volume": str(round(t2_vol, 8)),
                })
        elif engine_version == 8:
            for tranche in state.get("tranches", []):
                if tranche.get("status") != "WAITING_SELL":
                    continue
                t_vol = min(held_vol, float(tranche.get("volume") or 0))
                t_price = float(tranche.get("target_price") or 0)
                if t_vol > 0 and t_price > 0:
                    orders.append({
                        "uuid": f"paper-{uno}-v8-{market}-{tranche.get('id', 1)}",
                        "created_at": created_at,
                        "market": market,
                        "side": "ask",
                        "price": str(t_price),
                        "volume": str(round(t_vol, 8)),
                        "remaining_volume": str(round(t_vol, 8)),
                    })
        elif engine_version in (9, 10, 11):
            t_price = float(state.get("target_price") or 0)
            if held_vol > 0 and t_price > 0:
                orders.append({
                    "uuid": f"paper-{uno}-v{engine_version}-{market}",
                    "created_at": created_at,
                    "market": market,
                    "side": "ask",
                    "price": str(t_price),
                    "volume": str(round(held_vol, 8)),
                    "remaining_volume": str(round(held_vol, 8)),
                })

    orders.sort(key=lambda item: item["created_at"], reverse=True)
    return orders


@app.get("/mymtpondstat/{uno}/{setkey}")
async def my_mtpond_status(
    request: Request,
    uno: int,
    setkey: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    setup = await get_mtpond_db_setup(uno)
    if not setup:
        return RedirectResponse(url=f"/mymtpondSet/{uno}", status_code=303)
    mysettings = [setup]
    onoffstat = str((setup or {}).get("activeYN", "N"))
    mycoins = await get_current_balance(uno)
    return templates.TemplateResponse(
        "/trade/mypondmain.html",
        {
            "request": request,
            "user_No": uno,
            "user_Name": request.session.get("user_Name"),
            "user_Role": request.session.get("user_Role"),
            "setkey": "paper",
            "server_No": request.session.get("server_No", 21),
            "onoffstat": onoffstat,
            "mysettings": mysettings,
            "myorders": await get_pending_paper_sell_orders(uno),
            "mycoins": mycoins[0] if mycoins else [],
            "active_version": (setup or {}).get("activeVer"),
            "losscut_enabled": str((setup or {}).get("stopYN", "N")).upper() == "Y",
            "martin_enabled": str((setup or {}).get("martinYN", "N")).upper() == "Y",
        },
    )


@app.get("/rest_getmtorder/{uno}/{setkey}")
async def get_paper_pending_orders(
    uno: int,
    setkey: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    orders = await get_pending_paper_sell_orders(uno)
    return {"success": True, "mode": "PAPER", "orders": orders}


@app.get("/market-home")
async def mtpond_market_home(request: Request, user_session: int = Depends(require_login)):
    uno = user_session
    setup = await get_mtpond_db_setup(uno)
    if setup:
        return RedirectResponse(url=f"/mymtpondstat/{uno}/paper", status_code=303)
    return RedirectResponse(url=f"/mymtpondSet/{uno}", status_code=303)


async def update_mtpond_flag(
    uno: int,
    field: str,
    active: str,
):
    active_norm = active.strip().upper()
    if active_norm not in ("Y", "N"):
        raise HTTPException(status_code=400, detail="활성 값은 Y 또는 N 이어야 합니다.")
    allowed_fields = {"activeYN", "martinYN", "stopYN", "stopAutoYN"}
    if field not in allowed_fields:
        raise HTTPException(status_code=400, detail="지원하지 않는 설정 항목입니다.")
    setup = await paper_store.update_setting(uno, field, active_norm)
    if setup is None:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    return {field: active_norm, "mode": "PAPER", "liveOrderEnabled": False}


@app.post("/api/mtpondsetonoff/{uno}/{active}")
async def toggle_mtpond_active(
    uno: int,
    active: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    return await update_mtpond_flag(uno, "activeYN", active)


@app.post("/api/mtpondsetmartin/{uno}/{active}")
async def toggle_mtpond_martin(
    uno: int,
    active: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    return await update_mtpond_flag(uno, "martinYN", active)


@app.post("/api/mtpondsetlosscut/{uno}/{active}")
async def toggle_mtpond_loss_cut(
    uno: int,
    active: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    return await update_mtpond_flag(uno, "stopYN", active)


@app.post("/api/mtpondsetmaxcoincnt/{uno}/{max_coin_count}")
async def update_mtpond_max_coins(
    uno: int,
    max_coin_count: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if not 1 <= max_coin_count <= 30:
        raise HTTPException(status_code=400, detail="최대 매수 코인 수는 1부터 30까지 설정할 수 있습니다.")
    setup = await get_mtpond_db_setup(uno)
    if not setup:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    if str(setup.get("activeYN", "N")).upper() == "Y":
        raise HTTPException(status_code=409, detail="가상매매 중에는 최대 코인 수를 변경할 수 없습니다.")
    await paper_store.update_setting(uno, "maxCoincnt", max_coin_count)
    return {"maxCoincnt": max_coin_count, "mode": "PAPER", "liveOrderEnabled": False}


@app.post("/api/mtpondsetlcrate/{uno}/{lc_rate}")
async def update_mtpond_loss_cut_rate(
    uno: int,
    lc_rate: float,
    user_session: int = Depends(require_login),
):
    uno = int(uno)
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if not math.isfinite(lc_rate) or not -10 <= lc_rate <= -1:
        raise HTTPException(status_code=400, detail="손절 설정치는 -10%부터 -1%까지 설정할 수 있습니다.")
    setup = await get_mtpond_db_setup(uno)
    if not setup:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    if str(setup.get("activeYN", "N")).upper() == "Y":
        raise HTTPException(status_code=409, detail="가상매매 중에는 손절 설정치를 변경할 수 없습니다.")
    await paper_store.update_setting(uno, "lcRate", lc_rate)
    return {"lcRate": lc_rate, "mode": "PAPER", "liveOrderEnabled": False}


@app.get("/api/mtpondsetup/{uno}")
async def get_mtpond_setup(
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    try:
        row = await get_mtpond_db_setup(uno)
        setup = build_mtpond_setup(uno, [row] if row else [DEFAULT_SETUP])
        mtpond_virtual_status[str(uno)] = {
            "activeVer": setup["activeVer"],
            "activeYN": setup["activeYN"],
            "mode": "PAPER",
            "liveOrderEnabled": False,
        }
        return setup
    except Exception as exc:
        print(f"Get mtPond setup error: {exc}")
        return JSONResponse(
            {"success": False, "reason": "setup_not_available"},
            status_code=500,
        )


@app.get("/api/mtpond/source-setup/{uno}")
async def get_mtpond_source_setup(
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    setup = await get_production_mtpond_setup(uno)
    if setup is None:
        return JSONResponse(
            {"success": False, "reason": "production_setup_not_found"},
            status_code=404,
        )
    return {
        "success": True,
        "source": "mtSetup",
        "setup": setup,
        "mode": "PAPER",
        "liveOrderEnabled": False,
    }


@app.get("/api/mtpond/status/{uno}")
async def get_mtpond_status(uno: int, user_session: int = Depends(require_login)):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    setup = await get_mtpond_db_setup(uno) or DEFAULT_SETUP
    status_data = {
        "activeVer": setup["activeVer"],
        "activeYN": setup["activeYN"],
        "mode": "PAPER",
        "liveOrderEnabled": False,
    }
    return {"success": True, "status": status_data}


@app.get("/api/mtpond/signal/{uno}/{coinn}")
async def get_mtpond_signal(
    uno: int,
    coinn: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)

    row = await get_mtpond_db_setup(uno)
    setup = build_mtpond_setup(uno, [row] if row else [DEFAULT_SETUP])
    if setup["activeYN"] != "Y":
        signal = {"action": "HOLD", "reason": "SIMULATOR_INACTIVE"}
    else:
        excluded_markets = await get_production_excluded_markets(uno)
        async with httpx.AsyncClient(timeout=10.0) as client:
            signal = await evaluate_market_signal(
                setup["activeVer"],
                coinn,
                client,
                excluded_markets=excluded_markets,
            )
    return {
        "success": True,
        "market": coinn,
        "activeVer": setup["activeVer"],
        "engine": f"mtpond{setup['activeVer']}",
        "mode": "PAPER",
        **signal,
        "liveOrderEnabled": False,
    }


@app.get("/paper-metrics/{uno}")
async def paper_metrics(
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)

    try:
        trades = await paper_store.get_ledger(uno)
        setup = await get_mtpond_db_setup(uno) or DEFAULT_SETUP
        initial_capital = await paper_store.get_initial_capital(uno)
        if initial_capital is None:
            initial_capital = float(setup["initialCapital"])

        current_prices = {
            item["market"]: item["trade_price"]
            for item in await get_current_prices()
        }
        metrics = calculate_paper_metrics(trades, current_prices, initial_capital)
        return JSONResponse({"success": True, "mode": "PAPER", "metrics": metrics})
    except Exception as exc:
        print(f"Paper metrics error: {exc}")
        return JSONResponse({"success": False, "reason": "server_error"}, status_code=500)


@app.get("/private")
async def private_page(request: Request, user_session: int = Depends(require_login)):
    return {"msg": f"로그인된 사용자 번호: {user_session}"}


def _start_background_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    return task


@app.on_event("startup")
async def startup_event():
    await paper_store.initialize()
    _start_background_task(run_mtpond_virtual_processor())
    _start_background_task(run_paper_asset_snapshot_collector())
    return True


@app.on_event("shutdown")
async def shutdown_event():
    for task in list(background_tasks):
        task.cancel()
    if background_tasks:
        await asyncio.gather(*background_tasks, return_exceptions=True)


@app.get("/")
async def login_form(request: Request):
    if request.session.get("user_No"):
        uno = request.session.get("user_No")
        setup = await get_mtpond_db_setup(uno)
        if setup:
            return RedirectResponse(url=f"/mymtpondstat/{uno}/paper", status_code=303)
        return RedirectResponse(url=f"/mymtpondSet/{uno}", status_code=303)
    return templates.TemplateResponse("login/login.html", {"request": request})


@app.get("/initTrade/{uno}")
async def initrade(request: Request, uno: int, user_session: int = Depends(require_login)):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    usern = request.session.get("user_Name")
    return templates.TemplateResponse("trade/inittrade.html",
                                      {"request": request, "userNo": uno, "user_Name": usern})


@app.post("/loginchk")
async def login(request: Request, response: Response, uid: str = Form(...), upw: str = Form(...),
                db: AsyncSession = Depends(get_db)):
    paper_user = await paper_store.authenticate_user(uid, upw)
    if paper_user is not None:
        user_no = paper_user["userNo"]
        user_name = paper_user["userName"]
        user_role = paper_user["userRole"]
    elif await paper_store.is_user_id_hidden(uid):
        return templates.TemplateResponse(
            "login/login.html",
            {"request": request, "error": "비활성화(숨김)된 계정입니다. 관리자에게 문의하세요."},
        )
    else:
        query = text(
            "SELECT userNo, userName, userRole FROM trUser WHERE userId = :username AND userPasswd = password(:password)")
        result = await db.execute(query, {"username": uid, "password": upw})
        user = result.fetchone()
        if user is None:
            return templates.TemplateResponse(
                "login/login.html",
                {"request": request, "error": "아이디 또는 비밀번호가 올바르지 않습니다."},
            )
        queryu = text("UPDATE trUser SET lastLogin = now() WHERE userId = :username")
        await db.execute(queryu, {"username": uid})
        await db.commit()
        user_no, user_name, user_role = user[0], user[1], user[2]
        if await paper_store.is_user_hidden(user_no):
            return templates.TemplateResponse(
                "login/login.html",
                {"request": request, "error": "비활성화(숨김)된 계정입니다. 관리자에게 문의하세요."},
            )

    # 서버 세션에 사용자 ID 저장
    request.session["user_No"] = user_no
    request.session["user_Id"] = str(uid).strip()
    request.session["user_Name"] = user_name
    request.session["user_Role"] = user_role
    setup = await get_mtpond_db_setup(user_no)
    return RedirectResponse(
        url=f"/mymtpondstat/{user_no}/paper" if setup else f"/mymtpondSet/{user_no}",
        status_code=303,
    )


@app.get("/register")
async def register_form(request: Request):
    return RedirectResponse(url="/", status_code=303)


@app.post("/register")
async def register_paper_user(request: Request):
    raise HTTPException(
        status_code=403,
        detail="공개 회원가입이 비활성화되었습니다. 관리자에게 문의하세요.",
    )


async def _load_user_profile_context(
    request: Request,
    user_session: int,
    db: AsyncSession,
    error: Optional[str] = None,
    success: Optional[str] = None,
) -> Dict[str, Any]:
    paper_user = await paper_store.get_user_by_no(user_session)
    if paper_user is not None:
        user_id = paper_user["userId"]
        user_name = paper_user["userName"]
    else:
        user_id = request.session.get("user_Id") or ""
        user_name = request.session.get("user_Name") or ""
        if not user_id or not user_name:
            try:
                res = await db.execute(
                    text("SELECT userId, userName FROM trUser WHERE userNo = :uno"),
                    {"uno": user_session},
                )
                row = res.fetchone()
                if row is not None:
                    user_id = user_id or str(row[0] or "")
                    user_name = user_name or str(row[1] or "")
            except Exception:
                pass
    return {
        "request": request,
        "userNo": user_session,
        "user_No": user_session,
        "user_Id": user_id,
        "user_Name": user_name,
        "error": error,
        "success": success,
    }


@app.get("/userEdit")
async def user_edit_form(
    request: Request,
    user_session: int = Depends(require_login),
    db: AsyncSession = Depends(get_db),
):
    ctx = await _load_user_profile_context(request, user_session, db)
    return templates.TemplateResponse("login/user_edit.html", ctx)


@app.post("/userEdit")
async def user_edit_submit(
    request: Request,
    current_password: str = Form(...),
    new_password: str = Form(...),
    new_password_confirm: str = Form(...),
    user_session: int = Depends(require_login),
    db: AsyncSession = Depends(get_db),
):
    if not new_password or len(new_password) < 4:
        ctx = await _load_user_profile_context(
            request,
            user_session,
            db,
            error="새 비밀번호는 4자 이상으로 입력해 주세요.",
        )
        return templates.TemplateResponse("login/user_edit.html", ctx, status_code=400)

    if new_password != new_password_confirm:
        ctx = await _load_user_profile_context(
            request,
            user_session,
            db,
            error="새 비밀번호와 비밀번호 확인이 일치하지 않습니다.",
        )
        return templates.TemplateResponse("login/user_edit.html", ctx, status_code=400)

    try:
        updated_paper = await paper_store.change_password(
            user_session,
            current_password,
            new_password,
        )
    except ValueError as exc:
        ctx = await _load_user_profile_context(
            request,
            user_session,
            db,
            error=str(exc),
        )
        return templates.TemplateResponse("login/user_edit.html", ctx, status_code=400)

    if not updated_paper:
        check_res = await db.execute(
            text(
                "SELECT userNo FROM trUser WHERE userNo = :uno AND userPasswd = password(:current_password)"
            ),
            {"uno": user_session, "current_password": current_password},
        )
        if check_res.fetchone() is None:
            ctx = await _load_user_profile_context(
                request,
                user_session,
                db,
                error="현재 비밀번호가 올바르지 않습니다.",
            )
            return templates.TemplateResponse("login/user_edit.html", ctx, status_code=400)

        await db.execute(
            text("UPDATE trUser SET userPasswd = password(:new_password) WHERE userNo = :uno"),
            {"new_password": new_password, "uno": user_session},
        )
        await db.commit()

    ctx = await _load_user_profile_context(
        request,
        user_session,
        db,
        success="비밀번호가 성공적으로 변경되었습니다.",
    )
    return templates.TemplateResponse("login/user_edit.html", ctx)


@app.get("/api/paper-users")
async def list_paper_users(user_session: int = Depends(require_login)):
    return {"success": True, "users": await paper_store.list_users()}


@app.post("/api/paper-users")
async def api_create_paper_user(
    request: Request,
    user_session: int = Depends(require_login),
):
    payload = await request.json()
    password = str(payload.get("password") or "")
    if "password" in payload or "passwordConfirm" in payload:
        password_confirm = str(payload.get("passwordConfirm") or "")
        if not password:
            return JSONResponse({"success": False, "detail": "비밀번호를 입력해 주세요."}, status_code=400)
        if password != password_confirm:
            return JSONResponse({"success": False, "detail": "비밀번호가 일치하지 않습니다."}, status_code=400)
    else:
        password = "core2020"
    try:
        created = await paper_store.create_user(
            user_id=payload.get("userId", ""),
            password=password,
            user_name=payload.get("userName"),
            initial_capital=payload.get("initialCapital", 2000000),
            active_ver=payload.get("activeVer", 9),
        )
        return JSONResponse({"success": True, "user": created}, status_code=201)
    except ValueError as exc:
        return JSONResponse({"success": False, "detail": str(exc)}, status_code=400)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()  # 세션 삭제
    return RedirectResponse(url="/")

@app.get("/privacy")
async def privacy(request: Request):
    return templates.TemplateResponse("/privacy/privacy.html", {"request": request})


@app.post("/balanceinit/{uno}/{iniamt}")
async def init_balance(
    request: Request,
    uno: int,
    iniamt: float,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if not math.isfinite(iniamt) or not 50000 <= iniamt <= 500000000:
        raise HTTPException(status_code=422, detail="가상 시작 자금은 50,000원부터 500,000,000원까지 설정할 수 있습니다.")
    await paper_store.reset_wallet(uno, iniamt)
    return {
        "success": True,
        "mode": "PAPER",
        "initialCapital": iniamt,
        "userNo": uno,
        "user_Name": request.session.get("user_Name"),
    }


@app.get("/balance/")
async def redirect_to_my_balance(user_session: int = Depends(require_login)):
    return RedirectResponse(url=f"/balance/{user_session}", status_code=303)


@app.get("/balance/{uno}")
async def my_balance(request: Request, uno: int, user_session: int = Depends(require_login)):
    global myavgp
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        wallet_rows, coinprice = await get_current_balance(uno)
        mycoins = visible_wallet_assets(wallet_rows, coinprice)
        myavgp = await get_avg_by_coin(uno)
        print(myavgp)
    except Exception as exc:
        print("Wallet page load error:", exc)
        raise HTTPException(status_code=500, detail="Wallet data unavailable") from exc
    usern = request.session.get("user_Name")
    return templates.TemplateResponse("wallet/mywallet.html",
                                      {"request": request, "userNo": uno, "user_Name": usern, "mycoins": mycoins,
                                       "myavgp": myavgp,
                                       "coinprice": coinprice})


@app.get("/balancegraph/{uno}")
async def paper_balance_graph(
    request: Request,
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(
        "wallet/asset_history.html",
        {
            "request": request,
            "userNo": uno,
            "user_Name": request.session.get("user_Name"),
        },
    )


@app.get("/api/balancegraph/{uno}")
async def paper_balance_graph_data(
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    try:
        snapshots = await paper_store.get_asset_snapshots(uno, limit=168)
        return JSONResponse(
            {
                "success": True,
                "mode": "PAPER",
                "intervalHours": 1,
                "snapshots": snapshots,
            }
        )
    except Exception as exc:
        print(f"Paper asset history read failed for user {uno}: {exc}")
        return JSONResponse({"success": False, "reason": "server_error"}, status_code=500)


@app.get("/balancecrypto/{uno}/{coinn}")
async def my_balance(request: Request, uno: int, coinn: str, user_session: int = Depends(require_login)):
    mycoin = {}
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        mycoins = await get_current_balance(uno)
        myavgp = await get_avg_by_coin(uno)
        for coin in mycoins[0]:
            if coin[5] == coinn:
                mycoin[coin[5]] = coin[9]
                mycoin["avgPrice"] = myavgp.get(coin[5], 0)
    except Exception as e:
        print("Init Error !!", e)
        mycoin = None
    return mycoin


@app.get("/tradecenter/{uno}")
async def tradecenter(request: Request, uno: int, user_session: int = Depends(require_login)):
    global coinlist
    mycoins = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        mycoins = await get_current_balance(uno)
        coinlist = await get_krw_tickers()
    except Exception as e:
        print("Init Error !!", e)
    usern = request.session.get("user_Name")
    setkey = "paper"
    return templates.TemplateResponse("trade/mytrade.html",
                                      {"request": request, "userNo": uno, "user_Name": usern, "mycoins": mycoins[0],
                                       "coinprice": mycoins[1], "setkey": setkey, "coinlist": coinlist})


@app.post("/tradebuymarket/{uno}/{coinn}/{cprice}/{volum}")
async def tradebuymarket(
        request: Request,
        uno: int,
        coinn: str,
        cprice: float,
        volum: float,
        user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "message": "권한이 없습니다.", "redirect": "/"})
    try:
        butm = await buy_crypto(uno, coinn, cprice, volum)
        if butm:
            # 거래 성공
            return JSONResponse({"success": True, "redirect": f"/balance/{uno}"})
        else:
            # 거래 실패
            return JSONResponse({"success": False, "message": "거래 실패", "redirect": "/tradecenter"})
    except Exception as e:
        print("Error!!", e)
        return JSONResponse({"success": False, "message": "서버 오류", "redirect": "/tradecenter"})


@app.get("/restaddtradeamt/{bidamt}/{askamt}")
async def restaddtradeamt(request: Request, bidamt: int, askamt: int, db: AsyncSession = Depends(get_db)):
    try:
        act = await rest_add_trade_amt(bidamt, askamt, db)
        return JSONResponse({"success": True})
    except Exception as e:
        print("Error!!", e)
        return JSONResponse({"success": False})


@app.get("/restaddorderbookamt/{datetag}/{idxrow}/{coinn}/{bidamt}/{askamt}/{totalamt}/{amtdiff}")
async def restaddorderbookamt(request: Request, datetag: str, idxrow: int, coinn: str, bidamt: int, askamt: int,
                              totalamt: int, amtdiff: float, db: AsyncSession = Depends(get_db)):
    try:
        act = await rest_add_orderbook_amt(datetag, idxrow, coinn, bidamt, askamt, totalamt, amtdiff, db)
        print(act)
        return JSONResponse({"success": True})
    except Exception as e:
        print("Error!!", e)
        return JSONResponse({"success": False})


@app.get("/restbuymarket/{uno}/{coinn}")
async def resttradebuymarket(request: Request, uno: int, coinn: str):
    try:
        mysets = await get_trsetups(uno)
        if mysets:
            for myset in mysets:
                if myset["coinName"] == coinn and myset["useYN"] == "Y":
                    amt = myset["stepAmt"]
                    cprice = await get_current_price(coinn)
                    price = cprice[0]['trade_price']
                    volum = float(amt) / float(price)
                    executed = await rest_buy_crypto(uno, coinn, price, volum)
                    return JSONResponse({
                        "success": executed,
                        "reason": "settled" if executed else "insufficient_balance_or_trade_failed",
                    })
        return JSONResponse({"success": False, "reason": "active_setup_not_found"})
    except Exception as e:
        print("Buy Error!!", e)
        return JSONResponse({"success": False, "reason": "server_error"})


@app.get("/restbuymarketadd/{uno}/{coinn}")
async def resttradebuymarketadd(request: Request, uno: int, coinn: str):
    try:
        mysets = await get_trsetups(uno)
        if mysets:
            for myset in mysets:
                if myset["coinName"] == coinn and myset["useYN"] == "Y":
                    amt = myset["stepAmt"] / 5
                    cprice = await get_current_price(coinn)
                    price = cprice[0]['trade_price']
                    volum = float(amt) / float(price)
                    executed = await rest_buy_crypto(uno, coinn, price, volum)
                    return JSONResponse({
                        "success": executed,
                        "reason": "settled" if executed else "insufficient_balance_or_trade_failed",
                    })
        return JSONResponse({"success": False, "reason": "active_setup_not_found"})
    except Exception as e:
        print("Buy Error!!", e)
        return JSONResponse({"success": False, "reason": "server_error"})


@app.get("/restsellmarket/{uno}/{coinn}")
async def resttradesellmarket(request: Request, uno: int, coinn: str):
    try:
        mycoins = await get_current_balance(uno)
        coin_list, coin_dict = mycoins
        for mycoin in coin_list:
            if mycoin[5] == coinn:
                amt = mycoin[9]
                cprice = await get_current_price(coinn)
                price = cprice[0]['trade_price']
                volum = float(amt)
                executed = await rest_sell_crypto(uno, coinn, price, volum)
                return JSONResponse({
                    "success": executed,
                    "reason": "settled" if executed else "insufficient_coin_or_trade_failed",
                })
        return JSONResponse({"success": False, "reason": "coin_not_found"})
    except Exception as e:
        print("Sell Error!!", e)
        return JSONResponse({"success": False, "reason": "server_error"})


@app.get("/restsellcut/{uno}/{coinn}")
async def resttradesellcut(request: Request, uno: int, coinn: str):
    try:
        mycoins = await get_current_balance(uno)
        coin_list, coin_dict = mycoins
        for mycoin in coin_list:
            if mycoin[5] == coinn:
                amt = mycoin[9]
                cprice = await get_current_price(coinn)
                price = cprice[0]['trade_price']
                volum = float(amt)
                executed = await rest_cut_crypto(uno, coinn, price, volum)
                return JSONResponse({
                    "success": executed,
                    "reason": "settled" if executed else "insufficient_coin_or_trade_failed",
                })
        return JSONResponse({"success": False, "reason": "coin_not_found"})
    except Exception as e:
        print("Sell Error!!", e)
        return JSONResponse({"success": False, "reason": "server_error"})


def tuple_to_list_with_datetime(t):
    result = []
    for item in t:
        if isinstance(item, datetime):
            result.append(item.strftime("%Y-%m-%d %H:%M:%S"))
        else:
            result.append(item)
    return result


@app.get("/restwallet/{uno}")
async def restwallet(request: Request, uno: int):
    try:
        myassets = await get_current_balance(uno)
        wallet_list, wallet_dict = myassets
        wallet_list = [tuple_to_list_with_datetime(row) for row in wallet_list]

        return JSONResponse({
            "success": True,
            "data": {
                "wallet_list": wallet_list,
                "wallet_dict": wallet_dict
            }
        })
    except Exception as e:
        print("Get Balance Error!!", e)
        return JSONResponse({"success": False})


@app.get("/restsetup/{uno}")
async def restsetup(request: Request, uno: int):
    try:
        mysets = await get_trsetups(uno)
        if mysets:
            return JSONResponse({"success": True, "data": mysets})
        else:
            return JSONResponse({"success": False})
    except Exception as e:
        print("Get Setup Error!!", e)
        return JSONResponse({"success": False})


@app.post("/tradesellmarket/{uno}/{coinn}/{cprice}/{volum}")
async def tradesellmarket(request: Request, uno: int, coinn: str, cprice: float, volum: float,
                          user_session: int = Depends(require_login)):
    if uno != user_session:
        return JSONResponse({"success": False, "message": "권한이 없습니다.", "redirect": "/"})
    try:
        butm = await sell_crypto(uno, coinn, cprice, volum)
        if butm:
            # 거래 성공
            return JSONResponse({"success": True, "redirect": f"/balance/{uno}"})
        else:
            # 거래 실패
            return JSONResponse({"success": False, "message": "거래 실패", "redirect": "/tradecenter"})
    except Exception as e:
        print("Error!!", e)
        return JSONResponse({"success": False, "message": "서버 오류", "redirect": "/tradecenter"})


@app.get("/tradelogbook/{uno}")
async def tradelogbook(request: Request, uno: int, user_session: int = Depends(require_login)):
    mycoins = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        mycoins = await get_current_balance(uno)
    except Exception as e:
        print("Init Error !!", e)
    usern = request.session.get("user_Name")
    setkey = "paper"
    return templates.TemplateResponse("trade/tradelog.html",
                                      {"request": request, "userNo": uno, "user_Name": usern, "mycoins": mycoins[0],
                                       "coinprice": mycoins[1], "setkey": setkey})


@app.get("/gettradelog/{uno}/{coinn}")
async def gettradelog(
    request: Request,
    uno: int,
    coinn: str,
    user_session: int = Depends(require_login),
):
    mylogs = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        mylogs = await get_logbook(uno, coinn)
        print(mylogs)
        return JSONResponse({"success": True, "data": mylogs})
    except Exception as e:
        print("Get Log Error !!", e)


@app.get("/api/tradelog/daily/{uno}")
async def get_daily_trade_log(
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return JSONResponse({"success": False, "reason": "unauthorized"}, status_code=403)
    try:
        trades = await paper_store.get_ledger(uno)
        daily = calculate_daily_trade_summary(trades)
        return JSONResponse({"success": True, "mode": "PAPER", "daily": daily})
    except Exception as exc:
        print(f"Daily trade log error for user {uno}: {exc}")
        return JSONResponse({"success": False, "reason": "server_error"}, status_code=500)


@app.get("/hotcoin_list/{uno}")
async def hotcoinlist(request: Request, uno: int, user_session: int = Depends(require_login),
                      db: AsyncSession = Depends(get_db)):
    orderbooks = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    usern = request.session.get("user_Name")
    setkey = "paper"
    try:
        orderbooks = await get_hotcoins(request, db)
        hotamt = await get_hotamt(request, db)
        gettime = orderbooks[0][8]
        nowtt = datetime.now()
        diff = nowtt - gettime
        days = diff.days
        hours = diff.seconds // 3600
        minutes = (diff.seconds % 3600) // 60
        seconds = diff.seconds % 60
        time_diff = f"{days}일 {hours}시간 {minutes}분 {seconds}초 "
        is_reloadable = "Y" if diff.total_seconds() > 10800 else "N" # 3시간
        trsetups = await get_trsetups(uno)
        return templates.TemplateResponse(
            "/trade/hotcoinlist.html",
            {
                "request": request,
                "userNo": uno,
                "userName": usern,
                "setkey": setkey,
                "orderbooks": orderbooks,
                "time_diff": time_diff,
                "trsetups": trsetups,
                "reloadable": is_reloadable,
                "hotamt": hotamt,
            }
        )
    except Exception as e:
        print("Get Hotcoins Error !!", e)



@app.get("/tradestatus/{uno}")
async def tradestatus(request: Request, uno: int, user_session: int = Depends(require_login)):
    global coinlist
    mycoins = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        mycoins = await get_current_balance(uno)
        coinlist = await get_krw_tickers()
    except Exception as e:
        print("Init Error !!", e)
    usern = request.session.get("user_Name")
    setkey = "paper"
    return templates.TemplateResponse("trade/tradestat.html",
                                      {"request": request, "userNo": uno, "user_Name": usern, "mycoins": mycoins[0],
                                       "coinprice": mycoins[1], "setkey": setkey, "coinlist": coinlist})


@app.get("/tradetrend")
async def get_tradetrend():
    return {}


@app.get("/tradesignal")
async def get_tradesignal(request: Request):
    usern = request.session.get("user_Name")
    uno = request.session.get("user_No")
    return templates.TemplateResponse("trade/tradetrend.html",
                                      {"request": request, "userNo": uno, "user_Name": usern, })


@app.get("/tsignal/{coinn}", response_class=HTMLResponse)
async def tsignal(coinn: str):
    bulbs_html = ""
    style = """
    <style>
    .signal-bulb {
    display: inline-block;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    margin: 0 2px;
    text-align: center;
    line-height: 15px;   /* 폰트와 동일하게 */
    font-weight: bold;
    font-size: 15px;     /* 폰트와 동일하게 */
    vertical-align: middle;
    position: relative;
    }
    .signal-bulb .tf-label {
    display: block;
    font-size: 9px;
    color: #333;
    font-weight: normal;
    line-height: 12px;
    margin-top: -4px;
    }
    .signal-bulb.black { background: #222; color: #fff;}
    .signal-bulb.red { background: #e7505a; }
    .signal-bulb.orange { background: #f7ca18; color: #333;}
    .signal-bulb.green { background: #26c281; }
    </style>
    """
    return style + bulbs_html


@app.websocket("/ws/coinprice/{coinn}")
async def coin_price_ws(websocket: WebSocket, coinn: str, db: AsyncSession = Depends(get_db)):
    await websocket.accept()
    try:
        async for current_price in upbit_ws_price_stream(coinn):
            await websocket.send_json({"coinn": coinn, "current_price": current_price})
    except WebSocketDisconnect:
        print(f"WebSocket disconnected: coin {coinn}")
    except Exception as e:
        print("WebSocket Error:", e)


async def upbit_ws_price_stream(market: str):
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_data = [{
        "ticket": "test",
    }, {
        "type": "ticker",
        "codes": [market],
        "isOnlyRealtime": True
    }]
    async with websockets.connect(uri, ping_interval=60) as websocket:
        await websocket.send(json.dumps(subscribe_data))
        while True:
            data = await websocket.recv()
            parsed = json.loads(data)
            yield parsed['trade_price']  # 실시간 체결가


@app.get("/tradesetup/{uno}")
async def get_tradesetup(request: Request, uno: int, user_session: int = Depends(require_login)):
    global coinlist
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        setups = await get_trsetups(uno)
        mycoins = await get_current_balance(uno)
        coinlist = await get_krw_tickers()
        usern = request.session.get("user_Name")
        setkey = "paper"

        return templates.TemplateResponse("trade/tradesetup.html", {
            "request": request,
            "userNo": uno,
            "user_Name": usern,
            "mycoins": mycoins[0],
            "coinprice": mycoins[1],
            "setkey": setkey,
            "coinlist": coinlist,
            "setups": setups
        })
    except Exception as e:
        print("Init Error !!", e)
        return templates.TemplateResponse(
            "trade/tradesetup.html",
            {
                "request": request,
                "userNo": uno,
                "user_Name": usern,
                "mycoins": [],
                "coinprice": {},
                "setkey": setkey,
                "coinlist": [],
                "setups": []
            })


@app.post("/setuponoff/{setupno}/{onoff}/{uno}")
async def update_setuponoff(
    uno: int,
    setupno: int,
    onoff: str,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    if onoff not in ("Y", "N"):
        raise HTTPException(status_code=400, detail="사용 여부는 Y 또는 N 이어야 합니다.")
    if not await paper_store.update_strategy_setup(uno, setupno, onoff):
        raise HTTPException(status_code=404, detail="가상 전략 설정을 찾을 수 없습니다.")
    return RedirectResponse(url=f"/tradesetup/{uno}", status_code=303)


@app.post("/setupdel/{setupno}/{uno}")
async def update_setupdel(
    uno: int,
    setupno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    if not await paper_store.delete_strategy_setup(uno, setupno):
        raise HTTPException(status_code=404, detail="가상 전략 설정을 찾을 수 없습니다.")
    return RedirectResponse(url=f"/tradesetup/{uno}", status_code=303)


@app.post("/insertsetup/{uno}/{coinn}/{setamont}")
async def insert_setup(
    uno: int,
    coinn: str,
    setamont: float,
    user_session: int = Depends(require_login),
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    try:
        await paper_store.insert_strategy_setup(uno, coinn, setamont)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return RedirectResponse(url=f"/tradesetup/{uno}", status_code=303)


UPBIT_CANDLE_URL = "https://api.upbit.com/v1/candles/seconds"
MARKET = "KRW-WCT"


async def fetch_latest_candle():
    async with httpx.AsyncClient() as client:
        params = {"market": MARKET, "count": 1}
        response = await client.get(UPBIT_CANDLE_URL, params=params)
        response.raise_for_status()
        return response.json()[0]


async def fetch_latest_candle():
    async with httpx.AsyncClient() as client:
        params = {"market": MARKET, "count": 1}
        response = await client.get(UPBIT_CANDLE_URL, params=params)
        response.raise_for_status()
        return response.json()[0]


@app.get("/ws-chart", response_class=HTMLResponse)
async def get_chart(request: Request):
    return templates.TemplateResponse("chart.html", {"request": request})


@app.websocket("/ws/upbit-candle")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            candle = await fetch_latest_candle()
            data = {
                "timestamp": candle["candle_date_time_kst"],
                "open": candle["opening_price"],
                "high": candle["high_price"],
                "low": candle["low_price"],
                "close": candle["trade_price"],
                "volume": candle["candle_acc_trade_volume"]
            }
            await websocket.send_text(json.dumps(data))
            await asyncio.sleep(5)
    except Exception as e:
        print("WebSocket 종료:", e)
    finally:
        await websocket.close()


@app.get("/hotcoin_reload/{uno}")
async def hotcoin_reload(uno: int, request: Request):
    # (로그인 체크 등 필요하다면 추가)
    result = await get_new_orderbook_and_save()
    if result:
        # 리로드 성공 시 리스트로 리다이렉트
        return RedirectResponse(url=f"/hotcoin_list/{uno}", status_code=303)
    else:
        # 실패 시 에러 페이지 혹은 메시지
        return RedirectResponse(url=f"/hotcoin_list/{uno}?error=reload_failed", status_code=303)


@app.get("/rest_add_predict/{dateTag}/{coinName}/{avgUprate}/{avgDownrate}/{currentPrice}/{predictA}/{predictB}/{predictC}/{predictD}/{rateA}/{rateB}/{rateC}/{rateD}/{intv}")
async def rest_add_predict(request:Request,dateTag:str,coinName:str,avgUprate:float,avgDownrate:float,currentPrice:float,predictA:float,predictB:float,predictC:float,predictD:float,rateA:float,rateB:float,rateC:float,rateD:float,intv:str, db: AsyncSession = Depends(get_db)):
    result = await rest_predict(dateTag,coinName,avgUprate,avgDownrate,currentPrice,predictA,predictB,predictC,predictD,rateA,rateB,rateC,rateD,intv, db)
    if result:
        return True
    else:
        return False


@app.get("/predict_list/{uno}")
async def predictlist(request: Request, uno: int, user_session: int = Depends(require_login),
                      db: AsyncSession = Depends(get_db)):
    predicts = None
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    usern = request.session.get("user_Name")
    setkey = "paper"
    try:
        predicts = await get_predicts(request, db)
        gettime = predicts[0][15]
        nowtt = datetime.now()
        diff = nowtt - gettime
        days = diff.days
        hours = diff.seconds // 3600
        minutes = (diff.seconds % 3600) // 60
        seconds = diff.seconds % 60
        time_diff = f"{days}일 {hours}시간 {minutes}분 {seconds}초 "
        return templates.TemplateResponse(
            "/trade/predictlist.html",
            {
                "request": request,
                "userNo": uno,
                "userName": usern,
                "setkey": setkey,
                "predicts": predicts,
                "time_diff": time_diff,
            }
        )
    except Exception as e:
        print("Get Hotcoins Error !!", e)

@app.get("/phapp/mlogin/{phoneno}/{passwd}")
async def mlogin(phoneno: str,passwd:str, db: AsyncSession = Depends(get_db)):
    try:
        query = text("SELECT userNo, userName from trUser where userId = :phoneno and userPasswd = PASSWORD(:passwd)")
        result = await db.execute(query, {"phoneno": phoneno, "passwd": passwd})
        rows = result.fetchone()
        if rows is None:
            return {"error": "No data found for the given data."}
        result = {"userno": rows[0], "username": rows[1], "setupkey": "paper"}
    except:
        print("mLogin error")
    finally:
        return result

@app.get("/phapp/hotcoinlist")
async def hotcoins(db: AsyncSession = Depends(get_db)):
    try:
        query = text("SELECT * FROM orderbookAmt where dateTag = (select max(dateTag) from orderbookAmt)")
        result = await db.execute(query)
        rows = result.fetchall()
        orderbooks = [
            {
                "dateTag":row[1],
                "idxRow":row[2],
                "coinName":row[3],
                "bidAmt":row[4],
                "askAmt":row[5],
                "totalAmt":row[6],
                "amtDiff":row[7]
            }
            for row in rows
        ]
        return orderbooks
    except Exception as e:
        print("Get Hotcoins Error !!", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/phapp/tradelog/{uno}")
async def tradelog(uno: int):
    try:
        return await paper_store.get_ledger(uno)
    except Exception as exc:
        print(f"Paper trade history read failed for user {uno}: {exc}")
        return []

@app.get("/phapp/tradesetup/{uno}")
async def phapp_tradesetup(uno: int):
    try:
        setups = await paper_store.get_strategy_setups(uno)
        wallet_rows = await paper_store.get_wallet(uno)
        mycoins = [{
            "changeType": row[2],
            "currency": row[5],
            "unitPrice": row[3],
            "inAmt": row[4],
            "outAmt": row[6],
            "remainAmt": row[9],
            "regDate": row[7],
        } for row in wallet_rows]
        cprices = await get_current_prices()
        return setups, mycoins, cprices
    except Exception as e:
        print("Init Error !!", e)


async def _safe_get_price_map() -> Dict[str, float]:
    try:
        items = await get_current_prices()
        return {
            item["market"]: float(item["trade_price"])
            for item in items
            if item.get("market") and item.get("trade_price") is not None
        }
    except Exception as exc:
        print(f"Price fetch fallback triggered: {exc}")
        return {}


async def _enrich_admin_user_names(users: List[Dict[str, Any]]) -> None:
    missing_nos = [
        int(user["userNo"])
        for user in users
        if str(user.get("userId", "")).startswith("user-")
    ]
    if not missing_nos:
        return
    try:
        async def _query():
            async with async_session() as session:
                placeholders = ", ".join(f":u{i}" for i in range(len(missing_nos)))
                params = {f"u{i}": uno for i, uno in enumerate(missing_nos)}
                result = await session.execute(
                    text(
                        f"SELECT userNo, userId, userName, userRole FROM trUser WHERE userNo IN ({placeholders})"
                    ),
                    params,
                )
                return result.fetchall()

        rows = await asyncio.wait_for(_query(), timeout=1.5)
        by_no = {
            int(row[0]): {
                "userId": str(row[1]),
                "userName": str(row[2]),
                "userRole": str(row[3]),
            }
            for row in rows
        }
        for user in users:
            info = by_no.get(int(user["userNo"]))
            if info:
                user.update(info)
    except Exception as exc:
        print(f"Optional trUser name lookup skipped: {exc}")


async def _build_admin_user_payload(
    user: Dict[str, Any],
    price_map: Mapping[str, float],
    include_details: bool = False,
) -> Dict[str, Any]:
    uno = int(user["userNo"])
    raw_setup = dict(user.get("setup") or DEFAULT_SETUP)
    active_ver = int(raw_setup.get("activeVer") or 7)
    if active_ver not in SUPPORTED_ENGINE_VERSIONS:
        active_ver = 7
    raw_setup["activeVer"] = active_ver
    raw_setup["strategyParams"] = get_strategy_params(active_ver, raw_setup)

    wallet_rows = await paper_store.get_wallet(uno)
    avg_prices = await paper_store.get_average_prices(uno)
    trades = await paper_store.get_ledger(uno)
    pending_orders = await get_pending_paper_sell_orders(uno)

    initial_capital = await paper_store.get_initial_capital(uno)
    if initial_capital is None:
        initial_capital = float(raw_setup.get("initialCapital") or DEFAULT_SETUP["initialCapital"])

    metrics = calculate_paper_metrics(trades, price_map, initial_capital)

    cash_krw = 0.0
    coin_value_krw = 0.0
    coin_cost_krw = 0.0
    holdings_list: List[Dict[str, Any]] = []

    for row in wallet_rows:
        currency = str(row[5])
        balance = float(row[9] or 0)
        if currency == "KRW":
            cash_krw += balance
            holdings_list.append(
                {
                    "currency": "KRW",
                    "balance": round(balance, 2),
                    "avgPrice": 1.0,
                    "currentPrice": 1.0,
                    "buyValueKrw": round(balance, 2),
                    "evalValueKrw": round(balance, 2),
                    "profitKrw": 0.0,
                    "profitPct": 0.0,
                }
            )
            continue

        avg_price = float(avg_prices.get(currency, 0) or 0)
        current_price = float(price_map.get(currency, 0) or 0)
        eval_value = balance * current_price if current_price > 0 else balance * avg_price
        buy_value = balance * avg_price
        if not math.isfinite(eval_value) or math.floor(eval_value + 0.5) <= 0:
            continue

        coin_value_krw += eval_value
        coin_cost_krw += buy_value
        profit_krw = eval_value - buy_value
        profit_pct = (profit_krw / buy_value * 100.0) if buy_value > 0 else 0.0
        holdings_list.append(
            {
                "currency": currency,
                "balance": round(balance, 8),
                "avgPrice": round(avg_price, 8),
                "currentPrice": round(current_price, 8),
                "buyValueKrw": round(buy_value, 2),
                "evalValueKrw": round(eval_value, 2),
                "profitKrw": round(profit_krw, 2),
                "profitPct": round(profit_pct, 2),
            }
        )

    total_krw = cash_krw + coin_value_krw
    total_cost_krw = cash_krw + coin_cost_krw
    for item in holdings_list:
        item["weightPct"] = round(
            (item["evalValueKrw"] / total_krw * 100.0) if total_krw > 0 else 0.0,
            2,
        )
    holdings_list.sort(
        key=lambda item: (0 if item["currency"] == "KRW" else 1, -item["evalValueKrw"])
    )

    total_profit = total_krw - initial_capital
    return_pct = (total_profit / initial_capital * 100.0) if initial_capital > 0 else 0.0
    holding_coin_count = sum(1 for item in holdings_list if item["currency"] != "KRW")

    summary = {
        "initialCapital": round(initial_capital, 2),
        "cashKrw": round(cash_krw, 2),
        "coinValueKrw": round(coin_value_krw, 2),
        "coinCostKrw": round(coin_cost_krw, 2),
        "totalKrw": round(total_krw, 2),
        "totalCostKrw": round(total_cost_krw, 2),
        "totalProfit": round(total_profit, 2),
        "returnPct": round(return_pct, 2),
        "realizedProfit": round(float(metrics.get("realizedProfit", 0) or 0), 2),
        "unrealizedProfit": round(float(metrics.get("unrealizedProfit", 0) or 0), 2),
        "totalFee": round(float(metrics.get("totalFee", 0) or 0), 2),
        "netProfit": round(float(metrics.get("netProfit", 0) or 0), 2),
        "buyCount": int(metrics.get("buyCount", 0) or 0),
        "sellCount": int(metrics.get("sellCount", 0) or 0),
        "winCount": int(metrics.get("winCount", 0) or 0),
        "lossCount": int(metrics.get("lossCount", 0) or 0),
        "winRate": round(float(metrics.get("winRate", 0) or 0), 2),
        "holdingCount": holding_coin_count,
        "pendingOrderCount": len(pending_orders),
    }

    payload: Dict[str, Any] = {
        "userNo": uno,
        "userId": user.get("userId", f"user-{uno}"),
        "userName": user.get("userName", f"사용자 #{uno}"),
        "userRole": user.get("userRole", "PAPER"),
        "hasSetup": bool(user.get("hasSetup", True)),
        "updatedAt": user.get("updatedAt"),
        "isHidden": bool(user.get("isHidden")),
        "hiddenAt": user.get("hiddenAt"),
        "setup": raw_setup,
        "summary": summary,
    }

    if include_details:
        snapshots = await paper_store.get_asset_snapshots(uno, limit=168)
        daily_trades = calculate_daily_trade_summary(trades)
        payload["holdings"] = holdings_list
        payload["pendingOrders"] = pending_orders
        payload["metrics"] = metrics
        payload["snapshots"] = snapshots
        payload["liveSnapshot"] = {
            "capturedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "totalKrw": round(total_krw, 2),
            "cashKrw": round(cash_krw, 2),
            "costKrw": round(total_cost_krw, 2),
            "granularity": "live",
        }
        payload["dailyTrades"] = daily_trades

    return payload


def _is_djkim_admin(request: Request) -> bool:
    user_id = str(request.session.get("user_Id") or "").strip().lower()
    user_name = str(request.session.get("user_Name") or "").strip().lower()
    return user_id == "djkim" or user_name == "djkim"


@app.get("/admin/users")
async def admin_users_page(
    request: Request,
    user_session: int = Depends(require_login),
):
    if not _is_djkim_admin(request):
        raise HTTPException(status_code=403, detail="djkim 관리자만 접근할 수 있습니다.")
    return templates.TemplateResponse(
        "admin/users_overview.html",
        {
            "request": request,
            "userNo": user_session,
            "user_No": user_session,
            "user_Name": request.session.get("user_Name"),
        },
    )


@app.get("/api/admin/overview")
async def admin_overview():
    all_users = await paper_store.list_admin_users(include_hidden=True)
    await _enrich_admin_user_names(all_users)
    price_map = await _safe_get_price_map()

    visible_users = [u for u in all_users if not u.get("isHidden")]
    hidden_users = [u for u in all_users if u.get("isHidden")]

    user_payloads, hidden_payloads = await asyncio.gather(
        asyncio.gather(
            *[_build_admin_user_payload(user, price_map, include_details=False) for user in visible_users]
        ),
        asyncio.gather(
            *[_build_admin_user_payload(user, price_map, include_details=False) for user in hidden_users]
        ),
    )
    user_payloads = list(user_payloads)
    hidden_payloads = list(hidden_payloads)

    total_initial = sum(u["summary"]["initialCapital"] for u in user_payloads)
    total_krw = sum(u["summary"]["totalKrw"] for u in user_payloads)
    total_cash = sum(u["summary"]["cashKrw"] for u in user_payloads)
    total_coin = sum(u["summary"]["coinValueKrw"] for u in user_payloads)
    total_profit = total_krw - total_initial
    total_return_pct = (total_profit / total_initial * 100.0) if total_initial > 0 else 0.0
    active_count = sum(1 for u in user_payloads if str(u["setup"].get("activeYN", "N")).upper() == "Y")

    return {
        "success": True,
        "mode": "PAPER_ADMIN",
        "serverTime": datetime.now().astimezone().isoformat(timespec="seconds"),
        "supportedVersions": list(SUPPORTED_ENGINE_VERSIONS),
        "defaultStrategyParams": DEFAULT_VERSION_STRATEGY_PARAMS,
        "totals": {
            "userCount": len(user_payloads),
            "activeCount": active_count,
            "stoppedCount": len(user_payloads) - active_count,
            "totalInitialCapital": round(total_initial, 2),
            "totalKrw": round(total_krw, 2),
            "totalCashKrw": round(total_cash, 2),
            "totalCoinValueKrw": round(total_coin, 2),
            "totalProfit": round(total_profit, 2),
            "totalReturnPct": round(total_return_pct, 2),
        },
        "users": user_payloads,
        "hiddenCount": len(hidden_payloads),
        "hiddenUsers": hidden_payloads,
    }


@app.get("/api/admin/users/{uno}")
async def admin_user_detail(uno: int):
    users = await paper_store.list_admin_users(include_hidden=True)
    target = next((u for u in users if int(u["userNo"]) == uno), None)
    if target is None:
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")
    await _enrich_admin_user_names([target])
    price_map = await _safe_get_price_map()
    detail = await _build_admin_user_payload(target, price_map, include_details=True)
    return {
        "success": True,
        "mode": "PAPER_ADMIN",
        "serverTime": datetime.now().astimezone().isoformat(timespec="seconds"),
        "supportedVersions": list(SUPPORTED_ENGINE_VERSIONS),
        "defaultStrategyParams": DEFAULT_VERSION_STRATEGY_PARAMS,
        "user": detail,
    }


@app.post("/api/admin/users/{uno}/status")
async def admin_update_user_status(uno: int, request: Request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="유효한 JSON 요청 본문이 필요합니다.")

    current = await get_mtpond_db_setup(uno)
    if current is None:
        users = await paper_store.list_admin_users()
        if not any(int(u["userNo"]) == uno for u in users):
            raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")
        current = await paper_store.save_setup(uno, dict(DEFAULT_SETUP))

    allowed_flags = ("activeYN", "martinYN", "stopYN", "stopAutoYN")
    updated = dict(current)
    changed = False
    for flag in allowed_flags:
        if flag in payload and payload[flag] is not None:
            val = str(payload[flag]).strip().upper()
            if val not in ("Y", "N"):
                raise HTTPException(status_code=400, detail=f"{flag} 값은 Y 또는 N 이어야 합니다.")
            updated = await paper_store.update_setting(uno, flag, val) or updated
            changed = True

    if not changed:
        raise HTTPException(status_code=400, detail="변경할 상태 필드가 없습니다.")

    active_ver = int(updated.get("activeVer") or 7)
    if active_ver not in SUPPORTED_ENGINE_VERSIONS:
        active_ver = 7
    updated["strategyParams"] = get_strategy_params(active_ver, updated)
    return {
        "success": True,
        "mode": "PAPER_ADMIN",
        "userNo": uno,
        "setup": updated,
    }


@app.put("/api/admin/users/{uno}/setup")
@app.post("/api/admin/users/{uno}/setup")
async def admin_save_user_setup(uno: int, request: Request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="유효한 JSON 요청 본문이 필요합니다.")

    current = await get_mtpond_db_setup(uno) or dict(DEFAULT_SETUP)
    try:
        active_ver = int(payload.get("activeVer", current.get("activeVer", 7)))
        init_amount = float(str(payload.get("initAmt", current["initAmt"])).replace(",", ""))
        add_amount = float(str(payload.get("addAmt", current["addAmt"])).replace(",", ""))
        limit_amount = float(str(payload.get("limitAmt", current["limitAmt"])).replace(",", ""))
        min_margin = float(str(payload.get("minMargin", current["minMargin"])).replace(",", ""))
        loss_cut = float(str(payload.get("lcRate", current["lcRate"])).replace(",", ""))
        max_coins = int(payload.get("maxCoincnt", current["maxCoincnt"]))
        initial_capital = float(
            str(payload.get("initialCapital", current["initialCapital"])).replace(",", "")
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="매매 설정 값이 올바르지 않습니다.") from exc

    if active_ver not in SUPPORTED_ENGINE_VERSIONS:
        raise HTTPException(status_code=422, detail="현재 시뮬레이터는 1~11버전 엔진을 지원합니다.")
    if not 10000 <= init_amount <= 100000000:
        raise HTTPException(status_code=422, detail="시작 매수 금액은 10,000원 ~ 100,000,000원 범위여야 합니다.")
    if not 10000 <= add_amount <= 200000000:
        raise HTTPException(status_code=422, detail="추가 매수 금액은 10,000원 ~ 200,000,000원 범위여야 합니다.")
    if not 50000 <= limit_amount <= 500000000:
        raise HTTPException(status_code=422, detail="코인당 총 투자 예산은 50,000원 ~ 500,000,000원 범위여야 합니다.")
    if not 1 <= max_coins <= 30:
        raise HTTPException(status_code=422, detail="최대 매수 코인 수는 1부터 30까지 설정할 수 있습니다.")
    if not 50000 <= initial_capital <= 500000000:
        raise HTTPException(status_code=422, detail="가상 시작 자금은 50,000원부터 500,000,000원까지 설정할 수 있습니다.")
    if not math.isfinite(min_margin) or min_margin < 0:
        raise HTTPException(status_code=422, detail="최소 익절 목표율을 확인해 주세요.")
    if not math.isfinite(loss_cut) or not -10 <= loss_cut <= -1:
        raise HTTPException(status_code=422, detail="손절 설정치는 -10%부터 -1%까지 설정할 수 있습니다.")

    def _yn(key: str) -> str:
        val = str(payload.get(key, current.get(key, "N"))).strip().upper()
        if val not in ("Y", "N"):
            raise HTTPException(status_code=422, detail=f"{key} 값은 Y 또는 N 이어야 합니다.")
        return val

    raw_strategy = payload.get("strategyParams")
    if raw_strategy is None:
        raw_strategy = current.get("strategyParams") or {}
    normalized_strategy_params = get_strategy_params(
        active_ver,
        {"strategyParams": raw_strategy if isinstance(raw_strategy, dict) else {}},
    )

    saved = await paper_store.save_setup(
        uno,
        {
            "activeYN": _yn("activeYN"),
            "initAmt": init_amount,
            "addAmt": add_amount,
            "limitAmt": limit_amount,
            "minMargin": min_margin,
            "lcRate": loss_cut,
            "maxCoincnt": max_coins,
            "martinYN": _yn("martinYN"),
            "stopYN": _yn("stopYN"),
            "stopAutoYN": _yn("stopAutoYN"),
            "activeVer": active_ver,
            "initialCapital": initial_capital,
            "strategyParams": normalized_strategy_params,
        },
    )
    saved["strategyParams"] = get_strategy_params(active_ver, saved)
    return {
        "success": True,
        "mode": "PAPER_ADMIN",
        "userNo": uno,
        "setup": saved,
    }


@app.post("/api/admin/users")
async def admin_create_paper_user(request: Request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="유효한 JSON 요청 본문이 필요합니다.")
    if "password" in payload or "passwordConfirm" in payload:
        password = str(payload.get("password") or "")
        password_confirm = str(payload.get("passwordConfirm") or "")
        if not password:
            raise HTTPException(status_code=400, detail="비밀번호를 입력해 주세요.")
        if password != password_confirm:
            raise HTTPException(status_code=400, detail="비밀번호가 일치하지 않습니다.")
    else:
        password = "core2020"
    try:
        initial_capital = float(payload.get("initialCapital", 2000000))
        active_ver = int(payload.get("activeVer", 9))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="초기 자금 또는 버전 값이 올바르지 않습니다.") from exc
    if not 50000 <= initial_capital <= 500000000:
        raise HTTPException(status_code=422, detail="초기 자금은 50,000원 ~ 500,000,000원 사이여야 합니다.")
    if active_ver not in SUPPORTED_ENGINE_VERSIONS:
        raise HTTPException(status_code=422, detail="지원하지 않는 엔진 버전입니다.")

    try:
        created = await paper_store.create_user(
            user_id=payload.get("userId", ""),
            password=password,
            user_name=payload.get("userName"),
            initial_capital=initial_capital,
            active_ver=active_ver,
        )
        return JSONResponse({"success": True, "user": created}, status_code=201)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/admin/users/{uno}/reset")
async def admin_reset_user_wallet(uno: int, request: Request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="유효한 JSON 요청 본문이 필요합니다.")
    current = await get_mtpond_db_setup(uno)
    if current is None:
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")
    try:
        initial_capital = float(payload.get("initialCapital", current.get("initialCapital", 2000000)))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="초기 자금 값이 올바르지 않습니다.") from exc
    if not math.isfinite(initial_capital) or not 50000 <= initial_capital <= 500000000:
        raise HTTPException(status_code=422, detail="가상 시작 자금은 50,000원 ~ 500,000,000원 범위여야 합니다.")
    await paper_store.reset_wallet(uno, initial_capital)
    return {
        "success": True,
        "mode": "PAPER_ADMIN",
        "userNo": uno,
        "initialCapital": initial_capital,
    }


@app.post("/api/admin/users/{uno}/hide")
async def admin_hide_user(uno: int):
    users = await paper_store.list_admin_users(include_hidden=True)
    if not any(int(u["userNo"]) == uno for u in users):
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")
    state = await paper_store.hide_user(uno)
    return {"success": True, "mode": "PAPER_ADMIN", **state}


@app.post("/api/admin/users/{uno}/restore")
async def admin_restore_user(uno: int):
    users = await paper_store.list_admin_users(include_hidden=True)
    if not any(int(u["userNo"]) == uno for u in users):
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")
    state = await paper_store.restore_user(uno)
    return {"success": True, "mode": "PAPER_ADMIN", **state}


@app.get("/api/admin/users/{uno}/archives")
async def admin_list_user_archives(uno: int):
    archives = await paper_store.list_trade_archives(uno)
    return {"success": True, "mode": "PAPER_ADMIN", "userNo": uno, "archives": archives}


@app.get("/api/admin/users/{uno}/archives/{archive_id}")
async def admin_get_user_archive(uno: int, archive_id: int):
    archive = await paper_store.get_trade_archive(uno, archive_id)
    if archive is None:
        raise HTTPException(status_code=404, detail="보관된 매매 기록을 찾을 수 없습니다.")
    return {"success": True, "mode": "PAPER_ADMIN", "archive": archive}


@app.get("/api/paper-archives/{uno}")
async def list_my_paper_archives(
    request: Request,
    uno: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session and not _is_djkim_admin(request):
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    archives = await paper_store.list_trade_archives(uno)
    return {"success": True, "userNo": uno, "archives": archives}


@app.get("/api/paper-archives/{uno}/{archive_id}")
async def get_my_paper_archive(
    request: Request,
    uno: int,
    archive_id: int,
    user_session: int = Depends(require_login),
):
    if uno != user_session and not _is_djkim_admin(request):
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    archive = await paper_store.get_trade_archive(uno, archive_id)
    if archive is None:
        raise HTTPException(status_code=404, detail="보관된 매매 기록을 찾을 수 없습니다.")
    return {"success": True, "archive": archive}
