from collections import defaultdict


def _consume_fifo_lots(lots, coin, price, out_amount):
    remaining = out_amount
    trade_profit = 0.0
    while remaining > 1e-12 and lots[coin]:
        lot = lots[coin][0]
        matched = min(remaining, lot["volume"])
        trade_profit += matched * (price - lot["price"])
        lot["volume"] -= matched
        remaining -= matched
        if lot["volume"] <= 1e-12:
            lots[coin].pop(0)
    return trade_profit


def calculate_paper_metrics(trades, current_prices, initial_capital=None):
    lots = defaultdict(list)
    realized_profit = 0.0
    unrealized_profit = 0.0
    total_fees = 0.0
    buy_count = 0
    sell_count = 0
    winning_trades = 0
    losing_trades = 0

    for trade in sorted(trades, key=lambda item: item["regDate"]):
        change_type = str(trade["changeType"])
        trade_type = change_type.split("-", 1)[0]
        coin = trade["currency"]
        price = float(trade["unitPrice"] or 0)
        in_amount = float(trade["inAmt"] or 0)
        out_amount = float(trade["outAmt"] or 0)

        if coin == "KRW" or trade_type not in ("BUY", "SELL", "CUT"):
            continue

        gross_amount = in_amount * price if trade_type == "BUY" else out_amount * price
        fee = gross_amount * 0.0005
        total_fees += fee

        if trade_type == "BUY":
            buy_count += 1
            lots[coin].append({"volume": in_amount, "price": price})
            continue

        sell_count += 1
        trade_profit = _consume_fifo_lots(lots, coin, price, out_amount)

        realized_profit += trade_profit
        if trade_profit > 0:
            winning_trades += 1
        elif trade_profit < 0:
            losing_trades += 1

    holdings = {}
    for coin, coin_lots in lots.items():
        volume = sum(lot["volume"] for lot in coin_lots)
        if volume <= 1e-12:
            continue
        average_cost = sum(lot["volume"] * lot["price"] for lot in coin_lots) / volume
        market_price = float(current_prices.get(coin, 0) or 0)
        market_value = volume * market_price
        unrealized_profit += market_value - volume * average_cost
        holdings[coin] = {
            "volume": round(volume, 12),
            "averageCost": round(average_cost, 8),
            "marketPrice": round(market_price, 8),
            "marketValue": round(market_value, 8),
        }

    completed_trades = winning_trades + losing_trades
    win_rate = (winning_trades / completed_trades * 100) if completed_trades else 0.0

    return {
        "initialCapital": round(float(initial_capital or 0), 8),
        "buyCount": buy_count,
        "sellCount": sell_count,
        "winCount": winning_trades,
        "lossCount": losing_trades,
        "winRate": round(win_rate, 4),
        "totalFee": round(total_fees, 8),
        "realizedProfit": round(realized_profit, 8),
        "unrealizedProfit": round(unrealized_profit, 8),
        "netProfit": round(realized_profit + unrealized_profit - total_fees, 8),
        "holdings": holdings,
    }


def calculate_daily_trade_summary(trades):
    lots = defaultdict(list)
    days = {}

    for trade in sorted(trades, key=lambda item: item["regDate"]):
        change_type = str(trade["changeType"])
        trade_type = change_type.split("-", 1)[0]
        coin = trade["currency"]
        price = float(trade["unitPrice"] or 0)
        in_amount = float(trade["inAmt"] or 0)
        out_amount = float(trade["outAmt"] or 0)

        if coin == "KRW" or trade_type not in ("BUY", "SELL", "CUT"):
            continue

        reg_date = str(trade.get("regDate") or "")
        day_key = reg_date[:10] or "unknown"
        day = days.setdefault(
            day_key,
            {
                "date": day_key,
                "buyCount": 0,
                "sellCount": 0,
                "winCount": 0,
                "lossCount": 0,
                "buyAmount": 0.0,
                "sellAmount": 0.0,
                "realizedProfit": 0.0,
                "totalFee": 0.0,
                "netProfit": 0.0,
                "items": {},
                "trades": [],
            },
        )
        coin_item = day["items"].setdefault(
            coin,
            {
                "market": coin,
                "buyCount": 0,
                "sellCount": 0,
                "winCount": 0,
                "lossCount": 0,
                "buyAmount": 0.0,
                "sellAmount": 0.0,
                "realizedProfit": 0.0,
                "totalFee": 0.0,
                "netProfit": 0.0,
            },
        )

        quantity = in_amount if trade_type == "BUY" else out_amount
        gross_amount = quantity * price
        fee = gross_amount * 0.0005
        trade_profit = 0.0

        day["totalFee"] += fee
        coin_item["totalFee"] += fee

        if trade_type == "BUY":
            day["buyCount"] += 1
            day["buyAmount"] += gross_amount
            coin_item["buyCount"] += 1
            coin_item["buyAmount"] += gross_amount
            lots[coin].append({"volume": in_amount, "price": price})
        else:
            day["sellCount"] += 1
            day["sellAmount"] += gross_amount
            coin_item["sellCount"] += 1
            coin_item["sellAmount"] += gross_amount
            trade_profit = _consume_fifo_lots(lots, coin, price, out_amount)
            day["realizedProfit"] += trade_profit
            coin_item["realizedProfit"] += trade_profit
            if trade_profit > 0:
                day["winCount"] += 1
                coin_item["winCount"] += 1
            elif trade_profit < 0:
                day["lossCount"] += 1
                coin_item["lossCount"] += 1

        day["trades"].append(
            {
                "regDate": reg_date,
                "market": coin,
                "tradeType": trade_type,
                "unitPrice": round(price, 8),
                "quantity": round(quantity, 8),
                "amount": round(gross_amount, 2),
                "fee": round(fee, 4),
                "realizedProfit": round(trade_profit, 4),
                "netProfit": round(trade_profit - fee, 4),
            }
        )

    result = []
    for day_key in sorted(days.keys(), reverse=True):
        day = days[day_key]
        day["buyAmount"] = round(day["buyAmount"], 2)
        day["sellAmount"] = round(day["sellAmount"], 2)
        day["realizedProfit"] = round(day["realizedProfit"], 4)
        day["totalFee"] = round(day["totalFee"], 4)
        day["netProfit"] = round(day["realizedProfit"] - day["totalFee"], 4)

        items_list = []
        for coin_item in day["items"].values():
            coin_item["buyAmount"] = round(coin_item["buyAmount"], 2)
            coin_item["sellAmount"] = round(coin_item["sellAmount"], 2)
            coin_item["realizedProfit"] = round(coin_item["realizedProfit"], 4)
            coin_item["totalFee"] = round(coin_item["totalFee"], 4)
            coin_item["netProfit"] = round(coin_item["realizedProfit"] - coin_item["totalFee"], 4)
            items_list.append(coin_item)
        items_list.sort(key=lambda item: item["netProfit"], reverse=True)
        day["items"] = items_list
        day["trades"].reverse()
        result.append(day)

    return result
