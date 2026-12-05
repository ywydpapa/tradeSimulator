from collections import defaultdict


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
