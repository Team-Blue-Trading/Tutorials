from typing import Dict, Any, List

import polars as pl

from pyindicators import ema, crossover, crossunder, rsi

from investing_algorithm_framework import TradingStrategy, Context, TradeRiskType


class EMACrossoverRSIStrategy(TradingStrategy):
    """
    EMACrossoverRSIStrategy is a trading strategy that uses Exponential Moving Average (EMA) crossovers and Relative Strength Index (RSI)
    to generate buy and sell signals.

    It implements the following logic:
    - Buy when the short EMA crosses above the long EMA and RSI is below the oversold threshold.
    - Sell when the short EMA crosses below the long EMA and RSI is above the overbought threshold.
    - Uses trailing stop loss and take profit to manage trades.

    Attributes:
    - time_unit: The time unit for the strategy (e.g., "hour", "day").
    - interval: The interval for the strategy (e.g., 2 for 2 hours).
    - market: The market in which the strategy operates.
    - symbols: List of trading symbols to apply the strategy on.
    - data_sources: Data sources for the strategy.
    - ema_short_period: Period for the short EMA.
    - ema_long_period: Period for the long EMA.
    - rsi_period: Period for RSI calculation.
    - rsi_oversold_threshold: RSI threshold for oversold condition.
    - rsi_overbought_threshold: RSI threshold for overbought condition.
    - alignment_window_size: Size of the window for alignment checks.
    - trailing_stop_loss_percentage: Percentage for trailing stop loss.
    - trailing_take_profit_percentage: Percentage for trailing take profit.
    - position_sizes: Dictionary of position sizes for each symbol.

    Methods:
    - get_position_size: Returns the position size for a given symbol.
    - run_strategy: Executes the strategy logic for each symbol.
    - is_sell_signal: Checks if a sell signal is generated based on EMA and RSI conditions.
    - is_buy_signal: Checks if a buy signal is generated based on EMA and RSI conditions.
    """
    def __init__(
        self,
        time_unit,
        interval,
        market,
        symbols: List[str],
        data_sources,
        ema_short_period,
        ema_long_period,
        rsi_period,
        rsi_oversold_threshold,
        rsi_overbought_threshold,
        alignment_window_size,
        trailing_stop_loss_percentage=5,
        trailing_take_profit_percentage=10,
        position_sizes: Dict[str, float] = None
    ):
        super().__init__(time_unit=time_unit, interval=interval)
        self.data_sources = data_sources
        self.ema_short_period = ema_short_period
        self.ema_long_period = ema_long_period
        self.rsi_period = rsi_period
        self.symbols = symbols
        self.alignment_window_size = alignment_window_size
        self.rsi_oversold_threshold = rsi_oversold_threshold
        self.rsi_overbought_threshold = rsi_overbought_threshold
        self.market = market
        self.trailing_stop_loss_percentage = trailing_stop_loss_percentage
        self.trailing_take_profit_percentage = trailing_take_profit_percentage
        self.position_sizes = position_sizes

        if self.position_sizes is None:
            self.position_sizes = {symbol: ((100 / len(self.symbols)) - 2) for symbol in self.symbols}

    def get_position_size(self, symbol: str) -> float:
        """
        Get the position size for a given symbol.
        If the symbol is not in the position sizes, return 0.
        """
        return self.position_sizes.get(symbol, 0)

    def run_strategy(self, context: Context, data: Dict[str, Any]):

        for symbol in self.symbols:
            # BTC/EUR -> BTC
            target_symbol = symbol.split("/")[0]

            # Skip if the symbol if there are open orders
            if context.has_open_orders(target_symbol):
                continue

            data_id = f"OHLCV_{symbol}"
            data = data.get(data_id, None)

            # Check if the polars DataFrame is empty
            if data.is_empty():
                continue

            data = ema(
                data,
                source_column="Close",
                period=self.ema_short_period,
                result_column=f"ema_short"
            )
            data = ema(
                data,
                source_column="Close",
                period=self.ema_long_period,
                result_column=f"ema_long"
            )
            data = crossunder(
                data,
                first_column=f"ema_short",
                second_column=f"ema_long",
                result_column="ema_crossunder"
            )
            data = crossover(
                data,
                first_column=f"ema_short",
                second_column=f"ema_long",
                result_column="ema_crossover"
            )
            data = rsi(
                data,
                source_column="Close",
                period=self.rsi_period,
                result_column="rsi"
            )

            if context.has_position(target_symbol):

                if self.is_sell_signal(data):
                    context.close_position(
                        symbol=target_symbol,
                    )
            else:

                if self.is_buy_signal(data):
                    # Get the last price of the polar DataFrame
                    price = data["Close"][-1]
                    order = context.create_limit_buy_order(
                        target_symbol=target_symbol,
                        price=price,
                        percentage_of_portfolio=self.get_position_size(symbol),
                    )
                    trade = context.get_trade(order_id=order.id)
                    context.add_stop_loss(
                        trade,
                        percentage=self.trailing_stop_loss_percentage,
                        trade_risk_type=TradeRiskType.TRAILING,
                        sell_percentage=50
                    )
                    context.add_take_profit(
                        trade,
                        percentage=self.trailing_take_profit_percentage,
                        trade_risk_type=TradeRiskType.TRAILING,
                        sell_percentage=50
                    )

    def is_sell_signal(self, data: pl.DataFrame) -> bool:
        """
        A sell signal occurs if a 'ema_crossunder' just occurred in the latest row,
        and the max RSI in the alignment window is above the overbought threshold.
        """
        if data.is_empty() or "ema_crossunder" not in data.columns:
            return False

        last_row = data.slice(-1, 1).to_dicts()[0]
        if last_row["ema_crossunder"] != 1:
            return False

        window = data.slice(-self.alignment_window_size, self.alignment_window_size)
        rsi_above_threshold = window["rsi"].max() > self.rsi_overbought_threshold

        return rsi_above_threshold


    def is_buy_signal(self, data: pl.DataFrame) -> bool:
        """
        A buy signal occurs if an 'ema_crossover' just occurred in the latest row,
        and the min RSI in the alignment window is below the oversold threshold.
        """
        if data.is_empty() or "ema_crossover" not in data.columns:
            return False

        last_row = data.slice(-1, 1).to_dicts()[0]
        if last_row["ema_crossover"] != 1:
            return False

        window = data.slice(-self.alignment_window_size, self.alignment_window_size)
        rsi_below_threshold = window["rsi"].min() < self.rsi_oversold_threshold

        return rsi_below_threshold
