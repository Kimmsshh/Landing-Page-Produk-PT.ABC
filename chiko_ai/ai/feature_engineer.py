"""
CHIKO AI — Feature Engineering
Extracts 50+ technical indicator features from OHLCV data for ML models.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional

from core.logger_system import get_logger

logger = get_logger("feature_engineer")

FEATURE_COUNT: int = 55


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Relative Strength Index."""
    delta: pd.Series = series.diff()
    gain: pd.Series = delta.where(delta > 0, 0.0).rolling(window=period, min_periods=1).mean()
    loss: pd.Series = (-delta.where(delta < 0, 0.0)).rolling(window=period, min_periods=1).mean()
    rs: pd.Series = gain / loss.replace(0, 1e-10)
    return 100 - (100 / (1 + rs))


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Compute Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def compute_sma(series: pd.Series, period: int) -> pd.Series:
    """Compute Simple Moving Average."""
    return series.rolling(window=period, min_periods=1).mean()


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    ema_fast: pd.Series = compute_ema(series, fast)
    ema_slow: pd.Series = compute_ema(series, slow)
    macd_line: pd.Series = ema_fast - ema_slow
    signal_line: pd.Series = compute_ema(macd_line, signal)
    histogram: pd.Series = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Bands (upper, lower, width)."""
    sma: pd.Series = compute_sma(series, period)
    std: pd.Series = series.rolling(window=period, min_periods=1).std()
    upper: pd.Series = sma + std_dev * std
    lower: pd.Series = sma - std_dev * std
    width: pd.Series = (upper - lower) / sma.replace(0, 1e-10)
    return upper, lower, width


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Average True Range."""
    prev_close: pd.Series = close.shift(1)
    tr1: pd.Series = high - low
    tr2: pd.Series = (high - prev_close).abs()
    tr3: pd.Series = (low - prev_close).abs()
    true_range: pd.Series = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=period, min_periods=1).mean()


def compute_stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                       k_period: int = 14, d_period: int = 3) -> tuple[pd.Series, pd.Series]:
    """Compute Stochastic Oscillator %K and %D."""
    lowest_low: pd.Series = low.rolling(window=k_period, min_periods=1).min()
    highest_high: pd.Series = high.rolling(window=k_period, min_periods=1).max()
    denom: pd.Series = (highest_high - lowest_low).replace(0, 1e-10)
    k: pd.Series = 100 * (close - lowest_low) / denom
    d: pd.Series = k.rolling(window=d_period, min_periods=1).mean()
    return k, d


def compute_cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Commodity Channel Index."""
    tp: pd.Series = (high + low + close) / 3
    sma_tp: pd.Series = compute_sma(tp, period)
    mad: pd.Series = tp.rolling(window=period, min_periods=1).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0, 1e-10))


def compute_williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Williams %R."""
    highest_high: pd.Series = high.rolling(window=period, min_periods=1).max()
    lowest_low: pd.Series = low.rolling(window=period, min_periods=1).min()
    denom: pd.Series = (highest_high - lowest_low).replace(0, 1e-10)
    return -100 * (highest_high - close) / denom


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute ADX, +DI, and -DI."""
    prev_high: pd.Series = high.shift(1)
    prev_low: pd.Series = low.shift(1)
    prev_close: pd.Series = close.shift(1)

    plus_dm: pd.Series = (high - prev_high).clip(lower=0)
    minus_dm: pd.Series = (prev_low - low).clip(lower=0)

    plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)

    tr: pd.Series = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr: pd.Series = tr.rolling(window=period, min_periods=1).mean()
    plus_di: pd.Series = 100 * plus_dm.rolling(window=period, min_periods=1).mean() / atr.replace(0, 1e-10)
    minus_di: pd.Series = 100 * minus_dm.rolling(window=period, min_periods=1).mean() / atr.replace(0, 1e-10)

    dx: pd.Series = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10)
    adx: pd.Series = dx.rolling(window=period, min_periods=1).mean()

    return adx, plus_di, minus_di


def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute On-Balance Volume."""
    direction: pd.Series = close.diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (volume * direction).cumsum()


class FeatureEngineer:
    """Extracts 50+ technical features from OHLCV data for ML model input."""

    def __init__(self) -> None:
        self._feature_names: list[str] = []

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all technical features from OHLCV DataFrame.

        Args:
            df: DataFrame with columns [time, open, high, low, close, volume]

        Returns:
            DataFrame with 50+ feature columns appended.
        """
        if df.empty or len(df) < 5:
            logger.warning("feature_engineer_insufficient_data", rows=len(df))
            return df

        result: pd.DataFrame = df.copy()
        close: pd.Series = result["close"]
        high: pd.Series = result["high"]
        low: pd.Series = result["low"]
        open_: pd.Series = result["open"]
        volume: pd.Series = result["volume"]

        # 1-3: RSI (7, 14, 21)
        result["rsi_7"] = compute_rsi(close, 7)
        result["rsi_14"] = compute_rsi(close, 14)
        result["rsi_21"] = compute_rsi(close, 21)

        # 4-6: MACD (12,26,9)
        macd_line, macd_signal, macd_hist = compute_macd(close)
        result["macd_line"] = macd_line
        result["macd_signal"] = macd_signal
        result["macd_histogram"] = macd_hist

        # 7-10: Bollinger Bands
        bb_upper, bb_lower, bb_width = compute_bollinger_bands(close)
        result["bb_upper"] = bb_upper
        result["bb_lower"] = bb_lower
        result["bb_width"] = bb_width
        sma_20: pd.Series = compute_sma(close, 20)
        result["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, 1e-10)

        # 11-12: ATR
        atr_14: pd.Series = compute_atr(high, low, close, 14)
        result["atr_14"] = atr_14
        result["atr_normalized"] = atr_14 / close.replace(0, 1e-10)

        # 13-16: EMA
        result["ema_8"] = compute_ema(close, 8)
        result["ema_21"] = compute_ema(close, 21)
        result["ema_50"] = compute_ema(close, 50)
        result["ema_200"] = compute_ema(close, 200)

        # 17-19: SMA
        result["sma_20"] = sma_20
        result["sma_50"] = compute_sma(close, 50)
        result["sma_200"] = compute_sma(close, 200)

        # 20-21: Stochastic
        stoch_k, stoch_d = compute_stochastic(high, low, close)
        result["stoch_k"] = stoch_k
        result["stoch_d"] = stoch_d

        # 22-23: CCI
        result["cci_14"] = compute_cci(high, low, close, 14)
        result["cci_20"] = compute_cci(high, low, close, 20)

        # 24: Williams %R
        result["williams_r"] = compute_williams_r(high, low, close)

        # 25-27: ADX
        adx, plus_di, minus_di = compute_adx(high, low, close)
        result["adx"] = adx
        result["plus_di"] = plus_di
        result["minus_di"] = minus_di

        # 28-29: OBV
        obv: pd.Series = compute_obv(close, volume)
        result["obv"] = obv
        result["obv_ema"] = compute_ema(obv, 20)

        # 30: Volume ratio
        vol_avg: pd.Series = volume.rolling(window=20, min_periods=1).mean()
        result["volume_ratio"] = volume / vol_avg.replace(0, 1e-10)

        # 31-33: Candle body analysis
        body: pd.Series = (close - open_).abs()
        full_range: pd.Series = (high - low).replace(0, 1e-10)
        result["body_ratio"] = body / full_range
        result["upper_wick_ratio"] = (high - pd.concat([close, open_], axis=1).max(axis=1)) / full_range
        result["lower_wick_ratio"] = (pd.concat([close, open_], axis=1).min(axis=1) - low) / full_range

        # 34-35: Swing structure
        result["higher_high"] = (high > high.shift(1)).astype(float)
        result["lower_low"] = (low < low.shift(1)).astype(float)

        # 36-37: Distance from key levels
        result["dist_from_sma_200"] = (close - result["sma_200"]) / result["sma_200"].replace(0, 1e-10)
        result["dist_from_ema_50"] = (close - result["ema_50"]) / result["ema_50"].replace(0, 1e-10)

        # 38: Volatility regime
        atr_avg: pd.Series = atr_14.rolling(window=20, min_periods=1).mean()
        vol_regime: pd.Series = atr_14 / atr_avg.replace(0, 1e-10)
        result["volatility_regime"] = vol_regime

        # 39-42: Session flags (based on hour)
        if "time" in result.columns:
            hours: pd.Series = pd.to_datetime(result["time"]).dt.hour
            result["session_asian"] = ((hours >= 0) & (hours < 9)).astype(float)
            result["session_london"] = ((hours >= 7) & (hours < 16)).astype(float)
            result["session_newyork"] = ((hours >= 12) & (hours < 21)).astype(float)
            result["session_overlap"] = ((hours >= 12) & (hours < 16)).astype(float)
        else:
            result["session_asian"] = 0.0
            result["session_london"] = 0.0
            result["session_newyork"] = 0.0
            result["session_overlap"] = 0.0

        # 43-44: Day of week and hour (cyclical encoding)
        if "time" in result.columns:
            dt_series: pd.Series = pd.to_datetime(result["time"])
            dow: pd.Series = dt_series.dt.dayofweek
            hour: pd.Series = dt_series.dt.hour
            result["dow_sin"] = np.sin(2 * np.pi * dow / 7)
            result["dow_cos"] = np.cos(2 * np.pi * dow / 7)
            result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        else:
            result["dow_sin"] = 0.0
            result["dow_cos"] = 0.0
            result["hour_sin"] = 0.0
            result["hour_cos"] = 0.0

        # 45: Spread normalized (placeholder — filled by broker data)
        result["spread_normalized"] = 0.0

        # 46-50: Price momentum (returns)
        result["momentum_1"] = close.pct_change(1)
        result["momentum_3"] = close.pct_change(3)
        result["momentum_5"] = close.pct_change(5)
        result["momentum_10"] = close.pct_change(10)
        result["momentum_20"] = close.pct_change(20)

        # 51-53: EMA crossover signals
        result["ema_8_21_cross"] = (result["ema_8"] - result["ema_21"]).apply(lambda x: 1 if x > 0 else -1)
        result["ema_50_200_cross"] = (result["ema_50"] - result["ema_200"]).apply(lambda x: 1 if x > 0 else -1)
        result["price_above_sma200"] = (close > result["sma_200"]).astype(float)

        # 54-55: Trend strength
        result["trend_strength"] = (result["ema_8"] - result["ema_200"]) / result["ema_200"].replace(0, 1e-10)
        result["price_range_pct"] = full_range / close.replace(0, 1e-10)

        result.fillna(0.0, inplace=True)

        self._feature_names = [c for c in result.columns if c not in ["time", "open", "high", "low", "close", "volume"]]
        logger.debug("features_extracted", count=len(self._feature_names), rows=len(result))

        return result

    @property
    def feature_names(self) -> list[str]:
        """Return the list of feature column names."""
        return self._feature_names

    def get_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Extract feature columns as a numpy array for ML input."""
        feature_df: pd.DataFrame = self.extract_features(df)
        feature_cols: list[str] = [c for c in feature_df.columns if c not in ["time", "open", "high", "low", "close", "volume"]]
        return feature_df[feature_cols].values.astype(np.float32)
