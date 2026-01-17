"""
技术因子计算模块
包含均线、动量、波动率等基础技术指标
"""
import pandas as pd
import numpy as np
from typing import List, Optional

from src.utils.logger import get_logger

logger = get_logger("features.technical")


class TechnicalFeatures:
    """
    技术因子计算器
    
    支持的因子类型：
    1. 移动平均线 (MA, EMA)
    2. 收益率与动量
    3. 波动率指标
    4. 成交量指标
    5. 趋势强度指标
    """
    
    def __init__(self, config: dict = None):
        """
        初始化技术因子计算器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        # 默认参数
        self.ma_periods = self.config.get('ma_periods', [5, 20, 60])
        self.ema_periods = self.config.get('ema_periods', [12, 26])
        self.volatility_window = self.config.get('volatility_window', 20)
        self.atr_period = self.config.get('atr_period', 14)
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有技术因子
        
        Args:
            df: OHLCV 数据
            
        Returns:
            包含所有技术因子的 DataFrame
        """
        result = df.copy()
        
        # 1. 移动平均线
        result = self.add_moving_averages(result)
        
        # 2. 收益率与动量
        result = self.add_returns_momentum(result)
        
        # 3. 波动率
        result = self.add_volatility(result)
        
        # 4. 成交量因子
        result = self.add_volume_features(result)
        
        # 5. 趋势强度
        result = self.add_trend_strength(result)
        
        logger.info(f"技术因子计算完成: {len(result.columns) - len(df.columns)} 个新因子")
        return result
    
    def add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加移动平均线因子
        
        Args:
            df: 价格数据
            
        Returns:
            添加 MA/EMA 后的数据
        """
        result = df.copy()
        
        if 'close' not in result.columns:
            return result
        
        # 简单移动平均线
        for period in self.ma_periods:
            result[f'MA_{period}'] = result['close'].rolling(window=period).mean()
        
        # 指数移动平均线
        for period in self.ema_periods:
            result[f'EMA_{period}'] = result['close'].ewm(span=period, adjust=False).mean()
        
        # 均线斜率（20日均线的5日变化率）
        if 20 in self.ma_periods:
            result['MA_20_Slope'] = result['MA_20'].pct_change(5)
        
        # 价格与均线的偏离度
        for period in self.ma_periods:
            result[f'Price_MA{period}_Ratio'] = result['close'] / result[f'MA_{period}']
        
        # 均线多头/空头排列
        if len(self.ma_periods) >= 2:
            short_ma = f'MA_{min(self.ma_periods)}'
            long_ma = f'MA_{max(self.ma_periods)}'
            result['MA_Trend'] = (result[short_ma] > result[long_ma]).astype(int)
        
        return result
    
    def add_returns_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加收益率和动量因子
        
        Args:
            df: 价格数据
            
        Returns:
            添加收益率因子后的数据
        """
        result = df.copy()
        
        if 'close' not in result.columns:
            return result
        
        # 多周期收益率
        periods = [1, 5, 10, 20, 60]
        for period in periods:
            result[f'Return_{period}D'] = result['close'].pct_change(period)
        
        # 动量指标
        result['Momentum_10D'] = result['close'].diff(10)
        result['Momentum_20D'] = result['close'].diff(20)
        
        # ROC (Rate of Change)
        result['ROC_10'] = (result['close'] / result['close'].shift(10) - 1) * 100
        result['ROC_20'] = (result['close'] / result['close'].shift(20) - 1) * 100
        
        # 收益率排名（过去20日收益在历史中的分位数）
        result['Return_20D_Rank'] = result['Return_20D'].rolling(252).rank(pct=True)
        
        return result
    
    def add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加波动率因子
        
        Args:
            df: OHLC 数据
            
        Returns:
            添加波动率因子后的数据
        """
        result = df.copy()
        
        if 'close' not in result.columns:
            return result
        
        # 历史波动率（收益率标准差）
        returns = result['close'].pct_change()
        result['Volatility_10D'] = returns.rolling(10).std()
        result['Volatility_20D'] = returns.rolling(20).std()
        result['Volatility_60D'] = returns.rolling(60).std()
        
        # 年化波动率
        result['Volatility_Annual'] = result['Volatility_20D'] * np.sqrt(252)
        
        # ATR (Average True Range)
        if all(col in result.columns for col in ['high', 'low', 'close']):
            tr1 = result['high'] - result['low']
            tr2 = abs(result['high'] - result['close'].shift(1))
            tr3 = abs(result['low'] - result['close'].shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            result['TR'] = tr
            result['ATR_14'] = tr.rolling(self.atr_period).mean()
            
            # ATR 百分比
            result['ATR_Pct'] = result['ATR_14'] / result['close']
        
        # 布林带
        if 20 in self.ma_periods:
            ma20 = result['MA_20']
            std20 = result['close'].rolling(20).std()
            result['BB_Upper'] = ma20 + 2 * std20
            result['BB_Lower'] = ma20 - 2 * std20
            result['BB_Width'] = (result['BB_Upper'] - result['BB_Lower']) / ma20
            result['BB_Position'] = (result['close'] - result['BB_Lower']) / (result['BB_Upper'] - result['BB_Lower'])
        
        # 波动率变化
        result['Vol_Change'] = result['Volatility_20D'].pct_change(5)
        
        return result
    
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加成交量因子
        
        Args:
            df: 包含成交量的数据
            
        Returns:
            添加成交量因子后的数据
        """
        result = df.copy()
        
        if 'volume' not in result.columns:
            return result
        
        # 成交量均值比
        result['Volume_MA_5'] = result['volume'].rolling(5).mean()
        result['Volume_MA_20'] = result['volume'].rolling(20).mean()
        result['Volume_MA_Ratio'] = result['volume'] / result['Volume_MA_20']
        
        # 成交量变化率
        result['Volume_Change'] = result['volume'].pct_change()
        result['Volume_Change_5D'] = result['volume'].pct_change(5)
        
        # OBV (On Balance Volume)
        if 'close' in result.columns:
            obv = pd.Series(index=result.index, dtype=float)
            obv.iloc[0] = result['volume'].iloc[0]
            
            for i in range(1, len(result)):
                if result['close'].iloc[i] > result['close'].iloc[i-1]:
                    obv.iloc[i] = obv.iloc[i-1] + result['volume'].iloc[i]
                elif result['close'].iloc[i] < result['close'].iloc[i-1]:
                    obv.iloc[i] = obv.iloc[i-1] - result['volume'].iloc[i]
                else:
                    obv.iloc[i] = obv.iloc[i-1]
            
            result['OBV'] = obv
            result['OBV_MA_20'] = obv.rolling(20).mean()
            result['OBV_Trend'] = (obv > obv.rolling(20).mean()).astype(int)
        
        # CMF (Chaikin Money Flow)
        if all(col in result.columns for col in ['high', 'low', 'close', 'volume']):
            mfm = ((result['close'] - result['low']) - (result['high'] - result['close'])) / (result['high'] - result['low'])
            mfm = mfm.replace([np.inf, -np.inf], 0).fillna(0)
            mfv = mfm * result['volume']
            result['CMF_20'] = mfv.rolling(20).sum() / result['volume'].rolling(20).sum()
        
        # 持仓量变化（如果有）
        if 'open_interest' in result.columns:
            result['OI_Change'] = result['open_interest'].diff()
            result['OI_Change_Pct'] = result['open_interest'].pct_change()
        
        return result
    
    def add_trend_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加趋势强度因子
        
        Args:
            df: OHLC 数据
            
        Returns:
            添加趋势强度因子后的数据
        """
        result = df.copy()
        
        if not all(col in result.columns for col in ['high', 'low', 'close']):
            return result
        
        # ADX (Average Directional Index)
        adx_period = 14
        
        # +DM, -DM
        high_diff = result['high'].diff()
        low_diff = -result['low'].diff()
        
        plus_dm = pd.Series(np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0), index=result.index)
        minus_dm = pd.Series(np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0), index=result.index)
        
        # TR
        tr1 = result['high'] - result['low']
        tr2 = abs(result['high'] - result['close'].shift(1))
        tr3 = abs(result['low'] - result['close'].shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # 平滑
        atr = tr.rolling(adx_period).mean()
        plus_di = 100 * (plus_dm.rolling(adx_period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(adx_period).mean() / atr)
        
        # DX, ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        dx = dx.replace([np.inf, -np.inf], 0).fillna(0)
        result['ADX'] = dx.rolling(adx_period).mean()
        result['Plus_DI'] = plus_di
        result['Minus_DI'] = minus_di
        
        # 趋势方向
        result['DI_Diff'] = plus_di - minus_di
        result['Trend_Direction'] = np.sign(result['DI_Diff'])
        
        # RSI
        delta = result['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        
        rs = avg_gain / avg_loss
        result['RSI_14'] = 100 - (100 / (1 + rs))
        
        # RSI 超买超卖
        result['RSI_Overbought'] = (result['RSI_14'] > 70).astype(int)
        result['RSI_Oversold'] = (result['RSI_14'] < 30).astype(int)
        
        return result
    
    def calculate_target(self, df: pd.DataFrame, 
                        future_days: int = 20,
                        min_return: float = 0.03,
                        max_drawdown: float = 0.02) -> pd.Series:
        """
        计算目标变量（标签）
        
        规则：
        target = 1 if (未来20日最大收益 > 3% AND 入场后最大回撤 < 2%)
        
        Args:
            df: 价格数据
            future_days: 观察窗口
            min_return: 最低收益要求
            max_drawdown: 最大回撤限制
            
        Returns:
            目标变量序列
        """
        if 'close' not in df.columns:
            raise ValueError("需要 close 列")
        
        close = df['close']
        n = len(close)
        target = pd.Series(0, index=df.index)
        
        for i in range(n - future_days):
            entry_price = close.iloc[i]
            future_prices = close.iloc[i+1:i+future_days+1]
            
            # 计算未来最大收益
            max_return = (future_prices.max() - entry_price) / entry_price
            
            # 计算入场后最大回撤
            cummax = future_prices.cummax()
            drawdown = (cummax - future_prices) / cummax
            max_dd = drawdown.max()
            
            # 同时满足条件
            if max_return > min_return and max_dd < max_drawdown:
                target.iloc[i] = 1
        
        logger.info(f"目标变量分布: 1={target.sum()}, 0={len(target) - target.sum()}")
        return target


def build_technical_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建所有技术因子
    
    Args:
        df: OHLCV 数据
        config: 配置参数
        
    Returns:
        包含所有技术因子的 DataFrame
    """
    calculator = TechnicalFeatures(config)
    return calculator.calculate_all(df)
