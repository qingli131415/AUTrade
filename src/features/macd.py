"""
MACD 增强因子模块
包含基础 MACD 和高级信号识别（金叉/死叉/背离）
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional

from src.utils.logger import get_logger

logger = get_logger("features.macd")


class MACDFeatures:
    """
    MACD 增强因子计算器
    
    支持的因子：
    1. 基础 MACD (DIF, DEA, Histogram)
    2. 金叉/死叉信号
    3. 背离检测（顶背离/底背离）
    4. MACD 强度指标
    """
    
    def __init__(self, config: dict = None):
        """
        初始化 MACD 计算器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        # 默认参数
        self.fast_period = self.config.get('fast_period', 12)
        self.slow_period = self.config.get('slow_period', 26)
        self.signal_period = self.config.get('signal_period', 9)
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有 MACD 相关因子
        
        Args:
            df: 价格数据（需包含 close 列）
            
        Returns:
            添加 MACD 因子后的 DataFrame
        """
        result = df.copy()
        
        if 'close' not in result.columns:
            logger.warning("缺少 close 列，跳过 MACD 计算")
            return result
        
        # 1. 基础 MACD
        result = self.add_basic_macd(result)
        
        # 2. 金叉/死叉信号
        result = self.add_cross_signals(result)
        
        # 3. 背离检测
        result = self.add_divergence(result)
        
        # 4. MACD 强度
        result = self.add_strength(result)
        
        logger.info("MACD 因子计算完成")
        return result
    
    def add_basic_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算基础 MACD 指标
        
        Args:
            df: 价格数据
            
        Returns:
            添加 MACD 基础指标后的数据
        """
        result = df.copy()
        close = result['close']
        
        # EMA
        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()
        
        # DIF (MACD Line)
        result['MACD'] = ema_fast - ema_slow
        
        # DEA (Signal Line)
        result['MACD_Signal'] = result['MACD'].ewm(span=self.signal_period, adjust=False).mean()
        
        # Histogram
        result['MACD_Histogram'] = result['MACD'] - result['MACD_Signal']
        
        # Histogram 变化率
        result['MACD_Hist_Change'] = result['MACD_Histogram'].diff()
        
        # Histogram 斜率（5日变化）
        result['MACD_Hist_Slope'] = result['MACD_Histogram'].diff(5) / 5
        
        return result
    
    def add_cross_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加金叉/死叉信号
        
        信号定义：
        - 金叉 (1): MACD 上穿 Signal
        - 死叉 (-1): MACD 下穿 Signal
        - 无变化 (0): 其他情况
        
        Args:
            df: 包含 MACD 的数据
            
        Returns:
            添加交叉信号后的数据
        """
        result = df.copy()
        
        if 'MACD' not in result.columns:
            result = self.add_basic_macd(result)
        
        macd = result['MACD']
        signal = result['MACD_Signal']
        
        # 位置关系（转换为布尔类型，处理 NaN）
        above = (macd > signal).fillna(False)
        above_prev = above.shift(1).fillna(False).astype(bool)
        
        # 上穿（前一日在下方，当日在上方）
        golden_cross = above & (~above_prev)
        
        # 下穿（前一日在上方，当日在下方）
        death_cross = (~above) & above_prev
        
        # 综合信号
        result['MACD_Cross'] = 0
        result.loc[golden_cross, 'MACD_Cross'] = 1
        result.loc[death_cross, 'MACD_Cross'] = -1
        
        # 金叉后持续天数
        cross_cumsum = golden_cross.cumsum()
        death_cumsum = death_cross.cumsum()
        result['Days_Since_Golden'] = cross_cumsum.groupby(cross_cumsum).cumcount()
        result['Days_Since_Death'] = death_cumsum.groupby(death_cumsum).cumcount()
        
        # 零轴上下金叉
        result['Golden_Above_Zero'] = (golden_cross & (macd > 0)).astype(int)
        result['Golden_Below_Zero'] = (golden_cross & (macd <= 0)).astype(int)
        
        return result
    
    def add_divergence(self, df: pd.DataFrame, 
                       lookback: int = 20) -> pd.DataFrame:
        """
        检测 MACD 背离
        
        背离定义：
        - 底背离 (1): 价格创新低，但 MACD 不创新低（看涨信号）
        - 顶背离 (-1): 价格创新高，但 MACD 不创新高（看跌信号）
        
        Args:
            df: 包含 MACD 和价格的数据
            lookback: 回看窗口
            
        Returns:
            添加背离信号后的数据
        """
        result = df.copy()
        
        if 'MACD' not in result.columns:
            result = self.add_basic_macd(result)
        
        close = result['close']
        macd = result['MACD']
        
        # 滚动最高/最低
        price_rolling_high = close.rolling(lookback).max()
        price_rolling_low = close.rolling(lookback).min()
        macd_rolling_high = macd.rolling(lookback).max()
        macd_rolling_low = macd.rolling(lookback).min()
        
        # 价格创新低（接近滚动最低）
        price_at_low = close <= price_rolling_low * 1.01
        # MACD 没有创新低
        macd_not_at_low = macd > macd_rolling_low * 1.05
        
        # 底背离
        bullish_divergence = price_at_low & macd_not_at_low
        
        # 价格创新高
        price_at_high = close >= price_rolling_high * 0.99
        # MACD 没有创新高
        macd_not_at_high = macd < macd_rolling_high * 0.95
        
        # 顶背离
        bearish_divergence = price_at_high & macd_not_at_high
        
        # 综合信号
        result['MACD_Divergence'] = 0
        result.loc[bullish_divergence, 'MACD_Divergence'] = 1
        result.loc[bearish_divergence, 'MACD_Divergence'] = -1
        
        # 背离强度（价格与 MACD 的相关性）
        result['Price_MACD_Corr'] = close.rolling(lookback).corr(macd)
        
        return result
    
    def add_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加 MACD 强度指标
        
        Args:
            df: 包含 MACD 的数据
            
        Returns:
            添加强度指标后的数据
        """
        result = df.copy()
        
        if 'MACD_Histogram' not in result.columns:
            result = self.add_basic_macd(result)
        
        histogram = result['MACD_Histogram']
        close = result['close']
        
        # 波动率归一化的 MACD 强度
        price_volatility = close.pct_change().rolling(20).std()
        result['MACD_Strength'] = histogram / (close * price_volatility)
        result['MACD_Strength'] = result['MACD_Strength'].replace([np.inf, -np.inf], 0)
        
        # MACD 占价格的比例
        result['MACD_Price_Ratio'] = result['MACD'] / close * 100
        
        # Histogram 柱状图连续同向天数
        hist_positive = histogram > 0
        result['Hist_Positive_Streak'] = hist_positive.groupby(
            (~hist_positive).cumsum()
        ).cumsum() * hist_positive.astype(int)
        
        hist_negative = histogram < 0
        result['Hist_Negative_Streak'] = hist_negative.groupby(
            (~hist_negative).cumsum()
        ).cumsum() * hist_negative.astype(int)
        
        # MACD 处于历史分位数
        result['MACD_Percentile'] = result['MACD'].rolling(252).rank(pct=True)
        
        # MACD 趋势（长期均值以上/以下）
        result['MACD_Above_Avg'] = (result['MACD'] > result['MACD'].rolling(60).mean()).astype(int)
        
        return result
    
    def get_signal_strength(self, df: pd.DataFrame) -> pd.Series:
        """
        获取综合 MACD 信号强度评分
        
        评分规则：
        - 金叉: +2 (零轴上) / +1 (零轴下)
        - 底背离: +1.5
        - Histogram 转正: +0.5
        - Histogram 连续增长: +0.5
        
        Args:
            df: 包含 MACD 因子的数据
            
        Returns:
            信号强度评分
        """
        if 'MACD_Cross' not in df.columns:
            raise ValueError("需要先计算 MACD 因子")
        
        score = pd.Series(0.0, index=df.index)
        
        # 金叉得分
        score += df['Golden_Above_Zero'] * 2
        score += df['Golden_Below_Zero'] * 1
        
        # 底背离得分
        score += (df['MACD_Divergence'] == 1).astype(float) * 1.5
        
        # Histogram 转正
        hist_turn_positive = (df['MACD_Histogram'] > 0) & (df['MACD_Histogram'].shift(1) <= 0)
        score += hist_turn_positive.astype(float) * 0.5
        
        # Histogram 连续增长（3天以上）
        hist_growing = df['MACD_Hist_Change'] > 0
        growing_streak = hist_growing.groupby((~hist_growing).cumsum()).cumsum()
        score += (growing_streak >= 3).astype(float) * 0.5
        
        # 死叉/顶背离扣分
        score -= (df['MACD_Cross'] == -1).astype(float) * 1
        score -= (df['MACD_Divergence'] == -1).astype(float) * 1
        
        return score


def build_macd_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建所有 MACD 因子
    
    Args:
        df: 价格数据
        config: 配置参数
        
    Returns:
        包含 MACD 因子的 DataFrame
    """
    calculator = MACDFeatures(config)
    return calculator.calculate_all(df)
