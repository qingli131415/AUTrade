"""
斐波那契回调因子模块 (V3.0 简化版)
放弃复杂的波浪计数，专注于回调位识别
"""
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from typing import Dict, Tuple, List

from src.utils.logger import get_logger

logger = get_logger("features.fibonacci")


class FibonacciFeatures:
    """
    简化版斐波那契因子
    
    核心功能：
    1. ZigZag 算法识别高低点
    2. 计算斐波那契回调位
    3. 距离因子和二值特征
    4. 综合 Fib_Score
    """
    
    # 斐波那契关键比例
    FIB_LEVELS = {
        '0': 0.0,
        '23.6': 0.236,
        '38.2': 0.382,
        '50': 0.500,
        '61.8': 0.618,
        '78.6': 0.786,
        '100': 1.0
    }
    
    def __init__(self, config: dict = None):
        """
        初始化斐波那契计算器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        # 默认参数
        self.zigzag_threshold = self.config.get('zigzag_threshold', 0.03)
        self.min_distance = self.config.get('min_distance', 5)
        self.proximity_threshold = self.config.get('proximity_threshold', 0.02)
    
    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有斐波那契相关因子
        
        Args:
            df: 价格数据（需包含 close 列）
            
        Returns:
            添加斐波那契因子后的 DataFrame
        """
        if 'close' not in df.columns:
            logger.warning("缺少 close 列，跳过斐波那契计算")
            return df
        
        result = df.copy()
        close = result['close']
        
        # 1. 识别转折点（ZigZag）
        pivots = self._identify_pivots(close)
        result['Pivot_High'] = pivots['high']
        result['Pivot_Low'] = pivots['low']
        
        # 2. 计算斐波那契回调位
        fib_levels = self._calculate_fib_levels(pivots)
        
        # 存储关键回调位
        result['Fib_38.2'] = fib_levels['38.2']
        result['Fib_50'] = fib_levels['50']
        result['Fib_61.8'] = fib_levels['61.8']
        
        # 3. 当前价格与回调位的距离（归一化）
        result['Fib_38.2_Distance'] = (close - fib_levels['38.2']) / close
        result['Fib_50_Distance'] = (close - fib_levels['50']) / close
        result['Fib_61.8_Distance'] = (close - fib_levels['61.8']) / close
        
        # 4. 是否接近关键回调位（二值特征）
        result['Near_Fib_38.2'] = (abs(result['Fib_38.2_Distance']) < self.proximity_threshold).astype(int)
        result['Near_Fib_50'] = (abs(result['Fib_50_Distance']) < self.proximity_threshold).astype(int)
        result['Near_Fib_61.8'] = (abs(result['Fib_61.8_Distance']) < self.proximity_threshold).astype(int)
        
        # 5. 价格位于回调位之间的区域
        result['Fib_Zone'] = self._calculate_fib_zone(close, fib_levels)
        
        # 6. 综合回调位得分（61.8% 权重最高 - 黄金分割）
        result['Fib_Score'] = (
            result['Near_Fib_38.2'] * 1.0 +
            result['Near_Fib_50'] * 1.5 +
            result['Near_Fib_61.8'] * 2.0
        )
        
        # 7. 波段幅度
        result['Swing_Range'] = pivots['high'] - pivots['low']
        result['Swing_Range_Pct'] = result['Swing_Range'] / pivots['low']
        
        # 8. 当前价格在波段中的位置
        result['Price_In_Swing'] = (close - pivots['low']) / (pivots['high'] - pivots['low'])
        result['Price_In_Swing'] = result['Price_In_Swing'].clip(0, 1)
        
        logger.info("斐波那契因子计算完成")
        return result
    
    def _identify_pivots(self, prices: pd.Series) -> Dict[str, pd.Series]:
        """
        使用 ZigZag 算法识别高低点
        
        Args:
            prices: 价格序列
            
        Returns:
            包含 'high' 和 'low' 的字典
        """
        prices_arr = prices.values
        
        # 找高点
        peaks, peak_props = find_peaks(
            prices_arr, 
            distance=self.min_distance,
            prominence=prices.std() * 0.3
        )
        
        # 找低点
        troughs, trough_props = find_peaks(
            -prices_arr, 
            distance=self.min_distance,
            prominence=prices.std() * 0.3
        )
        
        # 创建序列
        pivot_high = pd.Series(np.nan, index=prices.index)
        pivot_low = pd.Series(np.nan, index=prices.index)
        
        if len(peaks) > 0:
            pivot_high.iloc[peaks] = prices.iloc[peaks]
        if len(troughs) > 0:
            pivot_low.iloc[troughs] = prices.iloc[troughs]
        
        # 前向填充最近的高低点
        pivot_high = pivot_high.ffill()
        pivot_low = pivot_low.ffill()
        
        # 填充初始值（使用初始价格）
        pivot_high = pivot_high.fillna(prices.iloc[0])
        pivot_low = pivot_low.fillna(prices.iloc[0])
        
        return {'high': pivot_high, 'low': pivot_low}
    
    def _calculate_fib_levels(self, pivots: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """
        计算斐波那契回调位
        
        回调位计算：从高点向低点回调
        Level = High - (High - Low) * Ratio
        
        Args:
            pivots: 高低点字典
            
        Returns:
            各回调位序列的字典
        """
        high = pivots['high']
        low = pivots['low']
        diff = high - low
        
        levels = {}
        for name, ratio in self.FIB_LEVELS.items():
            levels[name] = high - diff * ratio
        
        return levels
    
    def _calculate_fib_zone(self, close: pd.Series, 
                           fib_levels: Dict[str, pd.Series]) -> pd.Series:
        """
        计算价格所在的斐波那契区域
        
        区域定义：
        0: 高于 23.6%（强势区）
        1: 23.6% - 38.2%
        2: 38.2% - 50%
        3: 50% - 61.8%（黄金区）
        4: 61.8% - 78.6%
        5: 低于 78.6%（超卖区）
        
        Args:
            close: 收盘价
            fib_levels: 斐波那契回调位
            
        Returns:
            区域编号序列
        """
        zone = pd.Series(0, index=close.index)
        
        zone[close < fib_levels['23.6']] = 1
        zone[close < fib_levels['38.2']] = 2
        zone[close < fib_levels['50']] = 3
        zone[close < fib_levels['61.8']] = 4
        zone[close < fib_levels['78.6']] = 5
        
        return zone
    
    def get_current_levels(self, df: pd.DataFrame) -> dict:
        """
        获取当前的斐波那契关键位
        
        Args:
            df: 已计算过斐波那契因子的数据
            
        Returns:
            当前关键位字典
        """
        if 'Fib_38.2' not in df.columns:
            df = self.calculate_features(df)
        
        latest = df.iloc[-1]
        
        return {
            'current_price': latest['close'],
            'pivot_high': latest['Pivot_High'],
            'pivot_low': latest['Pivot_Low'],
            'fib_38.2': latest['Fib_38.2'],
            'fib_50': latest['Fib_50'],
            'fib_61.8': latest['Fib_61.8'],
            'fib_zone': int(latest['Fib_Zone']),
            'fib_score': latest['Fib_Score'],
            'near_key_level': latest['Fib_Score'] > 0
        }


def build_fibonacci_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建斐波那契因子
    
    Args:
        df: 价格数据
        config: 配置参数
        
    Returns:
        包含斐波那契因子的 DataFrame
    """
    calculator = FibonacciFeatures(config)
    return calculator.calculate_features(df)
