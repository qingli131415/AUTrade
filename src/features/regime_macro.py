"""
宏观驱动的市场 Regime 识别
结合技术面和宏观面判断牛熊
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional

from src.utils.logger import get_logger

logger = get_logger("features.regime_macro")


class MacroRegimeDetector:
    """
    宏观驱动的市场状态检测器
    
    综合以下因素判断市场 regime:
    1. 技术面趋势
    2. 宏观环境
    3. 央行政策倾向
    
    Regime 类型:
    0: 熊市 (美元强+加息+风险偏好)
    1: 震荡 (因素混合)
    2: 牛市 (美元弱+降息+避险)
    """
    
    REGIME_NAMES = {
        0: '宏观利空',
        1: '宏观中性',
        2: '宏观利多'
    }
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        
        # 阈值配置
        self.bullish_threshold = self.config.get('bullish_threshold', 0.6)
        self.bearish_threshold = self.config.get('bearish_threshold', 0.3)
    
    def detect_regime(self, df: pd.DataFrame) -> pd.Series:
        """
        检测市场 regime
        
        Args:
            df: 包含宏观因子和技术因子的数据
            
        Returns:
            Regime 序列 (0=熊, 1=震荡, 2=牛)
        """
        # 技术面趋势分数
        tech_score = self._calc_tech_trend_score(df)
        
        # 宏观面分数
        macro_score = self._calc_macro_score(df)
        
        # 综合分数（技术60% + 宏观40%）
        tech_weight = self.config.get('tech_weight', 0.6)
        macro_weight = self.config.get('macro_weight', 0.4)
        
        combined_score = tech_score * tech_weight + macro_score * macro_weight
        
        # 确定 regime
        regime = pd.Series(1, index=df.index)  # 默认震荡
        regime[combined_score >= self.bullish_threshold] = 2  # 牛市
        regime[combined_score <= self.bearish_threshold] = 0  # 熊市
        
        return regime.astype(int)
    
    def _calc_tech_trend_score(self, df: pd.DataFrame) -> pd.Series:
        """计算技术面趋势分数 (0-1)"""
        score = pd.Series(0.5, index=df.index)  # 基准分
        
        close = df['close']
        
        # MA趋势
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        
        # 价格 > MA20: +0.15
        score += (close > ma20).astype(float) * 0.15
        # MA20 > MA60: +0.15
        score += (ma20 > ma60).astype(float) * 0.15
        # 价格创20日新高: +0.1
        score += (close >= close.rolling(20).max()).astype(float) * 0.1
        # 价格创20日新低: -0.2
        score -= (close <= close.rolling(20).min()).astype(float) * 0.2
        
        # 动量
        momentum_10 = close.pct_change(10)
        score += (momentum_10 > 0.02).astype(float) * 0.1
        score -= (momentum_10 < -0.02).astype(float) * 0.1
        
        return score.clip(0, 1).fillna(0.5)
    
    def _calc_macro_score(self, df: pd.DataFrame) -> pd.Series:
        """计算宏观面分数 (0-1)"""
        score = pd.Series(0.5, index=df.index)  # 基准分
        
        # 使用宏观因子（如果存在）
        if 'Macro_Bullish_Pct' in df.columns:
            # 直接使用宏观看多百分比
            score = df['Macro_Bullish_Pct'].fillna(0.5)
        else:
            # 如果没有宏观数据，使用代理指标
            # 波动率上升可能意味着避险需求
            if 'Volatility_20D' in df.columns:
                vol_increasing = df['Volatility_20D'] > df['Volatility_20D'].rolling(60).mean()
                score += vol_increasing.astype(float) * 0.1
        
        return score.clip(0, 1).fillna(0.5)
    
    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算宏观 regime 因子
        
        Args:
            df: 价格和宏观数据
            
        Returns:
            添加 regime 因子后的 DataFrame
        """
        result = df.copy()
        
        # 检测 regime
        result['Macro_Regime'] = self.detect_regime(df)
        
        # Regime 持续天数
        regime_change = result['Macro_Regime'].diff().ne(0).cumsum()
        result['Macro_Regime_Duration'] = regime_change.groupby(regime_change).cumcount() + 1
        
        # Regime 转换信号
        result['Macro_Regime_Change'] = result['Macro_Regime'].diff().fillna(0).astype(int)
        
        # 从熊转牛
        result['Macro_Turn_Bullish'] = (
            (result['Macro_Regime'] == 2) & 
            (result['Macro_Regime'].shift(1) == 0)
        ).astype(int)
        
        # 从牛转熊
        result['Macro_Turn_Bearish'] = (
            (result['Macro_Regime'] == 0) & 
            (result['Macro_Regime'].shift(1) == 2)
        ).astype(int)
        
        # One-hot 编码
        for i in range(3):
            result[f'Macro_Regime_{i}'] = (result['Macro_Regime'] == i).astype(int)
        
        # 策略调整建议
        # 牛市: 降低入场阈值, 增加持仓时间
        # 熊市: 提高入场阈值, 减少持仓
        result['Suggested_Threshold_Adj'] = result['Macro_Regime'].map({
            0: 0.1,   # 熊市加10%阈值
            1: 0.0,   # 震荡不变
            2: -0.15  # 牛市降15%阈值
        }).fillna(0)
        
        logger.info("宏观 Regime 因子计算完成")
        return result
    
    def get_current_regime(self, df: pd.DataFrame) -> dict:
        """
        获取当前宏观 regime
        
        Args:
            df: 包含 regime 因子的数据
            
        Returns:
            当前 regime 信息
        """
        if 'Macro_Regime' not in df.columns:
            df = self.calculate_features(df)
        
        latest = df.iloc[-1]
        regime = int(latest['Macro_Regime'])
        
        # 信号阈值调整建议
        base_threshold = 0.65
        adjusted_threshold = base_threshold + latest.get('Suggested_Threshold_Adj', 0)
        
        return {
            'regime': regime,
            'regime_name': self.REGIME_NAMES.get(regime, '未知'),
            'duration': int(latest.get('Macro_Regime_Duration', 1)),
            'suggested_threshold': adjusted_threshold,
            'recommendation': self._get_recommendation(regime)
        }
    
    def _get_recommendation(self, regime: int) -> str:
        """获取策略建议"""
        if regime == 2:
            return "宏观利多：建议降低入场阈值，积极做多"
        elif regime == 0:
            return "宏观利空：建议提高入场阈值，谨慎操作"
        else:
            return "宏观中性：使用标准策略参数"


class AdaptiveThresholdManager:
    """
    自适应阈值管理器
    
    根据市场 regime 动态调整入场阈值
    """
    
    def __init__(self, base_threshold: float = 0.65):
        self.base_threshold = base_threshold
        
        # 不同 regime 的阈值调整
        self.regime_adjustments = {
            0: 0.10,   # 熊市：更严格 (+10%)
            1: 0.00,   # 震荡：标准
            2: -0.15   # 牛市：更宽松 (-15%)
        }
    
    def get_threshold(self, regime: int) -> float:
        """
        获取当前阈值
        
        Args:
            regime: 市场 regime (0/1/2)
            
        Returns:
            调整后的阈值
        """
        adj = self.regime_adjustments.get(regime, 0)
        threshold = self.base_threshold + adj
        return max(0.3, min(0.9, threshold))  # 限制在 30%-90%
    
    def generate_adaptive_signals(self, df: pd.DataFrame, 
                                  probs: pd.Series) -> pd.Series:
        """
        生成自适应信号
        
        Args:
            df: 包含 Macro_Regime 的数据
            probs: 模型预测概率
            
        Returns:
            信号序列
        """
        if 'Macro_Regime' not in df.columns:
            # 使用固定阈值
            return (probs >= self.base_threshold).astype(int)
        
        signals = pd.Series(0, index=df.index)
        
        for regime in [0, 1, 2]:
            mask = df['Macro_Regime'] == regime
            threshold = self.get_threshold(regime)
            signals[mask] = (probs[mask] >= threshold).astype(int)
        
        return signals


def build_macro_regime_features(df: pd.DataFrame, 
                                config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建宏观 regime 因子
    
    Args:
        df: 价格数据
        config: 配置
        
    Returns:
        包含宏观 regime 因子的 DataFrame
    """
    detector = MacroRegimeDetector(config)
    return detector.calculate_features(df)
