"""
策略信号生成模块
整合模型预测和多因子评分
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger("strategy.signal_generator")


class SignalGenerator:
    """
    交易信号生成器
    
    整合多个信号源：
    1. ML 模型预测
    2. 技术因子评分
    3. MACD 信号
    4. 斐波那契得分
    5. 市场状态
    """
    
    SIGNAL_LEVELS = {
        'strong_buy': '强买入',
        'buy': '买入',
        'weak_buy': '弱买入',
        'neutral': '中性',
        'wait': '观望'
    }
    
    def __init__(self, config: dict = None):
        """
        初始化信号生成器
        
        Args:
            config: 策略配置
        """
        self.config = config or {}
        
        # 信号阈值
        self.prob_threshold_high = self.config.get('prob_threshold_high', 0.75)
        self.prob_threshold_mid = self.config.get('prob_threshold_mid', 0.65)
        self.prob_threshold_low = self.config.get('prob_threshold_low', 0.55)
        
        # 因子权重
        self.weights = {
            'model': self.config.get('model_weight', 0.5),
            'technical': self.config.get('technical_weight', 0.2),
            'macd': self.config.get('macd_weight', 0.15),
            'fibonacci': self.config.get('fibonacci_weight', 0.15)
        }
    
    def generate_signal(self, df: pd.DataFrame, 
                       model_prob: float = None) -> dict:
        """
        生成综合交易信号
        
        Args:
            df: 包含各类因子的数据
            model_prob: 模型预测概率（可选）
            
        Returns:
            信号结果字典
        """
        latest = df.iloc[-1]
        
        # 1. 模型信号
        model_score = 0
        if model_prob is not None:
            model_score = model_prob
        elif 'pred_prob' in latest:
            model_score = latest['pred_prob']
        
        # 2. 技术信号评分
        tech_score = self._calc_technical_score(latest)
        
        # 3. MACD 信号评分
        macd_score = self._calc_macd_score(latest)
        
        # 4. 斐波那契评分
        fib_score = self._calc_fib_score(latest)
        
        # 5. 综合评分（加权平均）
        composite_score = (
            model_score * self.weights['model'] +
            tech_score * self.weights['technical'] +
            macd_score * self.weights['macd'] +
            fib_score * self.weights['fibonacci']
        )
        
        # 6. 市场状态调整
        regime_multiplier = self._get_regime_multiplier(latest)
        final_score = composite_score * regime_multiplier
        
        # 7. 确定信号级别
        signal = self._determine_signal(final_score, model_score)
        
        result = {
            'date': str(df.index[-1]),
            'timestamp': datetime.now().isoformat(),
            'signal': signal['level'],
            'signal_cn': self.SIGNAL_LEVELS.get(signal['level'], '未知'),
            'final_score': final_score,
            'model_score': model_score,
            'technical_score': tech_score,
            'macd_score': macd_score,
            'fib_score': fib_score,
            'regime_multiplier': regime_multiplier,
            'action': signal['action'],
            'confidence': signal['confidence']
        }
        
        logger.info(f"信号生成: {result['signal_cn']} (score={final_score:.3f})")
        return result
    
    def _calc_technical_score(self, row: pd.Series) -> float:
        """计算技术因子评分"""
        score = 0.5  # 基准分
        
        # RSI 评分
        if 'RSI_14' in row:
            rsi = row['RSI_14']
            if rsi < 30:
                score += 0.2  # 超卖加分
            elif rsi > 70:
                score -= 0.2  # 超买减分
        
        # ADX 趋势强度
        if 'ADX' in row:
            adx = row['ADX']
            if adx > 25:
                score += 0.1  # 趋势明显
        
        # 布林带位置
        if 'BB_Position' in row:
            bb_pos = row['BB_Position']
            if bb_pos < 0.2:
                score += 0.15  # 接近下轨
            elif bb_pos > 0.8:
                score -= 0.1  # 接近上轨
        
        return max(0, min(1, score))
    
    def _calc_macd_score(self, row: pd.Series) -> float:
        """计算 MACD 评分"""
        score = 0.5
        
        # 金叉信号
        if 'MACD_Cross' in row:
            if row['MACD_Cross'] == 1:
                score += 0.3
            elif row['MACD_Cross'] == -1:
                score -= 0.3
        
        # 底背离
        if 'MACD_Divergence' in row:
            if row['MACD_Divergence'] == 1:
                score += 0.2
            elif row['MACD_Divergence'] == -1:
                score -= 0.2
        
        # Histogram 方向
        if 'MACD_Hist_Change' in row:
            if row['MACD_Hist_Change'] > 0:
                score += 0.1
        
        return max(0, min(1, score))
    
    def _calc_fib_score(self, row: pd.Series) -> float:
        """计算斐波那契评分"""
        score = 0.5
        
        # 综合 Fib_Score
        if 'Fib_Score' in row:
            fib = row['Fib_Score']
            score += fib * 0.1  # 转换为 0-1 分数
        
        # 接近关键位
        if 'Near_Fib_61.8' in row and row['Near_Fib_61.8'] == 1:
            score += 0.2  # 61.8% 黄金分割最重要
        elif 'Near_Fib_50' in row and row['Near_Fib_50'] == 1:
            score += 0.15
        elif 'Near_Fib_38.2' in row and row['Near_Fib_38.2'] == 1:
            score += 0.1
        
        return max(0, min(1, score))
    
    def _get_regime_multiplier(self, row: pd.Series) -> float:
        """获取市场状态乘数"""
        if 'Market_Regime' not in row:
            return 1.0
        
        regime = row['Market_Regime']
        
        # 上涨趋势中增强信号
        if regime == 2:
            return 1.1
        # 下跌趋势中减弱信号
        elif regime == 0:
            return 0.8
        # 震荡趋势保持
        else:
            return 1.0
    
    def _determine_signal(self, score: float, model_prob: float) -> dict:
        """确定信号级别"""
        # 主要看模型概率
        if model_prob >= self.prob_threshold_high:
            return {
                'level': 'strong_buy',
                'action': 'BUY',
                'confidence': 'high'
            }
        elif model_prob >= self.prob_threshold_mid:
            return {
                'level': 'buy',
                'action': 'BUY',
                'confidence': 'medium'
            }
        elif model_prob >= self.prob_threshold_low:
            return {
                'level': 'weak_buy',
                'action': 'CONSIDER',
                'confidence': 'low'
            }
        elif model_prob >= 0.45:
            return {
                'level': 'neutral',
                'action': 'HOLD',
                'confidence': 'neutral'
            }
        else:
            return {
                'level': 'wait',
                'action': 'WAIT',
                'confidence': 'none'
            }
    
    def generate_batch_signals(self, df: pd.DataFrame, 
                              probs: np.ndarray = None) -> pd.DataFrame:
        """
        批量生成信号
        
        Args:
            df: 因子数据
            probs: 模型预测概率数组
            
        Returns:
            带信号的 DataFrame
        """
        result = df.copy()
        
        if probs is None and 'pred_prob' in result.columns:
            probs = result['pred_prob'].values
        elif probs is None:
            probs = np.full(len(df), 0.5)
        
        signals = []
        for i, (idx, row) in enumerate(df.iterrows()):
            sig = self.generate_signal(df.iloc[:i+1], probs[i])
            signals.append(sig['signal_cn'])
        
        result['signal'] = signals
        return result


def generate_today_signal(df: pd.DataFrame, 
                         model_prob: float = None,
                         config: dict = None) -> dict:
    """
    便捷函数：生成今日信号
    
    Args:
        df: 因子数据
        model_prob: 模型预测概率
        config: 配置
        
    Returns:
        信号结果
    """
    generator = SignalGenerator(config)
    return generator.generate_signal(df, model_prob)
