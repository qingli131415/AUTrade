"""
市场状态识别模块
使用隐马尔可夫模型（HMM）识别市场 regime
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional

from src.utils.logger import get_logger

logger = get_logger("features.market_regime")


class MarketRegimeDetector:
    """
    市场状态检测器
    
    使用 HMM 识别三种市场状态：
    0: 调整/下跌
    1: 震荡
    2: 上涨趋势
    """
    
    REGIME_NAMES = {
        0: '下跌调整',
        1: '震荡盘整',
        2: '上涨趋势'
    }
    
    def __init__(self, config: dict = None):
        """
        初始化市场状态检测器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        self.n_states = self.config.get('n_states', 3)
        self.n_iter = self.config.get('n_iter', 100)
        self.model = None
        self._is_fitted = False
    
    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        准备 HMM 输入特征
        
        特征：
        1. 收益率
        2. 波动率
        3. 成交量变化
        
        Args:
            df: 价格数据
            
        Returns:
            特征矩阵
        """
        features = pd.DataFrame(index=df.index)
        
        # 1. 收益率
        features['return'] = df['close'].pct_change()
        
        # 2. 5日滚动波动率
        features['volatility'] = df['close'].pct_change().rolling(5).std()
        
        # 3. 成交量变化率
        if 'volume' in df.columns:
            features['volume_change'] = df['volume'].pct_change()
        else:
            features['volume_change'] = 0
        
        # 4. 动量
        features['momentum'] = df['close'].pct_change(5)
        
        # 处理缺失值
        features = features.fillna(0)
        
        # 处理极端值
        features = features.clip(-0.1, 0.1)
        
        return features.values
    
    def fit(self, df: pd.DataFrame):
        """
        训练 HMM 模型
        
        Args:
            df: 训练数据
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            logger.warning("hmmlearn 未安装，使用简化版 regime 检测")
            self._is_fitted = False
            return
        
        X = self._prepare_features(df)
        
        # 创建并训练模型
        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type='full',
            n_iter=self.n_iter,
            random_state=42
        )
        
        self.model.fit(X)
        self._is_fitted = True
        
        logger.info(f"HMM 模型训练完成: {self.n_states} 个状态")
    
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """
        预测市场状态
        
        Args:
            df: 价格数据
            
        Returns:
            市场状态序列
        """
        if not self._is_fitted:
            # 使用简化版检测
            return self._simple_regime_detection(df)
        
        X = self._prepare_features(df)
        states = self.model.predict(X)
        
        # 重新排序状态（确保 0=下跌, 2=上涨）
        states = self._reorder_states(df, states)
        
        return pd.Series(states, index=df.index, name='market_regime')
    
    def _simple_regime_detection(self, df: pd.DataFrame) -> pd.Series:
        """
        简化版市场状态检测（不使用 HMM）
        
        基于均线和动量的规则：
        - 价格 > MA20 且 MA20 > MA60: 上涨(2)
        - 价格 < MA20 且 MA20 < MA60: 下跌(0)
        - 其他: 震荡(1)
        
        Args:
            df: 价格数据
            
        Returns:
            市场状态序列
        """
        close = df['close']
        
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        
        regime = pd.Series(1, index=df.index)  # 默认震荡
        
        # 上涨趋势
        uptrend = (close > ma20) & (ma20 > ma60)
        regime[uptrend] = 2
        
        # 下跌趋势
        downtrend = (close < ma20) & (ma20 < ma60)
        regime[downtrend] = 0
        
        return regime.fillna(1).astype(int)
    
    def _reorder_states(self, df: pd.DataFrame, states: np.ndarray) -> np.ndarray:
        """
        根据平均收益率重新排序状态
        
        Args:
            df: 价格数据
            states: 原始状态序列
            
        Returns:
            重新排序后的状态
        """
        returns = df['close'].pct_change().values
        
        # 计算每个状态的平均收益
        state_returns = {}
        for s in range(self.n_states):
            mask = states == s
            if mask.sum() > 0:
                state_returns[s] = np.nanmean(returns[mask])
            else:
                state_returns[s] = 0
        
        # 按收益排序：最低=0(下跌), 最高=2(上涨)
        sorted_states = sorted(state_returns.keys(), key=lambda x: state_returns[x])
        
        # 创建映射
        mapping = {old: new for new, old in enumerate(sorted_states)}
        
        return np.array([mapping[s] for s in states])
    
    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算市场状态相关因子
        
        Args:
            df: 价格数据
            
        Returns:
            添加市场状态因子后的 DataFrame
        """
        result = df.copy()
        
        # 如果模型未训练，先训练
        if not self._is_fitted:
            self.fit(df)
        
        # 预测状态
        result['Market_Regime'] = self.predict(df)
        
        # 状态持续天数
        regime_change = result['Market_Regime'].diff().ne(0).cumsum()
        result['Regime_Duration'] = regime_change.groupby(regime_change).cumcount() + 1
        
        # 状态转换信号
        result['Regime_Change'] = result['Market_Regime'].diff().fillna(0).astype(int)
        
        # 从下跌转上涨（买入信号）
        result['Regime_Turn_Bullish'] = (
            (result['Market_Regime'] == 2) & 
            (result['Market_Regime'].shift(1) == 0)
        ).astype(int)
        
        # 从上涨转下跌（卖出信号）
        result['Regime_Turn_Bearish'] = (
            (result['Market_Regime'] == 0) & 
            (result['Market_Regime'].shift(1) == 2)
        ).astype(int)
        
        # One-hot 编码
        for i in range(self.n_states):
            result[f'Regime_{i}'] = (result['Market_Regime'] == i).astype(int)
        
        logger.info("市场状态因子计算完成")
        return result
    
    def get_current_regime(self, df: pd.DataFrame) -> dict:
        """
        获取当前市场状态
        
        Args:
            df: 价格数据
            
        Returns:
            当前状态信息
        """
        if 'Market_Regime' not in df.columns:
            df = self.calculate_features(df)
        
        latest = df.iloc[-1]
        
        return {
            'regime': int(latest['Market_Regime']),
            'regime_name': self.REGIME_NAMES.get(int(latest['Market_Regime']), '未知'),
            'duration': int(latest['Regime_Duration']),
            'is_trending': int(latest['Market_Regime']) in [0, 2]
        }


def build_market_regime_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建市场状态因子
    
    Args:
        df: 价格数据
        config: 配置参数
        
    Returns:
        包含市场状态因子的 DataFrame
    """
    detector = MarketRegimeDetector(config)
    return detector.calculate_features(df)
