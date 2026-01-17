"""
数据处理器
负责数据清洗、对齐、缺失处理
"""
from typing import Optional, List
import pandas as pd
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("data.processor")


class DataProcessor:
    """
    数据处理器
    
    功能：
    1. 数据清洗与标准化
    2. 缺失值处理
    3. 异常值检测与处理
    4. 数据对齐
    """
    
    def __init__(self, config: dict = None):
        """
        初始化数据处理器
        
        Args:
            config: 处理配置
        """
        self.config = config or {}
        
        # 默认配置
        self.max_interpolate_gap = self.config.get('max_interpolate_gap', 3)
        self.anomaly_threshold = self.config.get('anomaly_threshold', 0.10)
    
    def clean_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清洗 OHLCV 数据
        
        Args:
            df: 原始数据
            
        Returns:
            清洗后的数据
        """
        if df.empty:
            return df
        
        cleaned = df.copy()
        
        # 确保索引是日期类型
        if not isinstance(cleaned.index, pd.DatetimeIndex):
            if 'date' in cleaned.columns:
                cleaned['date'] = pd.to_datetime(cleaned['date'])
                cleaned = cleaned.set_index('date')
            else:
                cleaned.index = pd.to_datetime(cleaned.index)
        
        # 按日期排序
        cleaned = cleaned.sort_index()
        
        # 移除重复索引
        cleaned = cleaned[~cleaned.index.duplicated(keep='last')]
        
        # 确保数值列
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'open_interest']
        for col in numeric_cols:
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')
        
        # 处理无效价格（小于等于0）
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in cleaned.columns:
                cleaned.loc[cleaned[col] <= 0, col] = np.nan
        
        logger.debug(f"数据清洗完成: {len(df)} -> {len(cleaned)} 行")
        return cleaned
    
    def handle_missing(self, df: pd.DataFrame, 
                       method: str = 'interpolate') -> pd.DataFrame:
        """
        处理缺失值
        
        规则：
        - 价格数据缺失 < 3 日：线性插值
        - 价格数据缺失 >= 3 日：保留 NaN（需人工处理）
        - 成交量缺失：使用0填充
        
        Args:
            df: 数据
            method: 处理方法 ('interpolate', 'ffill', 'drop')
            
        Returns:
            处理后的数据
        """
        if df.empty:
            return df
        
        result = df.copy()
        
        # 统计缺失
        missing_before = result.isna().sum()
        
        # 价格列插值
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col not in result.columns:
                continue
            
            # 计算连续缺失长度
            is_missing = result[col].isna()
            
            if method == 'interpolate':
                # 只对短期缺失进行插值
                gap_groups = (is_missing != is_missing.shift()).cumsum()
                gap_sizes = is_missing.groupby(gap_groups).transform('sum')
                
                # 短期缺失用插值
                short_gaps = gap_sizes <= self.max_interpolate_gap
                result.loc[short_gaps, col] = result[col].interpolate(
                    method='linear', limit=self.max_interpolate_gap
                )
            elif method == 'ffill':
                result[col] = result[col].ffill()
        
        # 成交量用0填充
        if 'volume' in result.columns:
            result['volume'] = result['volume'].fillna(0)
        
        if 'open_interest' in result.columns:
            result['open_interest'] = result['open_interest'].ffill().fillna(0)
        
        # 记录处理结果
        missing_after = result.isna().sum()
        logger.debug(f"缺失值处理: {missing_before.sum()} -> {missing_after.sum()}")
        
        return result
    
    def detect_anomalies(self, df: pd.DataFrame, 
                         column: str = 'close') -> pd.DataFrame:
        """
        检测价格异常
        
        异常定义：单日涨跌幅 > 10%
        
        Args:
            df: 数据
            column: 检测列
            
        Returns:
            异常记录 DataFrame
        """
        if df.empty or column not in df.columns:
            return pd.DataFrame()
        
        returns = df[column].pct_change()
        anomalies = df[abs(returns) > self.anomaly_threshold].copy()
        
        if not anomalies.empty:
            anomalies['daily_return'] = returns[anomalies.index]
            logger.warning(f"检测到 {len(anomalies)} 个价格异常")
        
        return anomalies
    
    def fill_trading_calendar(self, df: pd.DataFrame, 
                              calendar: pd.DatetimeIndex = None) -> pd.DataFrame:
        """
        按交易日历补齐数据
        
        Args:
            df: 数据
            calendar: 交易日历索引（可选）
            
        Returns:
            补齐后的数据
        """
        if df.empty:
            return df
        
        if calendar is None:
            # 生成工作日日历
            full_range = pd.date_range(
                start=df.index.min(),
                end=df.index.max(),
                freq='B'  # 工作日
            )
        else:
            full_range = calendar
        
        # 重新索引
        result = df.reindex(full_range)
        
        # 处理新增的缺失
        result = self.handle_missing(result)
        
        return result
    
    def align_multi_source(self, dataframes: dict, 
                           base_index: pd.DatetimeIndex = None,
                           method: str = 'ffill') -> pd.DataFrame:
        """
        对齐多个数据源
        
        Args:
            dataframes: 数据字典 {name: df}
            base_index: 基准日期索引
            method: 填充方法
            
        Returns:
            对齐后的数据
        """
        if not dataframes:
            return pd.DataFrame()
        
        # 确定基准索引
        if base_index is None:
            # 使用第一个非空 DataFrame 的索引
            for name, df in dataframes.items():
                if not df.empty:
                    base_index = df.index
                    break
        
        if base_index is None:
            return pd.DataFrame()
        
        # 初始化结果
        result = pd.DataFrame(index=base_index)
        
        # 逐个合并
        for name, df in dataframes.items():
            if df.empty:
                continue
            
            # 添加前缀避免列名冲突
            renamed = df.add_prefix(f"{name}_")
            
            # 与基准对齐
            aligned = renamed.reindex(base_index)
            
            # 填充
            if method == 'ffill':
                aligned = aligned.ffill()
            elif method == 'bfill':
                aligned = aligned.bfill()
            
            result = result.join(aligned)
        
        logger.info(f"数据对齐完成: {len(result)} 行, {len(result.columns)} 列")
        return result
    
    def resample_to_weekly(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        将日线数据重采样为周线
        
        Args:
            df: 日线数据
            
        Returns:
            周线数据
        """
        if df.empty:
            return df
        
        agg_rules = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'open_interest': 'last'
        }
        
        # 只对存在的列进行聚合
        agg_rules = {k: v for k, v in agg_rules.items() if k in df.columns}
        
        return df.resample('W').agg(agg_rules)
    
    def calculate_returns(self, df: pd.DataFrame, 
                          periods: List[int] = None) -> pd.DataFrame:
        """
        计算多周期收益率
        
        Args:
            df: 价格数据（需包含 close 列）
            periods: 收益率周期列表
            
        Returns:
            包含收益率的数据
        """
        if 'close' not in df.columns:
            raise ValueError("数据需包含 close 列")
        
        if periods is None:
            periods = [1, 5, 10, 20]
        
        result = df.copy()
        
        for period in periods:
            result[f'return_{period}d'] = df['close'].pct_change(period)
        
        return result
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        准备特征数据（完整流程）
        
        流程：
        1. 清洗数据
        2. 处理缺失
        3. 检测异常
        4. 计算基础收益率
        
        Args:
            df: 原始数据
            
        Returns:
            准备好的特征数据
        """
        # 1. 清洗
        cleaned = self.clean_ohlcv(df)
        
        # 2. 处理缺失
        processed = self.handle_missing(cleaned)
        
        # 3. 检测异常（仅记录，不处理）
        anomalies = self.detect_anomalies(processed)
        if not anomalies.empty:
            logger.warning(f"发现 {len(anomalies)} 个异常数据点")
        
        # 4. 计算收益率
        result = self.calculate_returns(processed)
        
        logger.info(f"特征数据准备完成: {len(result)} 行")
        return result
