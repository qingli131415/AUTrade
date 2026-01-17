"""
宏观因子模块
获取影响黄金价格的宏观经济数据
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger("features.macro")


class MacroDataFetcher:
    """
    宏观数据获取器
    
    获取影响黄金的关键宏观指标：
    1. 美元指数 (DXY) - 负相关
    2. 10年美债收益率 - 负相关
    3. VIX 恐慌指数 - 正相关（避险）
    4. 黄金ETF持仓 (GLD) - 市场情绪
    5. 实际利率 (TIPS) - 负相关
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
    
    def fetch_dxy(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取美元指数
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            美元指数序列
        """
        try:
            import yfinance as yf
            dxy = yf.download('DX-Y.NYB', start=start_date, end=end_date, progress=False)
            if not dxy.empty:
                series = dxy['Close'].squeeze()
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return series.rename('DXY')
        except Exception as e:
            logger.warning(f"获取DXY失败: {e}")
        
        return pd.Series(dtype=float, name='DXY')
    
    def fetch_us_10y_yield(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取10年美债收益率
        """
        try:
            import yfinance as yf
            tnx = yf.download('^TNX', start=start_date, end=end_date, progress=False)
            if not tnx.empty:
                series = tnx['Close'].squeeze()
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return series.rename('US_10Y_Yield')
        except Exception as e:
            logger.warning(f"获取10年美债收益率失败: {e}")
        
        return pd.Series(dtype=float, name='US_10Y_Yield')
    
    def fetch_vix(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取VIX恐慌指数
        """
        try:
            import yfinance as yf
            vix = yf.download('^VIX', start=start_date, end=end_date, progress=False)
            if not vix.empty:
                series = vix['Close'].squeeze()
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return series.rename('VIX')
        except Exception as e:
            logger.warning(f"获取VIX失败: {e}")
        
        return pd.Series(dtype=float, name='VIX')
    
    def fetch_gold_etf(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取黄金ETF (GLD) 价格作为市场情绪代理
        """
        try:
            import yfinance as yf
            gld = yf.download('GLD', start=start_date, end=end_date, progress=False)
            if not gld.empty:
                series = gld['Close'].squeeze()
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return series.rename('GLD')
        except Exception as e:
            logger.warning(f"获取GLD失败: {e}")
        
        return pd.Series(dtype=float, name='GLD')
    
    def fetch_tips_yield(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取10年TIPS收益率（实际利率代理）
        使用 TIP ETF 的变化率作为代理
        """
        try:
            import yfinance as yf
            tip = yf.download('TIP', start=start_date, end=end_date, progress=False)
            if not tip.empty:
                series = tip['Close'].squeeze()
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return series.rename('TIP')
        except Exception as e:
            logger.warning(f"获取TIPS失败: {e}")
        
        return pd.Series(dtype=float, name='TIP')
    
    def fetch_all(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取所有宏观数据
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            宏观数据 DataFrame
        """
        logger.info(f"获取宏观数据: {start_date} ~ {end_date}")
        
        # 获取各项数据
        dxy = self.fetch_dxy(start_date, end_date)
        us_10y = self.fetch_us_10y_yield(start_date, end_date)
        vix = self.fetch_vix(start_date, end_date)
        gld = self.fetch_gold_etf(start_date, end_date)
        tip = self.fetch_tips_yield(start_date, end_date)
        
        # 合并
        macro_df = pd.DataFrame({
            'DXY': dxy,
            'US_10Y_Yield': us_10y,
            'VIX': vix,
            'GLD': gld,
            'TIP': tip
        })
        
        # 确保索引是 DatetimeIndex
        if not isinstance(macro_df.index, pd.DatetimeIndex):
            macro_df.index = pd.to_datetime(macro_df.index)
        
        # 移除时区信息
        if macro_df.index.tz is not None:
            macro_df.index = macro_df.index.tz_localize(None)
        
        logger.info(f"宏观数据获取完成: {len(macro_df)} 行")
        return macro_df


class MacroFeatures:
    """
    宏观因子计算器
    
    基于宏观数据计算影响黄金的因子
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        self.fetcher = MacroDataFetcher(config)
    
    def calculate_features(self, df: pd.DataFrame, 
                          macro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        计算宏观因子
        
        Args:
            df: 黄金价格数据
            macro_df: 宏观数据（如果不提供则自动获取）
            
        Returns:
            添加宏观因子后的 DataFrame
        """
        result = df.copy()
        
        # 如果没有提供宏观数据，则获取
        if macro_df is None:
            start_date = str(df.index.min().date())
            end_date = str(df.index.max().date())
            macro_df = self.fetcher.fetch_all(start_date, end_date)
        
        if macro_df.empty:
            logger.warning("宏观数据为空，跳过宏观因子计算")
            return result
        
        # 对齐日期
        macro_df = macro_df.reindex(result.index, method='ffill')
        
        # 1. 美元指数因子
        if 'DXY' in macro_df.columns:
            result['DXY'] = macro_df['DXY']
            result['DXY_MA20'] = macro_df['DXY'].rolling(20).mean()
            result['DXY_Change'] = macro_df['DXY'].pct_change(5)
            result['DXY_Trend'] = (macro_df['DXY'] > result['DXY_MA20']).astype(int)
            # 美元走弱利多黄金
            result['DXY_Bullish'] = (result['DXY_Change'] < -0.01).astype(int)
        
        # 2. 美债收益率因子
        if 'US_10Y_Yield' in macro_df.columns:
            result['US_10Y_Yield'] = macro_df['US_10Y_Yield']
            result['Yield_Change'] = macro_df['US_10Y_Yield'].diff(5)
            result['Yield_MA20'] = macro_df['US_10Y_Yield'].rolling(20).mean()
            # 收益率下降利多黄金
            result['Yield_Bullish'] = (result['Yield_Change'] < 0).astype(int)
        
        # 3. VIX 恐慌因子
        if 'VIX' in macro_df.columns:
            result['VIX'] = macro_df['VIX']
            result['VIX_MA20'] = macro_df['VIX'].rolling(20).mean()
            result['VIX_Spike'] = (macro_df['VIX'] > result['VIX_MA20'] * 1.2).astype(int)
            # VIX飙升利多黄金（避险）
            result['VIX_Bullish'] = result['VIX_Spike']
        
        # 4. 黄金ETF动量
        if 'GLD' in macro_df.columns:
            result['GLD'] = macro_df['GLD']
            result['GLD_Momentum'] = macro_df['GLD'].pct_change(10)
            result['GLD_MA20'] = macro_df['GLD'].rolling(20).mean()
            result['GLD_Trend'] = (macro_df['GLD'] > result['GLD_MA20']).astype(int)
        
        # 5. 实际利率代理
        if 'TIP' in macro_df.columns:
            result['TIP'] = macro_df['TIP']
            result['TIP_Change'] = macro_df['TIP'].pct_change(10)
            # TIPS上涨意味着实际利率下降，利多黄金
            result['Real_Rate_Bullish'] = (result['TIP_Change'] > 0).astype(int)
        
        # 6. 综合宏观评分
        bullish_cols = ['DXY_Bullish', 'Yield_Bullish', 'VIX_Bullish', 'Real_Rate_Bullish']
        available_cols = [c for c in bullish_cols if c in result.columns]
        if available_cols:
            result['Macro_Bullish_Score'] = result[available_cols].sum(axis=1)
            result['Macro_Bullish_Pct'] = result['Macro_Bullish_Score'] / len(available_cols)
        
        logger.info("宏观因子计算完成")
        return result
    
    def get_current_macro_signal(self, df: pd.DataFrame) -> dict:
        """
        获取当前宏观信号
        
        Args:
            df: 包含宏观因子的数据
            
        Returns:
            当前宏观信号
        """
        latest = df.iloc[-1]
        
        signals = {}
        
        # 美元
        if 'DXY_Trend' in latest:
            signals['dxy'] = {
                'value': latest.get('DXY', None),
                'trend': '走强' if latest['DXY_Trend'] == 1 else '走弱',
                'gold_impact': '利空' if latest['DXY_Trend'] == 1 else '利多'
            }
        
        # 利率
        if 'Yield_Bullish' in latest:
            signals['yield'] = {
                'value': latest.get('US_10Y_Yield', None),
                'direction': '上升' if latest['Yield_Bullish'] == 0 else '下降',
                'gold_impact': '利空' if latest['Yield_Bullish'] == 0 else '利多'
            }
        
        # VIX
        if 'VIX_Spike' in latest:
            signals['vix'] = {
                'value': latest.get('VIX', None),
                'status': '恐慌' if latest['VIX_Spike'] == 1 else '平静',
                'gold_impact': '利多' if latest['VIX_Spike'] == 1 else '中性'
            }
        
        # 综合评分
        if 'Macro_Bullish_Score' in latest:
            score = latest['Macro_Bullish_Score']
            if score >= 3:
                macro_regime = '强烈看多'
            elif score >= 2:
                macro_regime = '偏多'
            elif score >= 1:
                macro_regime = '中性'
            else:
                macro_regime = '偏空'
            
            signals['overall'] = {
                'score': int(score),
                'regime': macro_regime
            }
        
        return signals


def build_macro_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    便捷函数：构建宏观因子
    
    Args:
        df: 黄金价格数据
        config: 配置
        
    Returns:
        包含宏观因子的 DataFrame
    """
    calculator = MacroFeatures(config)
    return calculator.calculate_features(df)
