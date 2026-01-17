"""
可靠的多源宏观数据模块
使用 TuShare + AkShare 双源备份
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("features.macro_reliable")


class ReliableMacroDataFetcher:
    """
    可靠的宏观数据获取器
    
    数据源优先级：
    1. TuShare (需要token，数据质量高)
    2. AkShare (免费，覆盖面广)
    
    获取指标：
    - 美元人民币汇率 (代替DXY)
    - 中国10年国债收益率
    - Shibor利率
    - 黄金ETF数据
    - 央行黄金储备
    """
    
    def __init__(self, config: dict = None):
        self.config = config or load_config()
        self._init_tushare()
    
    def _init_tushare(self):
        """初始化 TuShare"""
        try:
            import tushare as ts
            token = self.config.get('data_sources', {}).get('tushare', {}).get('token', '')
            if token:
                ts.set_token(token)
                self.pro = ts.pro_api()
                self.tushare_available = True
                logger.info("TuShare 初始化成功")
            else:
                self.tushare_available = False
        except Exception as e:
            logger.warning(f"TuShare 初始化失败: {e}")
            self.tushare_available = False
    
    def fetch_usd_cny(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取美元人民币汇率（作为美元强弱指标）
        """
        # 方法1: TuShare 外汇数据
        if self.tushare_available:
            try:
                df = self.pro.fx_daily(
                    ts_code='USDCNY.FXCM',
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', '')
                )
                if df is not None and not df.empty:
                    df['trade_date'] = pd.to_datetime(df['trade_date'])
                    df = df.set_index('trade_date').sort_index()
                    logger.info(f"TuShare 获取 USD/CNY: {len(df)} 行")
                    return df['close'].rename('USD_CNY')
            except Exception as e:
                logger.warning(f"TuShare USD/CNY 失败: {e}")
        
        # 方法2: AkShare
        try:
            import akshare as ak
            df = ak.currency_boc_sina(symbol="美元", start_date=start_date, end_date=end_date)
            if df is not None and not df.empty:
                df['日期'] = pd.to_datetime(df['日期'])
                df = df.set_index('日期').sort_index()
                logger.info(f"AkShare 获取 USD/CNY: {len(df)} 行")
                return df['中行汇买价'].astype(float).rename('USD_CNY') / 100
        except Exception as e:
            logger.warning(f"AkShare USD/CNY 失败: {e}")
        
        return pd.Series(dtype=float, name='USD_CNY')
    
    def fetch_china_10y_yield(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取中国10年国债收益率
        """
        # 方法1: TuShare
        if self.tushare_available:
            try:
                df = self.pro.yc_cb(
                    ts_code='1001.CB',  # 国债收益率曲线
                    curve_type='0',
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', '')
                )
                if df is not None and not df.empty:
                    df['trade_date'] = pd.to_datetime(df['trade_date'])
                    df = df.set_index('trade_date').sort_index()
                    if 'yield' in df.columns:
                        logger.info(f"TuShare 获取中国10Y国债: {len(df)} 行")
                        return df['yield'].rename('CN_10Y_Yield')
            except Exception as e:
                logger.warning(f"TuShare 中国10Y 失败: {e}")
        
        # 方法2: AkShare
        try:
            import akshare as ak
            df = ak.bond_china_yield(start_date=start_date, end_date=end_date)
            if df is not None and not df.empty:
                df['日期'] = pd.to_datetime(df['日期'])
                df = df.set_index('日期').sort_index()
                if '中国国债收益率10年' in df.columns:
                    logger.info(f"AkShare 获取中国10Y国债: {len(df)} 行")
                    return df['中国国债收益率10年'].astype(float).rename('CN_10Y_Yield')
        except Exception as e:
            logger.warning(f"AkShare 中国10Y 失败: {e}")
        
        return pd.Series(dtype=float, name='CN_10Y_Yield')
    
    def fetch_shibor(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取 Shibor 利率 (反映国内货币政策)
        """
        # 方法1: TuShare
        if self.tushare_available:
            try:
                df = self.pro.shibor(
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', '')
                )
                if df is not None and not df.empty:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.set_index('date').sort_index()
                    logger.info(f"TuShare 获取 Shibor: {len(df)} 行")
                    return df[['on', '1w', '1m', '3m']].rename(columns={
                        'on': 'Shibor_ON',
                        '1w': 'Shibor_1W', 
                        '1m': 'Shibor_1M',
                        '3m': 'Shibor_3M'
                    })
            except Exception as e:
                logger.warning(f"TuShare Shibor 失败: {e}")
        
        # 方法2: AkShare
        try:
            import akshare as ak
            df = ak.rate_interbank(market="上海银行同业拆借市场", symbol="Shibor人民币", indicator="3月")
            if df is not None and not df.empty:
                df['报告日'] = pd.to_datetime(df['报告日'])
                df = df.set_index('报告日').sort_index()
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                logger.info(f"AkShare 获取 Shibor: {len(df)} 行")
                return pd.DataFrame({'Shibor_3M': df['利率'].astype(float)})
        except Exception as e:
            logger.warning(f"AkShare Shibor 失败: {e}")
        
        return pd.DataFrame()
    
    def fetch_gold_etf(self, start_date: str, end_date: str) -> pd.Series:
        """
        获取黄金ETF数据 (国内518880)
        """
        # 方法1: TuShare
        if self.tushare_available:
            try:
                df = self.pro.fund_daily(
                    ts_code='518880.SH',  # 华安黄金ETF
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', '')
                )
                if df is not None and not df.empty:
                    df['trade_date'] = pd.to_datetime(df['trade_date'])
                    df = df.set_index('trade_date').sort_index()
                    logger.info(f"TuShare 获取黄金ETF: {len(df)} 行")
                    return df['close'].rename('Gold_ETF')
            except Exception as e:
                logger.warning(f"TuShare 黄金ETF 失败: {e}")
        
        # 方法2: AkShare
        try:
            import akshare as ak
            df = ak.fund_etf_hist_sina(symbol="sh518880")
            if df is not None and not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date').sort_index()
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                logger.info(f"AkShare 获取黄金ETF: {len(df)} 行")
                return df['close'].astype(float).rename('Gold_ETF')
        except Exception as e:
            logger.warning(f"AkShare 黄金ETF 失败: {e}")
        
        return pd.Series(dtype=float, name='Gold_ETF')
    
    def fetch_pboc_gold_reserve(self) -> pd.DataFrame:
        """
        获取央行黄金储备数据
        """
        try:
            import akshare as ak
            df = ak.macro_china_gold_currency()
            if df is not None and not df.empty:
                df['月份'] = pd.to_datetime(df['月份'])
                df = df.set_index('月份').sort_index()
                logger.info(f"获取央行黄金储备: {len(df)} 行")
                return df[['黄金储备']].rename(columns={'黄金储备': 'PBOC_Gold'})
        except Exception as e:
            logger.warning(f"央行黄金储备获取失败: {e}")
        
        return pd.DataFrame()
    
    def fetch_all(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取所有宏观数据（使用AkShare可靠接口）
        """
        logger.info(f"获取宏观数据: {start_date} ~ {end_date}")
        
        macro_data = {}
        
        # 1. 中美国债收益率 (最可靠)
        try:
            import akshare as ak
            df = ak.bond_zh_us_rate()
            if df is not None and not df.empty:
                df['日期'] = pd.to_datetime(df['日期'])
                df = df.set_index('日期').sort_index()
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                
                if '中国国债收益率10年' in df.columns:
                    macro_data['CN_10Y_Yield'] = df['中国国债收益率10年'].astype(float)
                if '美国国债收益率10年' in df.columns:
                    macro_data['US_10Y_Yield'] = df['美国国债收益率10年'].astype(float)
                
                logger.info(f"获取国债收益率: {len(df)} 行")
        except Exception as e:
            logger.warning(f"国债收益率获取失败: {e}")
        
        # 2. 黄金ETF (518880)
        try:
            import akshare as ak
            df = ak.fund_etf_hist_em(symbol="518880", period="daily", adjust="qfq")
            if df is not None and not df.empty:
                df['日期'] = pd.to_datetime(df['日期'])
                df = df.set_index('日期').sort_index()
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                macro_data['Gold_ETF'] = df['收盘'].astype(float)
                logger.info(f"获取黄金ETF: {len(df)} 行")
        except Exception as e:
            logger.warning(f"黄金ETF获取失败: {e}")
        
        # 3. 外汇即期报价 (USD/CNY)
        try:
            import akshare as ak
            df = ak.fx_spot_quote()
            if df is not None and not df.empty:
                usd_row = df[df['货币对'].str.contains('USD/CNY', na=False)]
                if not usd_row.empty:
                    # 只能获取当前值，创建单点数据
                    current_rate = float(usd_row['最新价'].iloc[0])
                    logger.info(f"当前 USD/CNY: {current_rate}")
                    # 无法获取历史，跳过
        except Exception as e:
            logger.warning(f"外汇报价获取失败: {e}")
        
        if not macro_data:
            logger.warning("所有宏观数据源都失败了")
            return pd.DataFrame()
        
        # 合并数据
        macro_df = pd.DataFrame(macro_data)
        
        logger.info(f"宏观数据获取完成: {len(macro_df)} 行, {len(macro_df.columns)} 列")
        return macro_df


class MacroBullBearScorer:
    """
    基于宏观因子的牛熊评分器
    
    评分范围: 0-100
    - 80-100: 强牛市
    - 60-80: 弱牛市
    - 40-60: 震荡
    - 20-40: 弱熊市
    - 0-20: 强熊市
    """
    
    REGIME_THRESHOLDS = {
        'strong_bull': 80,
        'weak_bull': 60,
        'sideways': 40,
        'weak_bear': 20
    }
    
    REGIME_NAMES = {
        'strong_bull': '强牛市',
        'weak_bull': '弱牛市',
        'sideways': '震荡市',
        'weak_bear': '弱熊市',
        'strong_bear': '强熊市'
    }
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        self.fetcher = ReliableMacroDataFetcher(config)
    
    def calculate_score(self, df: pd.DataFrame, macro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        计算宏观牛熊评分
        
        Args:
            df: 黄金价格数据
            macro_df: 宏观数据（可选）
            
        Returns:
            包含评分的 DataFrame
        """
        result = df.copy()
        
        # 获取宏观数据
        if macro_df is None:
            start_date = str(df.index.min().date())
            end_date = str(df.index.max().date())
            macro_df = self.fetcher.fetch_all(start_date, end_date)
        
        # 初始化评分
        score = pd.Series(50.0, index=df.index)  # 基准分50
        
        if not macro_df.empty:
            # 对齐日期
            macro_aligned = macro_df.reindex(df.index, method='ffill')
            
            # 1. 美元因子 (美元走弱利多黄金)
            if 'USD_CNY' in macro_aligned.columns:
                usd_change = macro_aligned['USD_CNY'].pct_change(20)  # 20日变化
                # 美元贬值加分，升值减分
                usd_score = -usd_change * 100  # -5%变化 = +5分
                score += usd_score.fillna(0).clip(-15, 15)
                result['USD_CNY'] = macro_aligned['USD_CNY']
            
            # 2. 利率因子 (利率下降利多黄金)
            if 'CN_10Y_Yield' in macro_aligned.columns:
                yield_change = macro_aligned['CN_10Y_Yield'].diff(20)  # 20日变化
                # 利率下降加分
                yield_score = -yield_change * 20  # -0.5%变化 = +10分
                score += yield_score.fillna(0).clip(-10, 10)
                result['CN_10Y_Yield'] = macro_aligned['CN_10Y_Yield']
            
            # 3. Shibor (宽松货币政策利多)
            if 'Shibor_3M' in macro_aligned.columns:
                shibor_change = macro_aligned['Shibor_3M'].diff(20)
                shibor_score = -shibor_change * 10
                score += shibor_score.fillna(0).clip(-10, 10)
                result['Shibor_3M'] = macro_aligned['Shibor_3M']
            
            # 4. 黄金ETF动量
            if 'Gold_ETF' in macro_aligned.columns:
                etf_momentum = macro_aligned['Gold_ETF'].pct_change(20) * 100
                score += etf_momentum.fillna(0).clip(-10, 10)
                result['Gold_ETF'] = macro_aligned['Gold_ETF']
        
        # 5. 技术面趋势加成（价格趋势）
        close = df['close']
        ma60 = close.rolling(60).mean()
        trend_score = ((close - ma60) / ma60 * 100).clip(-15, 15)
        score += trend_score.fillna(0)
        
        # 限制评分范围
        result['Macro_Score'] = score.clip(0, 100)
        
        # 确定 Regime
        result['Macro_Regime'] = result['Macro_Score'].apply(self._score_to_regime)
        result['Macro_Regime_Name'] = result['Macro_Regime'].map(self.REGIME_NAMES)
        
        # 根据 Regime 确定建议仓位
        result['Suggested_Position'] = result['Macro_Regime'].map({
            'strong_bull': 1.0,
            'weak_bull': 0.7,
            'sideways': 0.4,
            'weak_bear': 0.2,
            'strong_bear': 0.0
        })
        
        logger.info("宏观牛熊评分计算完成")
        return result
    
    def _score_to_regime(self, score: float) -> str:
        """评分转换为 regime"""
        if score >= self.REGIME_THRESHOLDS['strong_bull']:
            return 'strong_bull'
        elif score >= self.REGIME_THRESHOLDS['weak_bull']:
            return 'weak_bull'
        elif score >= self.REGIME_THRESHOLDS['sideways']:
            return 'sideways'
        elif score >= self.REGIME_THRESHOLDS['weak_bear']:
            return 'weak_bear'
        else:
            return 'strong_bear'
    
    def get_current_regime(self, df: pd.DataFrame) -> dict:
        """获取当前市场状态"""
        if 'Macro_Score' not in df.columns:
            df = self.calculate_score(df)
        
        latest = df.iloc[-1]
        
        return {
            'score': latest['Macro_Score'],
            'regime': latest['Macro_Regime'],
            'regime_name': latest.get('Macro_Regime_Name', '未知'),
            'suggested_position': latest['Suggested_Position'],
            'recommendation': self._get_recommendation(latest['Macro_Regime'])
        }
    
    def _get_recommendation(self, regime: str) -> str:
        """获取策略建议"""
        recommendations = {
            'strong_bull': '🚀 强牛市：全仓做多，回调加仓',
            'weak_bull': '📈 弱牛市：7成仓位，趋势跟踪',
            'sideways': '↔️ 震荡市：4成仓位，高抛低吸',
            'weak_bear': '📉 弱熊市：2成仓位，观望为主',
            'strong_bear': '⚠️ 强熊市：空仓观望，等待机会'
        }
        return recommendations.get(regime, '未知状态')
