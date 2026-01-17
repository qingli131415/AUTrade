"""
数据加载器
支持多数据源：TuShare / AkShare / YFinance
"""
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

from src.utils.logger import get_logger
from src.utils.helpers import load_config
from src.data.cache_manager import DataCacheManager

logger = get_logger("data.loader")


class BaseDataLoader(ABC):
    """数据加载器基类"""
    
    @abstractmethod
    def get_futures_daily(self, symbol: str, start_date: str, 
                          end_date: str = None) -> pd.DataFrame:
        """获取期货日线数据"""
        pass
    
    @abstractmethod
    def get_index_daily(self, symbol: str, start_date: str,
                        end_date: str = None) -> pd.DataFrame:
        """获取指数日线数据"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查数据源是否可用"""
        pass


class TuShareLoader(BaseDataLoader):
    """TuShare 数据加载器"""
    
    def __init__(self, token: str = None):
        self.token = token
        self._pro = None
    
    @property
    def pro(self):
        """延迟初始化 TuShare Pro API"""
        if self._pro is None:
            try:
                import tushare as ts
                if self.token:
                    ts.set_token(self.token)
                self._pro = ts.pro_api()
            except Exception as e:
                logger.error(f"TuShare 初始化失败: {e}")
                raise
        return self._pro
    
    def is_available(self) -> bool:
        """检查 TuShare 是否可用"""
        try:
            import tushare
            return self.token is not None and len(self.token) > 0
        except ImportError:
            return False
    
    def get_futures_daily(self, symbol: str = "AU.SHF", 
                          start_date: str = None,
                          end_date: str = None) -> pd.DataFrame:
        """
        获取期货日线数据
        
        Args:
            symbol: 期货代码，如 "AU.SHF"
            start_date: 起始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            
        Returns:
            包含 OHLCV 数据的 DataFrame
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*5)).strftime('%Y%m%d')
        
        # 格式化日期
        start_date = start_date.replace('-', '')
        end_date = end_date.replace('-', '')
        
        try:
            # 获取主力合约映射
            mapping_df = self.pro.fut_mapping(ts_code=symbol)
            if mapping_df.empty:
                logger.warning(f"未找到主力合约映射: {symbol}")
                return pd.DataFrame()
            
            # 获取主力合约日线
            main_contract = mapping_df.iloc[0]['mapping_ts_code']
            df = self.pro.fut_daily(
                ts_code=main_contract,
                start_date=start_date,
                end_date=end_date
            )
            
            if df.empty:
                logger.warning(f"未获取到数据: {symbol}")
                return pd.DataFrame()
            
            # 标准化列名
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'oi': 'open_interest'
            })
            
            # 设置日期索引
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date').sort_index()
            
            # 选择需要的列
            cols = ['open', 'high', 'low', 'close', 'volume', 'open_interest']
            df = df[[c for c in cols if c in df.columns]]
            
            logger.info(f"TuShare 获取 {symbol}: {len(df)} 行")
            return df
            
        except Exception as e:
            logger.error(f"TuShare 获取期货数据失败: {e}")
            raise
    
    def get_index_daily(self, symbol: str, start_date: str = None,
                        end_date: str = None) -> pd.DataFrame:
        """获取指数日线数据"""
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*5)).strftime('%Y%m%d')
        
        start_date = start_date.replace('-', '')
        end_date = end_date.replace('-', '')
        
        try:
            df = self.pro.index_daily(
                ts_code=symbol,
                start_date=start_date,
                end_date=end_date
            )
            
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.set_index('trade_date').sort_index()
            df = df.rename(columns={'vol': 'volume'})
            
            return df[['open', 'high', 'low', 'close', 'volume']]
            
        except Exception as e:
            logger.error(f"TuShare 获取指数数据失败: {e}")
            raise


class AkShareLoader(BaseDataLoader):
    """AkShare 数据加载器（备用）"""
    
    def __init__(self):
        self._ak = None
    
    @property
    def ak(self):
        """延迟导入 akshare"""
        if self._ak is None:
            try:
                import akshare as ak
                self._ak = ak
            except ImportError as e:
                logger.error(f"AkShare 未安装: {e}")
                raise
        return self._ak
    
    def is_available(self) -> bool:
        """检查 AkShare 是否可用"""
        try:
            import akshare
            return True
        except ImportError:
            return False
    
    def get_futures_daily(self, symbol: str = "AU0", 
                          start_date: str = None,
                          end_date: str = None) -> pd.DataFrame:
        """
        获取期货日线数据
        
        Args:
            symbol: 期货代码，如 "AU0" (黄金主力)
            start_date: 起始日期
            end_date: 结束日期
            
        Returns:
            包含 OHLCV 数据的 DataFrame
        """
        try:
            # AkShare 使用不同的代码格式
            ak_symbol = symbol.replace('.SHF', '').replace('.', '')
            if not ak_symbol.endswith('0'):
                ak_symbol = ak_symbol + '0'  # 主力合约
            
            df = self.ak.futures_zh_daily_sina(symbol=ak_symbol)
            
            if df.empty:
                logger.warning(f"AkShare 未获取到数据: {symbol}")
                return pd.DataFrame()
            
            # 标准化列名
            df = df.rename(columns={
                '日期': 'date',
                '开盘价': 'open',
                '最高价': 'high',
                '最低价': 'low',
                '收盘价': 'close',
                '成交量': 'volume',
                '持仓量': 'open_interest'
            })
            
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date').sort_index()
            
            # 日期过滤
            if start_date:
                df = df[df.index >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df.index <= pd.to_datetime(end_date)]
            
            logger.info(f"AkShare 获取 {symbol}: {len(df)} 行")
            return df
            
        except Exception as e:
            logger.error(f"AkShare 获取期货数据失败: {e}")
            raise
    
    def get_index_daily(self, symbol: str, start_date: str = None,
                        end_date: str = None) -> pd.DataFrame:
        """获取指数日线数据"""
        try:
            df = self.ak.index_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date
            )
            
            df['日期'] = pd.to_datetime(df['日期'])
            df = df.set_index('日期').sort_index()
            
            df = df.rename(columns={
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume'
            })
            
            return df[['open', 'high', 'low', 'close', 'volume']]
            
        except Exception as e:
            logger.error(f"AkShare 获取指数数据失败: {e}")
            raise


class YFinanceLoader(BaseDataLoader):
    """YFinance 数据加载器（国际数据）"""
    
    def __init__(self):
        self._yf = None
    
    @property
    def yf(self):
        """延迟导入 yfinance"""
        if self._yf is None:
            try:
                import yfinance as yf
                self._yf = yf
            except ImportError as e:
                logger.error(f"yfinance 未安装: {e}")
                raise
        return self._yf
    
    def is_available(self) -> bool:
        """检查 YFinance 是否可用"""
        try:
            import yfinance
            return True
        except ImportError:
            return False
    
    def get_futures_daily(self, symbol: str = "GC=F",
                          start_date: str = None,
                          end_date: str = None) -> pd.DataFrame:
        """获取期货日线数据（COMEX 黄金等）"""
        return self.get_index_daily(symbol, start_date, end_date)
    
    def get_index_daily(self, symbol: str, start_date: str = None,
                        end_date: str = None) -> pd.DataFrame:
        """
        获取指数/ETF日线数据
        
        Args:
            symbol: Yahoo Finance 代码，如 "GLD", "DX-Y.NYB"
            start_date: 起始日期
            end_date: 结束日期
            
        Returns:
            包含 OHLCV 数据的 DataFrame
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*5)).strftime('%Y-%m-%d')
        
        try:
            ticker = self.yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                logger.warning(f"YFinance 未获取到数据: {symbol}")
                return pd.DataFrame()
            
            # 标准化列名（yfinance 默认用首字母大写）
            df.columns = [c.lower() for c in df.columns]
            
            # 移除时区信息
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            
            cols = ['open', 'high', 'low', 'close', 'volume']
            df = df[[c for c in cols if c in df.columns]]
            
            logger.info(f"YFinance 获取 {symbol}: {len(df)} 行")
            return df
            
        except Exception as e:
            logger.error(f"YFinance 获取数据失败: {e}")
            raise


class DataManager:
    """
    统一数据管理器
    
    功能：
    1. 多数据源自动切换（TuShare -> AkShare -> YFinance）
    2. 集成 Parquet 缓存
    3. 数据对齐与预处理
    """
    
    def __init__(self, config: dict = None):
        """
        初始化数据管理器
        
        Args:
            config: 配置字典
        """
        if config is None:
            try:
                config = load_config()
            except FileNotFoundError:
                config = {}
        
        self.config = config
        self.cache = DataCacheManager(config=config)
        
        # 初始化数据加载器
        data_sources = config.get("data_sources", {})
        
        tushare_config = data_sources.get("tushare", {})
        self.tushare = TuShareLoader(token=tushare_config.get("token"))
        self.akshare = AkShareLoader()
        self.yfinance = YFinanceLoader()
        
        self.futures_code = tushare_config.get("futures_code", "AU.SHF")
    
    def _get_loader(self, preference: str = None) -> BaseDataLoader:
        """获取可用的数据加载器"""
        loaders = {
            "tushare": self.tushare,
            "akshare": self.akshare,
            "yfinance": self.yfinance
        }
        
        if preference and preference in loaders:
            loader = loaders[preference]
            if loader.is_available():
                return loader
        
        # 按优先级尝试
        for name in ["tushare", "akshare", "yfinance"]:
            loader = loaders[name]
            if loader.is_available():
                logger.info(f"使用数据源: {name}")
                return loader
        
        raise RuntimeError("没有可用的数据源")
    
    def get_futures_data(self, start_date: str = None, 
                         end_date: str = None,
                         use_cache: bool = True) -> pd.DataFrame:
        """
        获取沪金期货日线数据
        
        Args:
            start_date: 起始日期
            end_date: 结束日期
            use_cache: 是否使用缓存
            
        Returns:
            期货日线数据
        """
        if use_cache and self.cache:
            def fetch_func():
                loader = self._get_loader()
                return loader.get_futures_daily(
                    self.futures_code, start_date, end_date
                )
            
            return self.cache.get_with_cache(
                data_type="futures_daily",
                symbol="AU",
                fetch_func=fetch_func
            )
        else:
            loader = self._get_loader()
            return loader.get_futures_daily(
                self.futures_code, start_date, end_date
            )
    
    def get_macro_data(self, symbol: str, data_type: str = "macro_daily",
                       start_date: str = None, end_date: str = None,
                       use_cache: bool = True) -> pd.DataFrame:
        """
        获取宏观因子数据
        
        Args:
            symbol: 标的代码，如 "DXY", "GLD", "CL"
            data_type: 数据类型
            start_date: 起始日期
            end_date: 结束日期
            use_cache: 是否使用缓存
            
        Returns:
            宏观数据
        """
        # 使用 YFinance 获取国际数据
        symbol_mapping = {
            "DXY": "DX-Y.NYB",
            "GLD": "GLD",
            "OIL": "CL=F",
            "GOLD": "GC=F",
            "TIP": "TIP"  # TIPS ETF 作为实际利率代理
        }
        
        yf_symbol = symbol_mapping.get(symbol.upper(), symbol)
        
        if use_cache and self.cache:
            def fetch_func():
                return self.yfinance.get_index_daily(
                    yf_symbol, start_date, end_date
                )
            
            return self.cache.get_with_cache(
                data_type=data_type,
                symbol=symbol.upper(),
                fetch_func=fetch_func
            )
        else:
            return self.yfinance.get_index_daily(
                yf_symbol, start_date, end_date
            )
    
    def align_data(self, *dataframes: pd.DataFrame, 
                   method: str = 'ffill') -> pd.DataFrame:
        """
        对齐多个数据集
        
        Args:
            *dataframes: 要对齐的 DataFrame（需要有日期索引）
            method: 填充方法 ('ffill' 前向填充, 'bfill' 后向填充)
            
        Returns:
            对齐后的 DataFrame
        """
        if not dataframes:
            return pd.DataFrame()
        
        # 合并所有数据
        aligned = dataframes[0].copy()
        
        for df in dataframes[1:]:
            if not df.empty:
                # 添加后缀避免列名冲突
                suffix = f"_{len(aligned.columns)}"
                aligned = aligned.join(df, how='outer', rsuffix=suffix)
        
        # 按日期排序
        aligned = aligned.sort_index()
        
        # 填充缺失值
        if method == 'ffill':
            aligned = aligned.ffill()
        elif method == 'bfill':
            aligned = aligned.bfill()
        
        return aligned
    
    def validate_data(self, df: pd.DataFrame) -> dict:
        """
        验证数据质量
        
        Args:
            df: 要验证的数据
            
        Returns:
            验证结果
        """
        result = {
            "rows": len(df),
            "columns": list(df.columns),
            "date_range": {
                "start": str(df.index.min()) if len(df) > 0 else None,
                "end": str(df.index.max()) if len(df) > 0 else None
            },
            "missing": {},
            "anomalies": []
        }
        
        # 检查缺失值
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                result["missing"][col] = int(missing_count)
        
        # 检查价格异常（单日波动 > 10%）
        if 'close' in df.columns:
            returns = df['close'].pct_change()
            extreme_moves = returns[abs(returns) > 0.10]
            if not extreme_moves.empty:
                result["anomalies"] = [
                    {"date": str(date), "return": float(ret)}
                    for date, ret in extreme_moves.items()
                ]
        
        return result
