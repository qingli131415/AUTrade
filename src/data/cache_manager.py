"""
Parquet 本地缓存管理器 (V3.0 新增)
减少 API 调用，提升数据读取性能
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("data.cache")


class DataCacheManager:
    """
    Parquet 本地缓存管理器
    
    功能：
    1. 基于 Parquet 格式的高效数据存储
    2. 智能缓存有效性检查
    3. 增量数据更新
    4. 缓存清理机制
    """
    
    def __init__(self, cache_dir: str = None, config: dict = None):
        """
        初始化缓存管理器
        
        Args:
            cache_dir: 缓存目录路径，默认从配置读取
            config: 配置字典，默认自动加载 config.yml
        """
        if config is None:
            try:
                config = load_config()
            except FileNotFoundError:
                config = {}
        
        cache_config = config.get("cache", {})
        
        if cache_dir is None:
            cache_dir = cache_config.get("directory", "./data/cache")
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        self.strategies = cache_config.get("strategies", {
            "futures_daily": {"max_age_hours": 12},
            "macro_daily": {"max_age_hours": 24},
            "macro_weekly": {"max_age_hours": 168}
        })
        
        self._metadata = self._load_metadata()
    
    def _load_metadata(self) -> dict:
        """加载缓存元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                logger.warning("缓存元数据损坏，重新初始化")
                return {}
        return {}
    
    def _save_metadata(self, metadata: dict) -> None:
        """保存缓存元数据"""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        self._metadata = metadata
    
    def get_cache_path(self, data_type: str, symbol: str) -> Path:
        """
        生成缓存文件路径
        
        Args:
            data_type: 数据类型 (futures_daily, macro_daily, macro_weekly)
            symbol: 标的符号 (如 AU, DXY, GLD)
            
        Returns:
            缓存文件路径
        """
        # 清理文件名中的特殊字符
        safe_symbol = symbol.replace(".", "_").replace("/", "_")
        return self.cache_dir / f"{data_type}_{safe_symbol}.parquet"
    
    def get_cache_key(self, data_type: str, symbol: str) -> str:
        """生成缓存键"""
        return f"{data_type}_{symbol}"
    
    def is_cache_valid(self, data_type: str, symbol: str, 
                       max_age_hours: int = None) -> bool:
        """
        检查缓存是否有效
        
        Args:
            data_type: 数据类型
            symbol: 标的符号
            max_age_hours: 最大缓存时间（小时），默认从配置读取
            
        Returns:
            缓存是否有效
        """
        cache_path = self.get_cache_path(data_type, symbol)
        cache_key = self.get_cache_key(data_type, symbol)
        
        # 检查文件是否存在
        if not cache_path.exists():
            return False
        
        # 检查元数据
        if cache_key not in self._metadata:
            return False
        
        # 获取最大缓存时间
        if max_age_hours is None:
            strategy_config = self.strategies.get(data_type, {})
            max_age_hours = strategy_config.get("max_age_hours", 24)
        
        # 检查缓存年龄
        try:
            last_update = datetime.fromisoformat(self._metadata[cache_key]['last_update'])
            age_hours = (datetime.now() - last_update).total_seconds() / 3600
            
            is_valid = age_hours < max_age_hours
            if not is_valid:
                logger.debug(f"缓存过期: {cache_key}, 年龄={age_hours:.1f}h, 最大={max_age_hours}h")
            
            return is_valid
            
        except (KeyError, ValueError) as e:
            logger.warning(f"缓存元数据无效: {cache_key}, 错误: {e}")
            return False
    
    def cache_exists(self, data_type: str, symbol: str) -> bool:
        """检查缓存是否存在（不检查有效性）"""
        return self.get_cache_path(data_type, symbol).exists()
    
    def save_to_cache(self, df: pd.DataFrame, data_type: str, symbol: str) -> None:
        """
        保存数据到 Parquet 缓存
        
        Args:
            df: 要缓存的数据
            data_type: 数据类型
            symbol: 标的符号
        """
        cache_path = self.get_cache_path(data_type, symbol)
        cache_key = self.get_cache_key(data_type, symbol)
        
        # 保存 Parquet 文件（使用 snappy 压缩）
        df.to_parquet(cache_path, engine='pyarrow', compression='snappy')
        
        # 更新元数据
        metadata = self._load_metadata()
        metadata[cache_key] = {
            'last_update': datetime.now().isoformat(),
            'rows': len(df),
            'columns': list(df.columns),
            'date_range': {
                'start': str(df.index.min()) if hasattr(df.index, 'min') else None,
                'end': str(df.index.max()) if hasattr(df.index, 'max') else None
            }
        }
        self._save_metadata(metadata)
        
        logger.info(f"已缓存数据: {cache_key}, 行数={len(df)}")
    
    def load_from_cache(self, data_type: str, symbol: str) -> pd.DataFrame:
        """
        从缓存加载数据
        
        Args:
            data_type: 数据类型
            symbol: 标的符号
            
        Returns:
            缓存的数据
            
        Raises:
            FileNotFoundError: 缓存文件不存在
        """
        cache_path = self.get_cache_path(data_type, symbol)
        
        if not cache_path.exists():
            raise FileNotFoundError(f"缓存不存在: {cache_path}")
        
        df = pd.read_parquet(cache_path)
        logger.debug(f"从缓存加载: {self.get_cache_key(data_type, symbol)}")
        
        return df
    
    def get_with_cache(self, data_type: str, symbol: str,
                       fetch_func: Callable[[], pd.DataFrame],
                       max_age_hours: int = None) -> pd.DataFrame:
        """
        智能缓存获取
        
        逻辑：
        1. 检查缓存是否有效
        2. 有效则从缓存读取
        3. 无效则调用 API 并更新缓存
        
        Args:
            data_type: 数据类型
            symbol: 标的符号
            fetch_func: 获取数据的函数（无参数，返回 DataFrame）
            max_age_hours: 最大缓存时间
            
        Returns:
            数据 DataFrame
        """
        cache_key = self.get_cache_key(data_type, symbol)
        
        if self.is_cache_valid(data_type, symbol, max_age_hours):
            logger.info(f"从缓存加载: {cache_key}")
            return self.load_from_cache(data_type, symbol)
        
        logger.info(f"从 API 获取: {cache_key}")
        df = fetch_func()
        
        if df is not None and not df.empty:
            self.save_to_cache(df, data_type, symbol)
        
        return df
    
    def incremental_update(self, data_type: str, symbol: str,
                          fetch_func: Callable[[str], pd.DataFrame],
                          start_date: str = None) -> pd.DataFrame:
        """
        增量更新：只获取新数据，与缓存合并
        
        Args:
            data_type: 数据类型
            symbol: 标的符号
            fetch_func: 获取数据的函数，接受 start_date 参数
            start_date: 起始日期（可选）
            
        Returns:
            合并后的完整数据
        """
        cache_key = self.get_cache_key(data_type, symbol)
        
        if self.cache_exists(data_type, symbol):
            cached_df = self.load_from_cache(data_type, symbol)
            
            # 获取缓存中最后一个日期
            if hasattr(cached_df.index, 'max'):
                last_date = cached_df.index.max()
                next_date = (pd.to_datetime(last_date) + timedelta(days=1)).strftime('%Y-%m-%d')
                
                logger.info(f"增量更新 {cache_key}: 从 {next_date} 开始")
                
                # 只获取新数据
                new_df = fetch_func(next_date)
                
                if new_df is not None and not new_df.empty:
                    merged_df = pd.concat([cached_df, new_df]).drop_duplicates()
                    merged_df = merged_df.sort_index()
                    self.save_to_cache(merged_df, data_type, symbol)
                    return merged_df
                
                return cached_df
            else:
                logger.warning(f"缓存索引无效，完整刷新: {cache_key}")
        
        # 缓存不存在，获取全部数据
        df = fetch_func(start_date)
        if df is not None and not df.empty:
            self.save_to_cache(df, data_type, symbol)
        return df
    
    def clear_cache(self, data_type: str = None, symbol: str = None) -> int:
        """
        清理缓存
        
        Args:
            data_type: 数据类型（可选，为空则清理所有）
            symbol: 标的符号（可选，为空则清理所有）
            
        Returns:
            清理的文件数量
        """
        count = 0
        
        for cache_file in self.cache_dir.glob("*.parquet"):
            filename = cache_file.stem
            
            # 过滤条件
            if data_type and not filename.startswith(data_type):
                continue
            if symbol and symbol not in filename:
                continue
            
            cache_file.unlink()
            count += 1
            logger.info(f"已删除缓存: {filename}")
        
        # 更新元数据
        if data_type is None and symbol is None:
            self._save_metadata({})
        else:
            metadata = self._load_metadata()
            keys_to_remove = [
                k for k in metadata
                if (data_type is None or k.startswith(data_type)) and
                   (symbol is None or symbol in k)
            ]
            for k in keys_to_remove:
                del metadata[k]
            self._save_metadata(metadata)
        
        return count
    
    def get_cache_info(self) -> dict:
        """获取缓存统计信息"""
        total_size = sum(f.stat().st_size for f in self.cache_dir.glob("*.parquet"))
        
        return {
            "cache_dir": str(self.cache_dir),
            "total_files": len(list(self.cache_dir.glob("*.parquet"))),
            "total_size_mb": total_size / (1024 * 1024),
            "metadata": self._metadata
        }
