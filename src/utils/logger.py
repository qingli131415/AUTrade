"""
日志工具模块
"""
import logging
import logging.config
from pathlib import Path
import yaml


def setup_logger(config_path: str = None) -> logging.Logger:
    """
    设置并返回日志器
    
    Args:
        config_path: 日志配置文件路径，默认使用 config/logging.yml
        
    Returns:
        配置好的日志器实例
    """
    if config_path is None:
        # 查找项目根目录的配置文件
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "logging.yml"
    
    config_path = Path(config_path)
    
    # 确保日志目录存在
    log_dir = Path(__file__).parent.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            logging.config.dictConfig(config)
    else:
        # 使用默认配置
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    
    return logging.getLogger("autrade")


def get_logger(name: str) -> logging.Logger:
    """
    获取指定名称的日志器
    
    Args:
        name: 日志器名称
        
    Returns:
        日志器实例
    """
    return logging.getLogger(f"autrade.{name}")
