"""
沪金期货 AI 智能策略系统 V3.0
主入口文件
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.utils.logger import setup_logger, get_logger
from src.utils.helpers import load_config
from src.data.data_loader import DataManager
from src.data.data_processor import DataProcessor
from src.features.technical import TechnicalFeatures
from src.features.macd import MACDFeatures
from src.models.trainer import ModelTrainer
from src.models.predictor import ModelPredictor, load_latest_model
from src.backtest.engine import BacktestEngine

# 初始化日志
setup_logger()
logger = get_logger("main")


def prepare_data(config: dict = None) -> pd.DataFrame:
    """
    准备训练数据
    
    流程：
    1. 获取沪金期货数据
    2. 数据清洗
    3. 计算技术因子
    4. 计算 MACD 因子
    5. 生成目标变量
    
    Returns:
        完整的特征数据集
    """
    logger.info("开始数据准备...")
    
    # 1. 数据获取
    dm = DataManager(config)
    df = dm.get_futures_data()
    
    if df.empty:
        raise ValueError("无法获取期货数据")
    
    logger.info(f"获取数据: {len(df)} 行, 日期范围: {df.index.min()} ~ {df.index.max()}")
    
    # 2. 数据清洗
    processor = DataProcessor()
    df = processor.prepare_features(df)
    
    # 3. 技术因子
    tech_config = config.get('features', {}).get('technical', {}) if config else {}
    tech = TechnicalFeatures(tech_config)
    df = tech.calculate_all(df)
    
    # 4. MACD 因子
    macd_config = config.get('features', {}).get('macd', {}) if config else {}
    macd = MACDFeatures(macd_config)
    df = macd.calculate_all(df)
    
    # 5. 生成目标变量
    target_config = config.get('model', {}).get('target', {}) if config else {}
    df['target'] = tech.calculate_target(
        df,
        future_days=target_config.get('future_days', 20),
        min_return=target_config.get('min_return', 0.03),
        max_drawdown=target_config.get('max_drawdown', 0.02)
    )
    
    # 删除关键列包含 NaN 的行（只检查基础价格列和目标变量）
    essential_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    df = df.dropna(subset=[c for c in essential_cols if c in df.columns])
    
    # 其他列的 NaN 填充
    df = df.fillna(0)
    
    logger.info(f"数据准备完成: {len(df)} 行, {len(df.columns)} 列")
    logger.info(f"目标变量分布: 1={int(df['target'].sum())}, 0={len(df) - int(df['target'].sum())}")
    
    return df


def train_model(df: pd.DataFrame, config: dict = None) -> dict:
    """
    训练模型
    
    Args:
        df: 特征数据集
        config: 配置
        
    Returns:
        训练结果
    """
    logger.info("开始模型训练...")
    
    trainer = ModelTrainer(config)
    
    # 准备数据
    X, y = trainer.prepare_data(df)
    
    # 训练 XGBoost
    result = trainer.train_single_model(X, y, 'xgboost')
    
    # 保存模型
    model_path = trainer.save_model('xgboost')
    result['model_path'] = model_path
    
    # 显示特征重要性
    top_features = trainer.get_top_features('xgboost', top_n=10)
    logger.info(f"Top 10 特征:\n{top_features.to_string()}")
    
    return result


def run_backtest(df: pd.DataFrame, model_path: str = None, 
                config: dict = None) -> dict:
    """
    运行回测
    
    Args:
        df: 特征数据集
        model_path: 模型路径
        config: 配置
        
    Returns:
        回测结果
    """
    logger.info("开始回测...")
    
    # 加载模型
    if model_path:
        predictor = ModelPredictor(model_path)
    else:
        predictor = load_latest_model()
    
    # 生成预测
    probs = predictor.predict_proba(df)
    
    # 生成信号（概率 > 0.65 作为买入信号）
    signals = pd.Series((probs >= 0.65).astype(int), index=df.index)
    
    # 运行回测
    bt_config = config.get('backtest', {}) if config else {}
    engine = BacktestEngine(bt_config)
    
    strategy_config = config.get('strategy', {}).get('risk', {}) if config else {}
    result = engine.run(
        df[['open', 'high', 'low', 'close', 'volume']],
        signals,
        stop_loss=strategy_config.get('stop_loss', 0.03),
        take_profit=strategy_config.get('take_profit', 0.08)
    )
    
    # 导出报告
    report_path = engine.export_report()
    result['report_path'] = report_path
    
    return result


def predict_today(config: dict = None) -> dict:
    """
    生成今日预测信号
    
    Returns:
        预测结果
    """
    logger.info("生成今日预测...")
    
    # 获取最新数据
    dm = DataManager(config)
    df = dm.get_futures_data()
    
    # 准备特征
    processor = DataProcessor()
    df = processor.prepare_features(df)
    
    tech = TechnicalFeatures()
    df = tech.calculate_all(df)
    
    macd = MACDFeatures()
    df = macd.calculate_all(df)
    
    # 填充 NaN（与 prepare_data 一致）
    essential_cols = ['open', 'high', 'low', 'close', 'volume']
    df = df.dropna(subset=[c for c in essential_cols if c in df.columns])
    df = df.fillna(0)
    
    # 加载模型预测
    predictor = load_latest_model()
    result = predictor.predict_latest(df)
    
    logger.info(f"预测结果: {result}")
    return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='沪金期货 AI 智能策略系统 V3.0')
    parser.add_argument('--mode', type=str, default='predict',
                       choices=['train', 'backtest', 'predict', 'full'],
                       help='运行模式: train/backtest/predict/full')
    parser.add_argument('--config', type=str, default='./config/config.yml',
                       help='配置文件路径')
    
    args = parser.parse_args()
    
    # 加载配置
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        logger.warning(f"配置文件不存在: {args.config}，使用默认配置")
        config = {}
    
    if args.mode == 'train':
        # 仅训练
        df = prepare_data(config)
        result = train_model(df, config)
        print(f"\n训练完成! AUC: {result['avg_scores']['auc']:.4f}")
        print(f"模型保存至: {result['model_path']}")
        
    elif args.mode == 'backtest':
        # 仅回测
        df = prepare_data(config)
        result = run_backtest(df, config=config)
        m = result['metrics']
        print(f"\n回测完成!")
        print(f"累计收益: {m['total_return']:.2%}")
        print(f"夏普比率: {m['sharpe_ratio']:.2f}")
        print(f"最大回撤: {m['max_drawdown']:.2%}")
        print(f"报告: {result['report_path']}")
        
    elif args.mode == 'predict':
        # 今日预测
        result = predict_today(config)
        print(f"\n=== 今日预测 ===")
        print(f"日期: {result['date']}")
        print(f"信号: {result['signal']}")
        print(f"概率: {result['probability']:.2%}")
        
    elif args.mode == 'full':
        # 完整流程：训练 + 回测 + 预测
        print("=== 完整流程执行 ===\n")
        
        # 1. 数据准备
        df = prepare_data(config)
        
        # 2. 训练
        train_result = train_model(df, config)
        print(f"训练完成: AUC={train_result['avg_scores']['auc']:.4f}")
        
        # 3. 回测
        bt_result = run_backtest(df, train_result['model_path'], config)
        m = bt_result['metrics']
        print(f"回测完成: 收益={m['total_return']:.2%}, 夏普={m['sharpe_ratio']:.2f}")
        
        # 4. 预测
        pred_result = predict_today(config)
        print(f"今日信号: {pred_result['signal']} (prob={pred_result['probability']:.2%})")


if __name__ == '__main__':
    main()
