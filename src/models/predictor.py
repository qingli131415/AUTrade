"""
模型预测器
封装模型推理逻辑，提供统一预测接口
"""
from datetime import datetime
from pathlib import Path
from typing import Optional, Union
import pickle

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("models.predictor")


class ModelPredictor:
    """
    模型预测器
    
    功能：
    1. 加载已训练模型
    2. 统一预测接口
    3. 预测结果后处理
    """
    
    def __init__(self, model_path: str = None, config: dict = None):
        """
        初始化预测器
        
        Args:
            model_path: 模型文件路径（可选）
            config: 配置
        """
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.model_version = None
        
        if config is None:
            try:
                config = load_config()
            except FileNotFoundError:
                config = {}
        
        self.config = config
        
        if model_path:
            self.load(model_path)
    
    def load(self, model_path: str):
        """
        加载模型
        
        Args:
            model_path: 模型文件路径
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.model_version = model_path.stem
        
        logger.info(f"模型加载成功: {self.model_version}")
    
    def is_ready(self) -> bool:
        """检查预测器是否就绪"""
        return self.model is not None and self.scaler is not None
    
    def _prepare_features(self, X: pd.DataFrame) -> np.ndarray:
        """
        准备特征用于预测
        
        Args:
            X: 原始特征 DataFrame
            
        Returns:
            处理后的特征数组
        """
        # 选择训练时的特征
        missing_features = set(self.feature_names) - set(X.columns)
        if missing_features:
            logger.warning(f"缺少特征: {missing_features}")
            # 用 0 填充缺失特征
            for feat in missing_features:
                X[feat] = 0
        
        X_selected = X[self.feature_names].copy()
        
        # 处理异常值
        X_selected = X_selected.replace([np.inf, -np.inf], np.nan)
        X_selected = X_selected.fillna(method='ffill').fillna(0)
        
        # 标准化
        return self.scaler.transform(X_selected)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征 DataFrame
            
        Returns:
            预测类别数组 (0 或 1)
        """
        if not self.is_ready():
            raise RuntimeError("模型未加载")
        
        X_processed = self._prepare_features(X)
        return self.model.predict(X_processed)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测正类概率
        
        Args:
            X: 特征 DataFrame
            
        Returns:
            正类概率数组
        """
        if not self.is_ready():
            raise RuntimeError("模型未加载")
        
        X_processed = self._prepare_features(X)
        return self.model.predict_proba(X_processed)[:, 1]
    
    def predict_latest(self, df: pd.DataFrame) -> dict:
        """
        预测最新一行数据
        
        Args:
            df: 特征数据（使用最后一行）
            
        Returns:
            预测结果字典
        """
        if len(df) == 0:
            return {'error': '数据为空'}
        
        # 取最后一行
        latest = df.iloc[[-1]]
        date = str(latest.index[0])
        
        prob = float(self.predict_proba(latest)[0])
        pred = int(self.predict(latest)[0])
        
        result = {
            'date': date,
            'prediction': pred,
            'probability': prob,
            'model_version': self.model_version,
            'timestamp': datetime.now().isoformat()
        }
        
        # 添加信号解释
        if prob >= 0.75:
            result['signal'] = '强买入'
            result['strength'] = 'high'
        elif prob >= 0.65:
            result['signal'] = '买入'
            result['strength'] = 'medium'
        elif prob >= 0.55:
            result['signal'] = '弱买入'
            result['strength'] = 'low'
        elif prob >= 0.45:
            result['signal'] = '中性'
            result['strength'] = 'neutral'
        else:
            result['signal'] = '观望'
            result['strength'] = 'none'
        
        logger.info(f"预测结果: {date} -> {result['signal']} (prob={prob:.3f})")
        return result
    
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        批量预测
        
        Args:
            df: 特征数据
            
        Returns:
            带预测结果的 DataFrame
        """
        result = df.copy()
        
        probs = self.predict_proba(df)
        preds = self.predict(df)
        
        result['pred_prob'] = probs
        result['pred_class'] = preds
        
        # 添加信号
        result['signal'] = pd.cut(
            probs,
            bins=[0, 0.45, 0.55, 0.65, 0.75, 1.0],
            labels=['观望', '中性', '弱买入', '买入', '强买入']
        )
        
        return result
    
    def get_feature_contributions(self, X: pd.DataFrame, 
                                  top_n: int = 10) -> pd.DataFrame:
        """
        获取单个预测的特征贡献度（需要 SHAP 支持）
        
        Args:
            X: 单行特征数据
            top_n: 返回前 N 个重要特征
            
        Returns:
            特征贡献 DataFrame
        """
        try:
            import shap
        except ImportError:
            logger.warning("SHAP 未安装，无法计算特征贡献度")
            return pd.DataFrame()
        
        X_processed = self._prepare_features(X)
        
        # 创建 SHAP 解释器
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_processed)
        
        # 处理二分类输出
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # 正类的 SHAP 值
        
        contributions = pd.DataFrame({
            'feature': self.feature_names,
            'value': X_processed[0] if len(X_processed.shape) == 2 else X_processed,
            'contribution': shap_values[0]
        })
        
        contributions = contributions.sort_values('contribution', key=abs, ascending=False)
        return contributions.head(top_n)


def load_latest_model(model_dir: str = "./data/models", 
                     model_type: str = "xgboost") -> ModelPredictor:
    """
    加载最新的模型
    
    Args:
        model_dir: 模型目录
        model_type: 模型类型前缀
        
    Returns:
        ModelPredictor 实例
    """
    model_dir = Path(model_dir)
    
    if not model_dir.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")
    
    # 查找最新模型
    model_files = sorted(
        model_dir.glob(f"{model_type}_*.pkl"),
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )
    
    if not model_files:
        raise FileNotFoundError(f"未找到 {model_type} 模型")
    
    latest_model = model_files[0]
    logger.info(f"加载最新模型: {latest_model.name}")
    
    return ModelPredictor(str(latest_model))
