"""
模型训练器
支持 XGBoost / LightGBM / RandomForest 及时间序列交叉验证
"""
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)

from src.utils.logger import get_logger
from src.utils.helpers import load_config, ensure_dir

logger = get_logger("models.trainer")


class ModelTrainer:
    """
    机器学习模型训练器
    
    支持功能：
    1. 时间序列交叉验证 (Walk-Forward)
    2. 特征重要性分析
    3. 模型持久化
    """
    
    def __init__(self, config: dict = None):
        """
        初始化训练器
        
        Args:
            config: 模型配置
        """
        if config is None:
            try:
                full_config = load_config()
                config = full_config.get('model', {})
            except FileNotFoundError:
                config = {}
        
        self.config = config
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
        # 训练配置
        training_config = config.get('training', {})
        self.cv_folds = training_config.get('cv_folds', 5)
        
        # 目标变量配置
        target_config = config.get('target', {})
        self.future_days = target_config.get('future_days', 20)
        self.min_return = target_config.get('min_return', 0.03)
        self.max_drawdown = target_config.get('max_drawdown', 0.02)
    
    def _get_xgboost_model(self, params: dict = None):
        """获取 XGBoost 模型"""
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("请安装 xgboost: pip install xgboost")
        
        default_params = {
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 200,
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'use_label_encoder': False,
            'random_state': 42,
            'n_jobs': -1
        }
        
        if params:
            default_params.update(params)
        
        return xgb.XGBClassifier(**default_params)
    
    def _get_lightgbm_model(self, params: dict = None):
        """获取 LightGBM 模型"""
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("请安装 lightgbm: pip install lightgbm")
        
        default_params = {
            'num_leaves': 31,
            'learning_rate': 0.05,
            'n_estimators': 200,
            'objective': 'binary',
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        if params:
            default_params.update(params)
        
        return lgb.LGBMClassifier(**default_params)
    
    def _get_randomforest_model(self, params: dict = None):
        """获取 RandomForest 模型"""
        from sklearn.ensemble import RandomForestClassifier
        
        default_params = {
            'n_estimators': 200,
            'max_depth': 10,
            'random_state': 42,
            'n_jobs': -1
        }
        
        if params:
            default_params.update(params)
        
        return RandomForestClassifier(**default_params)
    
    def prepare_data(self, df: pd.DataFrame, 
                     target_col: str = 'target',
                     exclude_cols: List[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        Args:
            df: 特征数据
            target_col: 目标列名
            exclude_cols: 排除的列
            
        Returns:
            (特征矩阵, 目标变量)
        """
        if exclude_cols is None:
            exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                           'open_interest', target_col]
        
        # 分离特征和目标
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        X = df[feature_cols].copy()
        y = df[target_col].copy() if target_col in df.columns else None
        
        # 处理无穷值
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # 处理缺失值（简单填充）
        X = X.fillna(method='ffill').fillna(0)
        
        self.feature_names = list(X.columns)
        
        return X, y
    
    def train_single_model(self, X: pd.DataFrame, y: pd.Series,
                          model_type: str = 'xgboost',
                          params: dict = None) -> dict:
        """
        训练单个模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            model_type: 模型类型 ('xgboost', 'lightgbm', 'randomforest')
            params: 模型参数
            
        Returns:
            训练结果字典
        """
        logger.info(f"开始训练 {model_type} 模型")
        
        # 获取模型
        if model_type == 'xgboost':
            model = self._get_xgboost_model(params)
        elif model_type == 'lightgbm':
            model = self._get_lightgbm_model(params)
        elif model_type == 'randomforest':
            model = self._get_randomforest_model(params)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # 训练
            model.fit(X_train, y_train)
            
            # 评估
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]
            
            fold_score = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, zero_division=0),
                'recall': recall_score(y_val, y_pred, zero_division=0),
                'f1': f1_score(y_val, y_pred, zero_division=0),
                'auc': roc_auc_score(y_val, y_prob) if len(np.unique(y_val)) > 1 else 0.5
            }
            cv_scores.append(fold_score)
            
            logger.debug(f"Fold {fold+1}/{self.cv_folds}: AUC={fold_score['auc']:.4f}")
        
        # 使用全量数据重新训练
        model.fit(X_scaled, y)
        
        # 保存模型
        self.models[model_type] = model
        
        # 汇总结果
        avg_scores = {
            metric: np.mean([s[metric] for s in cv_scores])
            for metric in cv_scores[0].keys()
        }
        
        result = {
            'model_type': model_type,
            'cv_scores': cv_scores,
            'avg_scores': avg_scores,
            'feature_importance': self._get_feature_importance(model),
            'train_samples': len(y),
            'positive_ratio': y.mean()
        }
        
        logger.info(f"{model_type} 训练完成: AUC={avg_scores['auc']:.4f}, "
                   f"Accuracy={avg_scores['accuracy']:.4f}")
        
        return result
    
    def _get_feature_importance(self, model) -> dict:
        """获取特征重要性"""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                return dict(zip(self.feature_names, importance.tolist()))
        except Exception as e:
            logger.warning(f"获取特征重要性失败: {e}")
        return {}
    
    def train_xgboost(self, X: pd.DataFrame, y: pd.Series,
                      params: dict = None) -> dict:
        """
        训练 XGBoost 模型（便捷方法）
        
        Args:
            X: 特征矩阵
            y: 目标变量
            params: 模型参数
            
        Returns:
            训练结果
        """
        xgb_config = self.config.get('ensemble', {}).get('xgboost', {})
        if params:
            xgb_config.update(params)
        
        return self.train_single_model(X, y, 'xgboost', xgb_config)
    
    def predict(self, X: pd.DataFrame, model_type: str = 'xgboost') -> np.ndarray:
        """
        模型预测
        
        Args:
            X: 特征矩阵
            model_type: 模型类型
            
        Returns:
            预测类别
        """
        if model_type not in self.models:
            raise ValueError(f"模型未训练: {model_type}")
        
        # 预处理
        X_clean = X[self.feature_names].copy()
        X_clean = X_clean.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_scaled = self.scaler.transform(X_clean)
        
        return self.models[model_type].predict(X_scaled)
    
    def predict_proba(self, X: pd.DataFrame, model_type: str = 'xgboost') -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            model_type: 模型类型
            
        Returns:
            正类概率
        """
        if model_type not in self.models:
            raise ValueError(f"模型未训练: {model_type}")
        
        # 预处理
        X_clean = X[self.feature_names].copy()
        X_clean = X_clean.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_scaled = self.scaler.transform(X_clean)
        
        return self.models[model_type].predict_proba(X_scaled)[:, 1]
    
    def save_model(self, model_type: str, save_dir: str = None):
        """
        保存模型
        
        Args:
            model_type: 模型类型
            save_dir: 保存目录
        """
        if save_dir is None:
            save_dir = "./data/models"
        
        save_path = ensure_dir(save_dir)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存模型
        model_file = save_path / f"{model_type}_{timestamp}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.models[model_type],
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
        
        logger.info(f"模型已保存: {model_file}")
        return str(model_file)
    
    def load_model(self, model_file: str, model_type: str = 'xgboost'):
        """
        加载模型
        
        Args:
            model_file: 模型文件路径
            model_type: 模型类型
        """
        with open(model_file, 'rb') as f:
            data = pickle.load(f)
        
        self.models[model_type] = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        
        logger.info(f"模型已加载: {model_file}")
    
    def get_top_features(self, model_type: str = 'xgboost', top_n: int = 20) -> pd.DataFrame:
        """
        获取最重要的特征
        
        Args:
            model_type: 模型类型
            top_n: 返回数量
            
        Returns:
            特征重要性 DataFrame
        """
        if model_type not in self.models:
            return pd.DataFrame()
        
        importance = self._get_feature_importance(self.models[model_type])
        
        df = pd.DataFrame([
            {'feature': k, 'importance': v}
            for k, v in importance.items()
        ]).sort_values('importance', ascending=False)
        
        return df.head(top_n)
