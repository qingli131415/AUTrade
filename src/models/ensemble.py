"""
集成模型模块
组合 XGBoost + LightGBM + RandomForest
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import pickle
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

from src.utils.logger import get_logger
from src.utils.helpers import ensure_dir

logger = get_logger("models.ensemble")


class EnsembleModel:
    """
    集成模型
    
    使用 Soft Voting 组合多个模型：
    - XGBoost (40%)
    - LightGBM (40%)
    - RandomForest (20%)
    """
    
    DEFAULT_WEIGHTS = {
        'xgboost': 0.4,
        'lightgbm': 0.4,
        'randomforest': 0.2
    }
    
    def __init__(self, config: dict = None):
        """
        初始化集成模型
        
        Args:
            config: 模型配置
        """
        self.config = config or {}
        
        self.models = {}
        self.weights = self.config.get('weights', self.DEFAULT_WEIGHTS)
        self.scaler = StandardScaler()
        self.feature_names = []
        self._is_fitted = False
    
    def _get_xgboost(self, params: dict = None):
        """获取 XGBoost 模型"""
        try:
            import xgboost as xgb
            default_params = {
                'max_depth': 6,
                'learning_rate': 0.05,
                'n_estimators': 200,
                'objective': 'binary:logistic',
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': 0
            }
            if params:
                default_params.update(params)
            return xgb.XGBClassifier(**default_params)
        except ImportError:
            logger.warning("XGBoost 未安装")
            return None
    
    def _get_lightgbm(self, params: dict = None):
        """获取 LightGBM 模型"""
        try:
            import lightgbm as lgb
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
        except ImportError:
            logger.warning("LightGBM 未安装")
            return None
    
    def _get_randomforest(self, params: dict = None):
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
    
    def fit(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> dict:
        """
        训练集成模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            cv_folds: 交叉验证折数
            
        Returns:
            训练结果
        """
        logger.info("开始训练集成模型")
        
        # 保存特征名
        self.feature_names = list(X.columns)
        
        # 预处理
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_scaled = self.scaler.fit_transform(X_clean)
        
        # 获取可用模型
        model_getters = {
            'xgboost': self._get_xgboost,
            'lightgbm': self._get_lightgbm,
            'randomforest': self._get_randomforest
        }
        
        results = {}
        total_weight = 0
        
        for name, getter in model_getters.items():
            model = getter(self.config.get(name, {}))
            if model is None:
                continue
            
            # 时间序列交叉验证
            tscv = TimeSeriesSplit(n_splits=cv_folds)
            cv_scores = []
            
            for train_idx, val_idx in tscv.split(X_scaled):
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                model.fit(X_train, y_train)
                y_prob = model.predict_proba(X_val)[:, 1]
                
                if len(np.unique(y_val)) > 1:
                    score = roc_auc_score(y_val, y_prob)
                else:
                    score = 0.5
                cv_scores.append(score)
            
            # 全量训练
            model.fit(X_scaled, y)
            
            self.models[name] = model
            total_weight += self.weights.get(name, 0)
            
            avg_auc = np.mean(cv_scores)
            results[name] = {
                'cv_auc': avg_auc,
                'weight': self.weights.get(name, 0)
            }
            
            logger.info(f"{name} 训练完成: AUC={avg_auc:.4f}")
        
        # 重新归一化权重
        if total_weight > 0:
            for name in self.models:
                self.weights[name] = self.weights.get(name, 0) / total_weight
        
        self._is_fitted = True
        
        logger.info(f"集成模型训练完成: {len(self.models)} 个子模型")
        return results
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率（加权平均）
        
        Args:
            X: 特征矩阵
            
        Returns:
            正类概率数组
        """
        if not self._is_fitted:
            raise RuntimeError("模型未训练")
        
        # 预处理
        X_clean = X[self.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0)
        X_scaled = self.scaler.transform(X_clean)
        
        # 加权平均
        weighted_probs = np.zeros(len(X))
        
        for name, model in self.models.items():
            probs = model.predict_proba(X_scaled)[:, 1]
            weighted_probs += probs * self.weights[name]
        
        return weighted_probs
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            threshold: 分类阈值
            
        Returns:
            预测类别
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        获取加权特征重要性
        
        Args:
            top_n: 返回数量
            
        Returns:
            特征重要性 DataFrame
        """
        importance = np.zeros(len(self.feature_names))
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance += model.feature_importances_ * self.weights[name]
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df.head(top_n)
    
    def save(self, save_dir: str = "./data/models") -> str:
        """
        保存集成模型
        
        Args:
            save_dir: 保存目录
            
        Returns:
            模型文件路径
        """
        save_path = ensure_dir(save_dir)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        model_file = save_path / f"ensemble_{timestamp}.pkl"
        
        with open(model_file, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'weights': self.weights,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
        
        logger.info(f"集成模型已保存: {model_file}")
        return str(model_file)
    
    def load(self, model_file: str):
        """
        加载集成模型
        
        Args:
            model_file: 模型文件路径
        """
        with open(model_file, 'rb') as f:
            data = pickle.load(f)
        
        self.models = data['models']
        self.weights = data['weights']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self._is_fitted = True
        
        logger.info(f"集成模型已加载: {model_file}")
