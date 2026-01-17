"""
黄金宏观因子深度分析模块
综合多维度、多时间尺度的牛熊判断

核心逻辑：
1. 趋势持续性（价格面）- 权重30%
2. 实际利率环境（宏观面）- 权重25%  
3. 美元趋势（汇率面）- 权重20%
4. 避险需求（情绪面）- 权重15%
5. 黄金ETF资金流向 - 权重10%
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta

from src.utils.logger import get_logger

logger = get_logger("features.macro_analysis")


class GoldMacroAnalyzer:
    """
    黄金市场宏观分析器
    
    评分体系 (0-100):
    - 90-100: 超级牛市 (全仓做多)
    - 75-90:  强牛市 (8成仓位)
    - 60-75:  弱牛市 (6成仓位)
    - 45-60:  震荡市 (4成仓位)
    - 30-45:  弱熊市 (2成仓位)
    - 0-30:   强熊市 (空仓)
    """
    
    REGIME_CONFIG = {
        'super_bull':  {'min': 90, 'max': 100, 'name': '超级牛市', 'position': 1.0},
        'strong_bull': {'min': 75, 'max': 90,  'name': '强牛市',   'position': 0.8},
        'weak_bull':   {'min': 60, 'max': 75,  'name': '弱牛市',   'position': 0.6},
        'sideways':    {'min': 45, 'max': 60,  'name': '震荡市',   'position': 0.4},
        'weak_bear':   {'min': 30, 'max': 45,  'name': '弱熊市',   'position': 0.2},
        'strong_bear': {'min': 0,  'max': 30,  'name': '强熊市',   'position': 0.0},
    }
    
    # 因子权重 (总和=1.0)
    FACTOR_WEIGHTS = {
        'trend_persistence': 0.30,  # 趋势持续性
        'real_rate':         0.25,  # 实际利率
        'usd_trend':         0.20,  # 美元趋势
        'risk_sentiment':    0.15,  # 避险情绪
        'etf_flow':          0.10,  # ETF资金流
    }
    
    def __init__(self, config: dict = None):
        self.config = config or {}
    
    def analyze(self, df: pd.DataFrame, macro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        综合分析黄金市场宏观环境
        
        Args:
            df: 黄金价格数据
            macro_df: 宏观数据
            
        Returns:
            包含分析结果的 DataFrame
        """
        result = df.copy()
        
        # 1. 趋势持续性因子 (30%)
        trend_score = self._calc_trend_persistence(df)
        result['Factor_Trend'] = trend_score
        
        # 2. 实际利率因子 (25%)
        rate_score = self._calc_real_rate_factor(df, macro_df)
        result['Factor_Rate'] = rate_score
        
        # 3. 美元趋势因子 (20%) - 使用黄金/A股相关性代替
        usd_score = self._calc_usd_proxy_factor(df, macro_df)
        result['Factor_USD'] = usd_score
        
        # 4. 避险情绪因子 (15%)
        risk_score = self._calc_risk_sentiment(df)
        result['Factor_Risk'] = risk_score
        
        # 5. ETF资金流因子 (10%)
        etf_score = self._calc_etf_flow(df, macro_df)
        result['Factor_ETF'] = etf_score
        
        # 综合评分
        result['Macro_Score'] = (
            trend_score * self.FACTOR_WEIGHTS['trend_persistence'] +
            rate_score * self.FACTOR_WEIGHTS['real_rate'] +
            usd_score * self.FACTOR_WEIGHTS['usd_trend'] +
            risk_score * self.FACTOR_WEIGHTS['risk_sentiment'] +
            etf_score * self.FACTOR_WEIGHTS['etf_flow']
        )
        
        # 确定Regime
        result['Macro_Regime'] = result['Macro_Score'].apply(self._score_to_regime)
        result['Suggested_Position'] = result['Macro_Regime'].apply(
            lambda x: self.REGIME_CONFIG.get(x, {}).get('position', 0.5)
        )
        
        logger.info("宏观因子分析完成")
        return result
    
    def _calc_trend_persistence(self, df: pd.DataFrame) -> pd.Series:
        """
        计算趋势持续性因子
        
        考虑:
        1. 价格相对均线位置
        2. 累计涨幅
        3. 新高频率
        4. 均线排列
        """
        close = df['close']
        score = pd.Series(50.0, index=df.index)  # 基准分
        
        # 1. 价格 vs 多条均线的强度 (最多+20分)
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma120 = close.rolling(120).mean()
        
        # 价格在均线上方的程度
        above_ma20 = (close > ma20).astype(float) * 5
        above_ma60 = (close > ma60).astype(float) * 7
        above_ma120 = (close > ma120).astype(float) * 8
        score += above_ma20 + above_ma60 + above_ma120
        
        # 2. 累计涨幅 (60日/120日) (最多+15分)
        ret_60d = close.pct_change(60)
        ret_120d = close.pct_change(120)
        
        # 60日涨幅评分 (每涨10%加5分)
        score += (ret_60d * 50).clip(-10, 10)
        # 120日涨幅评分
        score += (ret_120d * 25).clip(-5, 5)
        
        # 3. 创新高频率 (最多+10分)
        # 计算过去60天创新高的次数
        rolling_max = close.rolling(60).max()
        is_new_high = (close >= rolling_max).astype(float)
        new_high_freq = is_new_high.rolling(60).sum()  # 60天内新高次数
        score += (new_high_freq / 3).clip(0, 10)  # 每3次加1分，最多10分
        
        # 4. 均线排列 (最多+5分)
        # 多头排列: MA20 > MA60 > MA120
        bullish_alignment = (
            (ma20 > ma60).astype(float) * 2.5 +
            (ma60 > ma120).astype(float) * 2.5
        )
        score += bullish_alignment
        
        # 5. 负向：创新低惩罚 (最多-15分)
        rolling_min = close.rolling(60).min()
        is_new_low = (close <= rolling_min).astype(float)
        score -= is_new_low * 15
        
        return score.clip(0, 100).fillna(50)
    
    def _calc_real_rate_factor(self, df: pd.DataFrame, 
                               macro_df: pd.DataFrame = None) -> pd.Series:
        """
        计算实际利率因子
        
        实际利率 = 名义利率 - 通胀预期
        实际利率下降 → 黄金利多
        实际利率上升 → 黄金利空
        """
        score = pd.Series(50.0, index=df.index)
        
        if macro_df is None or macro_df.empty:
            return score
        
        # 对齐数据
        macro_aligned = macro_df.reindex(df.index, method='ffill')
        
        # 使用美国10年国债收益率
        if 'US_10Y_Yield' in macro_aligned.columns:
            us_yield = macro_aligned['US_10Y_Yield']
            
            # 1. 收益率绝对水平 (历史分位数评分)
            yield_percentile = us_yield.rolling(250).rank(pct=True)
            # 收益率低 → 加分 (低利率利多黄金)
            level_score = (1 - yield_percentile) * 30 - 15  # -15 到 +15
            score += level_score.fillna(0)
            
            # 2. 收益率变化趋势
            yield_change_60d = us_yield.diff(60)
            # 降息 → 加分
            trend_score = -yield_change_60d * 20  # 降0.5%加10分
            score += trend_score.fillna(0).clip(-15, 15)
        
        # 使用中国10年国债作为补充
        if 'CN_10Y_Yield' in macro_aligned.columns:
            cn_yield = macro_aligned['CN_10Y_Yield']
            cn_change_60d = cn_yield.diff(60)
            score += (-cn_change_60d * 10).fillna(0).clip(-5, 5)
        
        return score.clip(0, 100).fillna(50)
    
    def _calc_usd_proxy_factor(self, df: pd.DataFrame,
                               macro_df: pd.DataFrame = None) -> pd.Series:
        """
        美元趋势代理因子
        
        由于无法获取DXY，使用以下代理:
        1. 黄金相对表现 (黄金涨 = 美元可能弱)
        2. 利差变化
        """
        score = pd.Series(50.0, index=df.index)
        
        close = df['close']
        
        # 1. 黄金动量作为美元弱势代理
        momentum_60d = close.pct_change(60)
        # 黄金涨 → 可能美元弱 → 加分
        score += (momentum_60d * 100).clip(-20, 20)
        
        if macro_df is not None and not macro_df.empty:
            macro_aligned = macro_df.reindex(df.index, method='ffill')
            
            # 2. 中美利差 (美债-中债) 下降 → 美元走弱
            if 'US_10Y_Yield' in macro_aligned.columns and 'CN_10Y_Yield' in macro_aligned.columns:
                spread = macro_aligned['US_10Y_Yield'] - macro_aligned['CN_10Y_Yield']
                spread_change = spread.diff(60)
                # 利差缩小 → 美元走弱 → 利多黄金
                score += (-spread_change * 15).fillna(0).clip(-10, 10)
        
        return score.clip(0, 100).fillna(50)
    
    def _calc_risk_sentiment(self, df: pd.DataFrame) -> pd.Series:
        """
        避险情绪因子
        
        使用波动率作为代理:
        - 波动率飙升 → 恐慌 → 避险买金
        - 波动率低迷 → 乐观 → 不需要避险
        """
        score = pd.Series(50.0, index=df.index)
        
        close = df['close']
        
        # 1. 历史波动率
        returns = close.pct_change()
        vol_20d = returns.rolling(20).std() * np.sqrt(252) * 100  # 年化%
        vol_60d = returns.rolling(60).std() * np.sqrt(252) * 100
        
        # 波动率相对历史水平
        vol_percentile = vol_20d.rolling(250).rank(pct=True)
        
        # 高波动 → 加分（避险需求）
        score += (vol_percentile * 20 - 10)  # -10 到 +10
        
        # 2. 波动率飙升（短期vs长期）
        vol_spike = vol_20d / vol_60d
        # 波动率突然上升 → 恐慌 → 避险买金
        score += ((vol_spike - 1) * 20).clip(-10, 10)
        
        # 3. 下跌波动率（恐慌更明显）
        downside_vol = returns[returns < 0].rolling(20).std()
        # 这里简化处理
        
        return score.clip(0, 100).fillna(50)
    
    def _calc_etf_flow(self, df: pd.DataFrame,
                       macro_df: pd.DataFrame = None) -> pd.Series:
        """
        ETF资金流因子
        
        黄金ETF净申购 = 市场看多情绪
        """
        score = pd.Series(50.0, index=df.index)
        
        if macro_df is None or macro_df.empty:
            return score
        
        macro_aligned = macro_df.reindex(df.index, method='ffill')
        
        if 'Gold_ETF' in macro_aligned.columns:
            etf = macro_aligned['Gold_ETF']
            
            # 1. ETF动量
            etf_momentum = etf.pct_change(20)
            score += (etf_momentum * 150).fillna(0).clip(-15, 15)
            
            # 2. ETF趋势
            etf_ma = etf.rolling(60).mean()
            etf_above_ma = (etf > etf_ma).astype(float) * 10
            score += etf_above_ma
            
            # 3. ETF相对黄金表现（如果ETF涨幅超过黄金，说明有资金流入）
            gold_momentum = df['close'].pct_change(20)
            relative = etf_momentum - gold_momentum
            score += (relative * 75).fillna(0).clip(-5, 5)
        
        return score.clip(0, 100).fillna(50)
    
    def _score_to_regime(self, score: float) -> str:
        """评分转换为Regime"""
        for regime, config in self.REGIME_CONFIG.items():
            if config['min'] <= score < config['max']:
                return regime
        return 'sideways'
    
    def get_analysis_report(self, df: pd.DataFrame,
                           macro_df: pd.DataFrame = None) -> dict:
        """
        生成分析报告
        """
        if 'Macro_Score' not in df.columns:
            df = self.analyze(df, macro_df)
        
        latest = df.iloc[-1]
        score = latest['Macro_Score']
        regime = latest['Macro_Regime']
        
        # 各因子贡献
        factors = {}
        for factor in ['Trend', 'Rate', 'USD', 'Risk', 'ETF']:
            col = f'Factor_{factor}'
            if col in df.columns:
                factors[factor] = {
                    'score': latest[col],
                    'contribution': latest[col] * list(self.FACTOR_WEIGHTS.values())[list(['Trend', 'Rate', 'USD', 'Risk', 'ETF']).index(factor)]
                }
        
        return {
            'date': str(df.index[-1]),
            'total_score': score,
            'regime': regime,
            'regime_name': self.REGIME_CONFIG.get(regime, {}).get('name', '未知'),
            'suggested_position': self.REGIME_CONFIG.get(regime, {}).get('position', 0.5),
            'factors': factors,
            'recommendation': self._get_recommendation(regime, score)
        }
    
    def _get_recommendation(self, regime: str, score: float) -> str:
        """生成策略建议"""
        recs = {
            'super_bull': f'🚀 超级牛市 (评分{score:.1f})：全仓做多，回调即加仓，持有为主',
            'strong_bull': f'📈 强牛市 (评分{score:.1f})：80%仓位，趋势跟踪，逢低加仓',
            'weak_bull': f'📊 弱牛市 (评分{score:.1f})：60%仓位，波段操作，设好止损',
            'sideways': f'↔️ 震荡市 (评分{score:.1f})：40%仓位，高抛低吸，控制仓位',
            'weak_bear': f'📉 弱熊市 (评分{score:.1f})：20%仓位，观望为主，等待机会',
            'strong_bear': f'⚠️ 强熊市 (评分{score:.1f})：空仓观望，不抄底，等趋势反转',
        }
        return recs.get(regime, '未知状态')
    
    def validate_against_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        验证评分与实际收益的相关性
        """
        if 'Macro_Score' not in df.columns:
            df = self.analyze(df)
        
        # 计算未来收益
        for days in [20, 60, 120]:
            df[f'future_ret_{days}d'] = df['close'].pct_change(days).shift(-days)
        
        # 按评分分组统计收益
        df['score_bin'] = pd.cut(df['Macro_Score'], 
                                 bins=[0, 30, 45, 60, 75, 90, 100],
                                 labels=['强熊', '弱熊', '震荡', '弱牛', '强牛', '超牛'])
        
        stats = df.groupby('score_bin').agg({
            'future_ret_60d': 'mean',
            'Macro_Score': 'count'
        }).rename(columns={'Macro_Score': '样本数', 'future_ret_60d': '60日平均收益'})
        
        return stats


def analyze_gold_macro(df: pd.DataFrame, 
                       macro_df: pd.DataFrame = None) -> dict:
    """
    便捷函数：分析黄金宏观环境
    """
    analyzer = GoldMacroAnalyzer()
    df_analyzed = analyzer.analyze(df, macro_df)
    return analyzer.get_analysis_report(df_analyzed, macro_df)
