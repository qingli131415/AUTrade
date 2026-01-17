"""
基准策略模块
提供多个基准策略用于对比回测
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional

from src.utils.logger import get_logger

logger = get_logger("backtest.benchmarks")


class BuyAndHoldStrategy:
    """
    买入持有策略
    
    在起始日买入，持有到结束
    """
    
    def __init__(self):
        self.name = "Buy & Hold"
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        生成信号序列
        
        Args:
            df: 价格数据
            
        Returns:
            信号序列（全部为1=持仓）
        """
        return pd.Series(1, index=df.index, name='signal')
    
    def run_backtest(self, df: pd.DataFrame, 
                    initial_capital: float = 100000) -> dict:
        """
        运行回测
        
        Args:
            df: 价格数据
            initial_capital: 初始资金
            
        Returns:
            回测结果
        """
        close = df['close']
        
        # 计算收益
        total_return = (close.iloc[-1] - close.iloc[0]) / close.iloc[0]
        
        # 日收益率
        daily_returns = close.pct_change()
        
        # 年化收益
        days = (close.index[-1] - close.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # 波动率
        annual_volatility = daily_returns.std() * np.sqrt(252)
        
        # 夏普比率
        sharpe = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cummax = close.cummax()
        max_drawdown = ((cummax - close) / cummax).max()
        
        return {
            'strategy': self.name,
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'trade_count': 1
        }


class MACrossStrategy:
    """
    均线交叉策略
    
    短期均线上穿长期均线买入，下穿卖出
    """
    
    def __init__(self, short_period: int = 5, long_period: int = 20):
        self.short_period = short_period
        self.long_period = long_period
        self.name = f"MA Cross ({short_period}/{long_period})"
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        生成信号序列
        
        Args:
            df: 价格数据
            
        Returns:
            信号序列（1=持仓, 0=空仓）
        """
        close = df['close']
        
        ma_short = close.rolling(self.short_period).mean()
        ma_long = close.rolling(self.long_period).mean()
        
        # 金叉持仓
        signal = (ma_short > ma_long).astype(int)
        
        return signal.fillna(0)
    
    def run_backtest(self, df: pd.DataFrame,
                    initial_capital: float = 100000,
                    commission: float = 0.0002) -> dict:
        """
        运行回测
        
        Args:
            df: 价格数据
            initial_capital: 初始资金
            commission: 手续费率
            
        Returns:
            回测结果
        """
        signals = self.generate_signals(df)
        close = df['close']
        
        # 日收益率
        daily_returns = close.pct_change()
        
        # 策略收益
        strategy_returns = signals.shift(1) * daily_returns
        
        # 扣除交易成本
        signal_change = signals.diff().abs()
        costs = signal_change * commission
        strategy_returns = strategy_returns - costs.fillna(0)
        
        # 累计收益
        cumulative = (1 + strategy_returns.fillna(0)).cumprod()
        total_return = cumulative.iloc[-1] - 1
        
        # 年化收益
        days = (close.index[-1] - close.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # 波动率
        annual_volatility = strategy_returns.std() * np.sqrt(252)
        
        # 夏普比率
        sharpe = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cummax = cumulative.cummax()
        max_drawdown = ((cummax - cumulative) / cummax).max()
        
        # 交易次数
        trade_count = int(signal_change.sum() / 2)
        
        return {
            'strategy': self.name,
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'trade_count': trade_count
        }


class RandomEntryStrategy:
    """
    随机入场策略
    
    随机选择入场点，固定持有天数
    """
    
    def __init__(self, entry_prob: float = 0.05, hold_days: int = 20, seed: int = 42):
        self.entry_prob = entry_prob
        self.hold_days = hold_days
        self.seed = seed
        self.name = f"Random Entry ({entry_prob:.0%}, hold={hold_days}d)"
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        生成信号序列
        
        Args:
            df: 价格数据
            
        Returns:
            信号序列
        """
        np.random.seed(self.seed)
        n = len(df)
        
        # 随机入场点
        entry_points = np.random.random(n) < self.entry_prob
        
        # 持仓信号
        signal = np.zeros(n)
        
        for i, is_entry in enumerate(entry_points):
            if is_entry:
                end = min(i + self.hold_days, n)
                signal[i:end] = 1
        
        return pd.Series(signal, index=df.index, name='signal')
    
    def run_backtest(self, df: pd.DataFrame,
                    initial_capital: float = 100000,
                    commission: float = 0.0002) -> dict:
        """
        运行回测
        """
        signals = self.generate_signals(df)
        close = df['close']
        
        daily_returns = close.pct_change()
        strategy_returns = signals.shift(1) * daily_returns
        
        signal_change = signals.diff().abs()
        costs = signal_change * commission
        strategy_returns = strategy_returns - costs.fillna(0)
        
        cumulative = (1 + strategy_returns.fillna(0)).cumprod()
        total_return = cumulative.iloc[-1] - 1
        
        days = (close.index[-1] - close.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        annual_volatility = strategy_returns.std() * np.sqrt(252)
        sharpe = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0
        
        cummax = cumulative.cummax()
        max_drawdown = ((cummax - cumulative) / cummax).max()
        trade_count = int(signal_change.sum() / 2)
        
        return {
            'strategy': self.name,
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'trade_count': trade_count
        }


class BenchmarkComparison:
    """
    基准策略对比
    """
    
    def __init__(self):
        self.benchmarks = [
            BuyAndHoldStrategy(),
            MACrossStrategy(5, 20),
            MACrossStrategy(10, 30),
            RandomEntryStrategy(0.05, 20)
        ]
    
    def run_all(self, df: pd.DataFrame, 
               ai_strategy_result: dict = None) -> pd.DataFrame:
        """
        运行所有基准策略并对比
        
        Args:
            df: 价格数据
            ai_strategy_result: AI策略回测结果
            
        Returns:
            对比结果 DataFrame
        """
        results = []
        
        # 运行所有基准
        for benchmark in self.benchmarks:
            result = benchmark.run_backtest(df)
            results.append(result)
        
        # 添加 AI 策略（如果提供）
        if ai_strategy_result:
            ai_result = {
                'strategy': 'AI Strategy',
                'total_return': ai_strategy_result.get('total_return', 0),
                'annual_return': ai_strategy_result.get('annual_return', 0),
                'annual_volatility': ai_strategy_result.get('annual_volatility', 0),
                'sharpe_ratio': ai_strategy_result.get('sharpe_ratio', 0),
                'max_drawdown': ai_strategy_result.get('max_drawdown', 0),
                'trade_count': ai_strategy_result.get('trade_count', 0)
            }
            results.insert(0, ai_result)
        
        # 创建对比表
        df_results = pd.DataFrame(results)
        
        return df_results
    
    def format_comparison(self, df: pd.DataFrame) -> str:
        """
        格式化对比结果
        
        Args:
            df: 对比结果 DataFrame
            
        Returns:
            格式化字符串
        """
        lines = [
            "=" * 80,
            "策略对比报告",
            "=" * 80,
            "",
            f"{'策略':<25} {'总收益':>10} {'年化收益':>10} {'夏普比率':>10} {'最大回撤':>10} {'交易数':>8}",
            "-" * 80
        ]
        
        for _, row in df.iterrows():
            lines.append(
                f"{row['strategy']:<25} "
                f"{row['total_return']:>9.2%} "
                f"{row['annual_return']:>9.2%} "
                f"{row['sharpe_ratio']:>10.2f} "
                f"{row['max_drawdown']:>9.2%} "
                f"{row['trade_count']:>8}"
            )
        
        lines.append("=" * 80)
        return "\n".join(lines)


def compare_with_benchmarks(df: pd.DataFrame, 
                           ai_result: dict = None) -> pd.DataFrame:
    """
    便捷函数：与基准策略对比
    
    Args:
        df: 价格数据
        ai_result: AI策略回测结果
        
    Returns:
        对比结果
    """
    comparison = BenchmarkComparison()
    return comparison.run_all(df, ai_result)
