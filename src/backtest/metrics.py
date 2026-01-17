"""
回测绩效指标模块
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional

from src.utils.logger import get_logger

logger = get_logger("backtest.metrics")


def calculate_returns(prices: pd.Series) -> pd.Series:
    """计算收益率序列"""
    return prices.pct_change()


def calculate_cumulative_returns(returns: pd.Series) -> pd.Series:
    """计算累计收益"""
    return (1 + returns).cumprod() - 1


def calculate_annual_return(total_return: float, days: int) -> float:
    """计算年化收益率"""
    if days <= 0:
        return 0.0
    return (1 + total_return) ** (365 / days) - 1


def calculate_volatility(returns: pd.Series, annual: bool = True) -> float:
    """
    计算波动率
    
    Args:
        returns: 日收益率序列
        annual: 是否年化
        
    Returns:
        波动率
    """
    vol = returns.std()
    if annual:
        vol = vol * np.sqrt(252)
    return vol


def calculate_sharpe_ratio(returns: pd.Series, 
                          rf_rate: float = 0.02) -> float:
    """
    计算夏普比率
    
    Args:
        returns: 日收益率序列
        rf_rate: 无风险利率（年化）
        
    Returns:
        夏普比率
    """
    if returns.empty or returns.std() == 0:
        return 0.0
    
    excess_return = returns.mean() * 252 - rf_rate
    volatility = returns.std() * np.sqrt(252)
    
    return excess_return / volatility if volatility > 0 else 0


def calculate_max_drawdown(equity: pd.Series) -> float:
    """
    计算最大回撤
    
    Args:
        equity: 权益曲线
        
    Returns:
        最大回撤比例
    """
    if equity.empty:
        return 0.0
    
    cummax = equity.cummax()
    drawdown = (cummax - equity) / cummax
    return drawdown.max()


def calculate_drawdown_series(equity: pd.Series) -> pd.Series:
    """
    计算回撤序列
    
    Args:
        equity: 权益曲线
        
    Returns:
        回撤序列
    """
    cummax = equity.cummax()
    return (cummax - equity) / cummax


def calculate_calmar_ratio(annual_return: float, 
                          max_drawdown: float) -> float:
    """
    计算卡玛比率
    
    Args:
        annual_return: 年化收益率
        max_drawdown: 最大回撤
        
    Returns:
        卡玛比率
    """
    if max_drawdown <= 0:
        return 0.0
    return annual_return / max_drawdown


def calculate_sortino_ratio(returns: pd.Series,
                           rf_rate: float = 0.02) -> float:
    """
    计算索提诺比率（仅考虑下行波动）
    
    Args:
        returns: 日收益率
        rf_rate: 无风险利率
        
    Returns:
        索提诺比率
    """
    if returns.empty:
        return 0.0
    
    excess_return = returns.mean() * 252 - rf_rate
    
    # 下行波动率
    negative_returns = returns[returns < 0]
    downside_vol = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
    
    return excess_return / downside_vol if downside_vol > 0 else 0


def calculate_win_rate(trades: list) -> float:
    """
    计算胜率
    
    Args:
        trades: 交易记录列表
        
    Returns:
        胜率
    """
    if not trades:
        return 0.0
    
    winning = sum(1 for t in trades if t.get('pnl_pct', 0) > 0)
    return winning / len(trades)


def calculate_profit_factor(trades: list) -> float:
    """
    计算盈亏比
    
    Args:
        trades: 交易记录列表
        
    Returns:
        盈亏比
    """
    if not trades:
        return 0.0
    
    gross_profit = sum(t['pnl_pct'] for t in trades if t.get('pnl_pct', 0) > 0)
    gross_loss = abs(sum(t['pnl_pct'] for t in trades if t.get('pnl_pct', 0) < 0))
    
    return gross_profit / gross_loss if gross_loss > 0 else float('inf')


def calculate_all_metrics(equity: pd.Series,
                         trades: list = None,
                         initial_capital: float = 100000) -> Dict:
    """
    计算所有绩效指标
    
    Args:
        equity: 权益曲线
        trades: 交易记录
        initial_capital: 初始资金
        
    Returns:
        指标字典
    """
    if equity.empty:
        return {}
    
    # 收益率
    total_return = (equity.iloc[-1] - initial_capital) / initial_capital
    days = (equity.index[-1] - equity.index[0]).days
    annual_return = calculate_annual_return(total_return, days)
    
    # 日收益率
    daily_returns = equity.pct_change().dropna()
    
    # 波动率
    annual_volatility = calculate_volatility(daily_returns, annual=True)
    
    # 风险指标
    max_drawdown = calculate_max_drawdown(equity)
    sharpe = calculate_sharpe_ratio(daily_returns)
    sortino = calculate_sortino_ratio(daily_returns)
    calmar = calculate_calmar_ratio(annual_return, max_drawdown)
    
    metrics = {
        'total_return': total_return,
        'annual_return': annual_return,
        'annual_volatility': annual_volatility,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe,
        'sortino_ratio': sortino,
        'calmar_ratio': calmar,
        'final_equity': equity.iloc[-1],
        'trading_days': days
    }
    
    # 交易统计
    if trades:
        metrics['trade_count'] = len(trades)
        metrics['win_rate'] = calculate_win_rate(trades)
        metrics['profit_factor'] = calculate_profit_factor(trades)
        
        winning_trades = [t for t in trades if t.get('pnl_pct', 0) > 0]
        losing_trades = [t for t in trades if t.get('pnl_pct', 0) <= 0]
        
        metrics['avg_win'] = np.mean([t['pnl_pct'] for t in winning_trades]) if winning_trades else 0
        metrics['avg_loss'] = np.mean([t['pnl_pct'] for t in losing_trades]) if losing_trades else 0
    
    return metrics


def format_metrics_report(metrics: Dict) -> str:
    """
    格式化指标报告
    
    Args:
        metrics: 指标字典
        
    Returns:
        格式化的报告字符串
    """
    lines = [
        "=" * 40,
        "绩效指标报告",
        "=" * 40,
        "",
        "【收益指标】",
        f"  累计收益率: {metrics.get('total_return', 0):.2%}",
        f"  年化收益率: {metrics.get('annual_return', 0):.2%}",
        f"  年化波动率: {metrics.get('annual_volatility', 0):.2%}",
        "",
        "【风险指标】",
        f"  最大回撤: {metrics.get('max_drawdown', 0):.2%}",
        f"  夏普比率: {metrics.get('sharpe_ratio', 0):.2f}",
        f"  索提诺比率: {metrics.get('sortino_ratio', 0):.2f}",
        f"  卡玛比率: {metrics.get('calmar_ratio', 0):.2f}",
        "",
    ]
    
    if 'trade_count' in metrics:
        lines.extend([
            "【交易统计】",
            f"  交易次数: {metrics.get('trade_count', 0)}",
            f"  胜率: {metrics.get('win_rate', 0):.1%}",
            f"  盈亏比: {metrics.get('profit_factor', 0):.2f}",
            f"  平均盈利: {metrics.get('avg_win', 0):.2%}",
            f"  平均亏损: {metrics.get('avg_loss', 0):.2%}",
        ])
    
    lines.append("=" * 40)
    
    return "\n".join(lines)


def compare_metrics(metrics_dict: Dict[str, Dict]) -> pd.DataFrame:
    """
    对比多个策略的指标
    
    Args:
        metrics_dict: {策略名: 指标字典}
        
    Returns:
        对比 DataFrame
    """
    if not metrics_dict:
        return pd.DataFrame()
    
    rows = []
    for name, metrics in metrics_dict.items():
        row = {'strategy': name}
        row.update(metrics)
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.set_index('strategy')
    
    return df
