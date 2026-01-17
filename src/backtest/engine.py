"""
回测引擎
基于信号执行策略回测
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.helpers import load_config, ensure_dir

logger = get_logger("backtest.engine")


class BacktestEngine:
    """
    策略回测引擎
    
    功能：
    1. 基于信号的向量化回测
    2. 交易成本模拟（手续费+滑点）
    3. 绩效统计
    4. 回测报告生成
    """
    
    def __init__(self, config: dict = None):
        """
        初始化回测引擎
        
        Args:
            config: 回测配置
        """
        if config is None:
            try:
                full_config = load_config()
                config = full_config.get('backtest', {})
            except FileNotFoundError:
                config = {}
        
        self.config = config
        
        # 回测参数
        self.initial_capital = config.get('initial_capital', 100000)
        self.commission = config.get('commission', 0.0002)  # 双边手续费
        self.slippage = config.get('slippage', 0.001)       # 滑点
        self.output_dir = config.get('output_dir', './reports/backtest')
        
        # 结果存储
        self.trades = []
        self.equity_curve = None
        self.metrics = {}
    
    def run(self, prices: pd.DataFrame, signals: pd.Series,
           stop_loss: float = 0.03, take_profit: float = 0.08) -> dict:
        """
        运行回测
        
        Args:
            prices: 价格数据（需包含 close 列）
            signals: 入场信号（1=买入信号, 0=无信号）
            stop_loss: 止损比例
            take_profit: 止盈比例
            
        Returns:
            回测结果字典
        """
        logger.info(f"开始回测: {len(prices)} 条数据")
        
        if 'close' not in prices.columns:
            raise ValueError("价格数据需包含 close 列")
        
        # 初始化
        cash = self.initial_capital
        position = 0
        entry_price = 0
        trades = []
        
        # 权益曲线
        equity = pd.Series(index=prices.index, dtype=float)
        
        close = prices['close']
        
        for i, date in enumerate(prices.index):
            price = close.iloc[i]
            signal = signals.iloc[i] if date in signals.index else 0
            
            # 当前权益
            if position > 0:
                current_equity = cash + position * price
            else:
                current_equity = cash
            
            equity.iloc[i] = current_equity
            
            # 持仓状态检查
            if position > 0:
                # 计算持仓收益
                pnl_pct = (price - entry_price) / entry_price
                
                # 止损检查
                if pnl_pct <= -stop_loss:
                    # 触发止损
                    exit_price = entry_price * (1 - stop_loss)
                    exit_price = exit_price * (1 - self.slippage)  # 滑点
                    
                    cash = position * exit_price * (1 - self.commission)
                    
                    trades.append({
                        'entry_date': entry_date,
                        'entry_price': entry_price,
                        'exit_date': date,
                        'exit_price': exit_price,
                        'pnl': cash - self.initial_capital,
                        'pnl_pct': pnl_pct,
                        'exit_reason': 'stop_loss'
                    })
                    
                    position = 0
                    logger.debug(f"止损平仓: {date}, PnL={pnl_pct:.2%}")
                
                # 止盈检查
                elif pnl_pct >= take_profit:
                    # 触发止盈
                    exit_price = entry_price * (1 + take_profit)
                    exit_price = exit_price * (1 - self.slippage)
                    
                    cash = position * exit_price * (1 - self.commission)
                    
                    trades.append({
                        'entry_date': entry_date,
                        'entry_price': entry_price,
                        'exit_date': date,
                        'exit_price': exit_price,
                        'pnl': cash - self.initial_capital,
                        'pnl_pct': pnl_pct,
                        'exit_reason': 'take_profit'
                    })
                    
                    position = 0
                    logger.debug(f"止盈平仓: {date}, PnL={pnl_pct:.2%}")
            
            # 入场信号处理
            if position == 0 and signal == 1:
                # 买入
                entry_price = price * (1 + self.slippage)  # 考虑滑点
                position = cash * (1 - self.commission) / entry_price
                cash = 0
                entry_date = date
                
                logger.debug(f"买入: {date}, 价格={entry_price:.2f}")
        
        # 最终平仓（如果还有持仓）
        if position > 0:
            final_price = close.iloc[-1] * (1 - self.slippage)
            cash = position * final_price * (1 - self.commission)
            pnl_pct = (final_price - entry_price) / entry_price
            
            trades.append({
                'entry_date': entry_date,
                'entry_price': entry_price,
                'exit_date': prices.index[-1],
                'exit_price': final_price,
                'pnl': cash - self.initial_capital,
                'pnl_pct': pnl_pct,
                'exit_reason': 'end_of_period'
            })
        
        # 保存结果
        self.trades = trades
        self.equity_curve = equity
        
        # 计算指标
        self.metrics = self._calculate_metrics(equity, trades, prices)
        
        logger.info(f"回测完成: {len(trades)} 笔交易, "
                   f"总收益={self.metrics['total_return']:.2%}")
        
        return {
            'metrics': self.metrics,
            'trades': trades,
            'equity_curve': equity
        }
    
    def _calculate_metrics(self, equity: pd.Series, 
                          trades: List[dict],
                          prices: pd.DataFrame) -> dict:
        """
        计算绩效指标
        
        Args:
            equity: 权益曲线
            trades: 交易记录
            prices: 价格数据
            
        Returns:
            指标字典
        """
        # 收益指标
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        
        # 年化收益
        days = (equity.index[-1] - equity.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # 日收益率
        daily_returns = equity.pct_change().dropna()
        
        # 波动率
        annual_volatility = daily_returns.std() * np.sqrt(252)
        
        # 夏普比率（假设无风险利率 2%）
        rf_rate = 0.02
        excess_return = annual_return - rf_rate
        sharpe_ratio = excess_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cummax = equity.cummax()
        drawdown = (cummax - equity) / cummax
        max_drawdown = drawdown.max()
        
        # 卡玛比率
        calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0
        
        # 交易统计
        trade_count = len(trades)
        
        if trade_count > 0:
            winning_trades = [t for t in trades if t['pnl_pct'] > 0]
            losing_trades = [t for t in trades if t['pnl_pct'] <= 0]
            
            win_rate = len(winning_trades) / trade_count
            
            avg_win = np.mean([t['pnl_pct'] for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([t['pnl_pct'] for t in losing_trades]) if losing_trades else 0
            
            profit_factor = -avg_win / avg_loss if avg_loss != 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        return {
            'initial_capital': self.initial_capital,
            'final_equity': equity.iloc[-1],
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'trade_count': trade_count,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'start_date': str(equity.index[0]),
            'end_date': str(equity.index[-1]),
            'trading_days': days
        }
    
    def run_simple(self, prices: pd.DataFrame, signals: pd.Series) -> dict:
        """
        简单回测（无止盈止损）
        
        Args:
            prices: 价格数据
            signals: 信号序列（1=持仓, 0=空仓）
            
        Returns:
            回测结果
        """
        close = prices['close']
        
        # 日收益率
        daily_returns = close.pct_change()
        
        # 策略收益（根据前一日信号决定今日是否持仓）
        strategy_returns = signals.shift(1) * daily_returns
        strategy_returns = strategy_returns.fillna(0)
        
        # 扣除交易成本（信号变化时）
        signal_change = signals.diff().abs()
        costs = signal_change * (self.commission + self.slippage)
        strategy_returns = strategy_returns - costs.fillna(0)
        
        # 权益曲线
        equity = self.initial_capital * (1 + strategy_returns).cumprod()
        self.equity_curve = equity
        
        # 计算指标
        self.metrics = self._calculate_metrics_simple(equity, strategy_returns, signal_change)
        
        return {
            'metrics': self.metrics,
            'equity_curve': equity,
            'returns': strategy_returns
        }
    
    def _calculate_metrics_simple(self, equity: pd.Series,
                                  returns: pd.Series,
                                  signal_change: pd.Series) -> dict:
        """简化版指标计算"""
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        
        days = (equity.index[-1] - equity.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0
        
        cummax = equity.cummax()
        max_drawdown = ((cummax - equity) / cummax).max()
        
        trade_count = int(signal_change.sum() / 2)
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'trade_count': trade_count,
            'start_date': str(equity.index[0]),
            'end_date': str(equity.index[-1])
        }
    
    def export_report(self, output_path: str = None) -> str:
        """
        导出回测报告
        
        Args:
            output_path: 输出路径
            
        Returns:
            报告文件路径
        """
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_dir = ensure_dir(self.output_dir)
            output_path = output_dir / f"backtest_report_{timestamp}.md"
        
        report = self._generate_report()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"报告已导出: {output_path}")
        return str(output_path)
    
    def _generate_report(self) -> str:
        """生成 Markdown 报告"""
        m = self.metrics
        
        report = f"""# 回测报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 回测概览

| 指标 | 数值 |
|------|------|
| 初始资金 | ¥{m.get('initial_capital', 0):,.0f} |
| 最终权益 | ¥{m.get('final_equity', 0):,.0f} |
| 测试周期 | {m.get('start_date', 'N/A')} ~ {m.get('end_date', 'N/A')} |
| 交易天数 | {m.get('trading_days', 0)} 天 |

## 收益指标

| 指标 | 数值 |
|------|------|
| 累计收益 | {m.get('total_return', 0):.2%} |
| 年化收益 | {m.get('annual_return', 0):.2%} |
| 年化波动率 | {m.get('annual_volatility', 0):.2%} |

## 风险指标

| 指标 | 数值 |
|------|------|
| 最大回撤 | {m.get('max_drawdown', 0):.2%} |
| 夏普比率 | {m.get('sharpe_ratio', 0):.2f} |
| 卡玛比率 | {m.get('calmar_ratio', 0):.2f} |

## 交易统计

| 指标 | 数值 |
|------|------|
| 交易次数 | {m.get('trade_count', 0)} |
| 胜率 | {m.get('win_rate', 0):.1%} |
| 平均盈利 | {m.get('avg_win', 0):.2%} |
| 平均亏损 | {m.get('avg_loss', 0):.2%} |
| 盈亏比 | {m.get('profit_factor', 0):.2f} |

---
报告由 AUTrade V3.0 自动生成
"""
        return report
    
    def get_trades_df(self) -> pd.DataFrame:
        """获取交易记录 DataFrame"""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)
