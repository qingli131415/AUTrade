# 📘《沪金期货 AI 智能策略系统 V3.0》需求说明书

> **版本**: V3.0  
> **更新日期**: 2026-01-17  
> **变更说明**: 基于V2.0优化，简化波浪理论、增加数据缓存、模型监控、回测基准

---

## 一、项目目标

构建一个支持多因子驱动的沪金期货**中长线交易系统**，借助机器学习模型识别**最佳入场时机**，并集成信号生成、策略回测、绩效评估等功能，为个人投资者提供长期稳定的操作参考。

### 核心定位

- **交易方向**: 基于长期宏观判断，**仅做多沪金期货**，不考虑做空
- **策略目标**: 从"预测涨跌"改为"**识别高质量入场机会**"
- **交易频率**: 精准狙击波段底部，年交易次数控制在 5-15 次
- **仓位管理**: 固定 1-2 手，无需复杂仓位算法
- **系统可独立运行**，未来具备与实盘下单系统对接扩展能力

### V3.0 核心优化 ⭐

| 优化项 | V2.0 | V3.0 | 优化理由 |
|--------|------|------|----------|
| 波浪理论 | 完整波浪识别（第几浪） | **仅保留斐波那契回调位** | 降低实现难度，提高可靠性 |
| 数据存储 | 每次API调用 | **Parquet本地缓存** | 减少API调用，提升性能 |
| 模型监控 | 无 | **预测vs实际追踪** | 及时发现模型衰减 |
| 回测评估 | 单一策略 | **多基准对比** | 更客观评估策略价值 |

---

## 二、系统组成与功能模块

### 1. 数据自动获取模块

#### 1.1 沪金主力合约（日线）

- **来源**: TuShare / AkShare / 天勤 / Wind（优先级依次）
- **字段**: 开盘、最高、最低、收盘、成交量、持仓量
- **更新频率**: 每日收盘后自动更新
- **数据范围**: 至少近 5 年历史数据

#### 1.2 宏观金融因子（每日或每周更新）

| 因子名称 | 数据源 | 更新频率 | 用途 |
|---------|--------|---------|------|
| 美元指数 DXY | 财经API | 日线 | 黄金负相关性 |
| 黄金ETF持仓量（SPDR GLD） | SPDR官网/API | 日线 | 市场情绪 |
| CFTC非商业净持仓（COMEX黄金） | CFTC官网 | 周报 | 机构持仓 |
| 美国10Y国债实际利率（TIPS） | FRED/Trading Economics | 日线 | 利率影响 |
| 原油价格（Brent或WTI） | 财经API | 日线 | 通胀预期 |
| 油金比（计算得出） | 计算得出 | 日线 | 商品相关性 |

#### 1.3 数据缓存模块（V3.0 新增 ⭐）

##### 缓存架构设计

```python
class DataCacheManager:
    """
    Parquet 本地缓存管理器
    减少 API 调用，提升数据读取性能
    """
    
    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.cache_dir / "cache_metadata.json"
    
    def get_cache_path(self, data_type: str, symbol: str) -> Path:
        """生成缓存文件路径"""
        return self.cache_dir / f"{data_type}_{symbol}.parquet"
    
    def is_cache_valid(self, data_type: str, symbol: str, max_age_hours: int = 24) -> bool:
        """检查缓存是否有效"""
        cache_path = self.get_cache_path(data_type, symbol)
        if not cache_path.exists():
            return False
        
        metadata = self.load_metadata()
        cache_key = f"{data_type}_{symbol}"
        if cache_key not in metadata:
            return False
        
        last_update = datetime.fromisoformat(metadata[cache_key]['last_update'])
        age_hours = (datetime.now() - last_update).total_seconds() / 3600
        return age_hours < max_age_hours
    
    def save_to_cache(self, df: pd.DataFrame, data_type: str, symbol: str):
        """保存数据到 Parquet 缓存"""
        cache_path = self.get_cache_path(data_type, symbol)
        df.to_parquet(cache_path, engine='pyarrow', compression='snappy')
        
        # 更新元数据
        metadata = self.load_metadata()
        metadata[f"{data_type}_{symbol}"] = {
            'last_update': datetime.now().isoformat(),
            'rows': len(df),
            'columns': list(df.columns)
        }
        self.save_metadata(metadata)
    
    def load_from_cache(self, data_type: str, symbol: str) -> pd.DataFrame:
        """从缓存加载数据"""
        cache_path = self.get_cache_path(data_type, symbol)
        return pd.read_parquet(cache_path)
    
    def get_with_cache(self, data_type: str, symbol: str, 
                       fetch_func: Callable, max_age_hours: int = 24) -> pd.DataFrame:
        """
        智能缓存获取：
        1. 检查缓存是否有效
        2. 有效则从缓存读取
        3. 无效则调用 API 并更新缓存
        """
        if self.is_cache_valid(data_type, symbol, max_age_hours):
            logger.info(f"从缓存加载: {data_type}_{symbol}")
            return self.load_from_cache(data_type, symbol)
        
        logger.info(f"从 API 获取: {data_type}_{symbol}")
        df = fetch_func()
        self.save_to_cache(df, data_type, symbol)
        return df
```

##### 缓存策略配置

```yaml
# config.yml 中的缓存配置
cache:
  enabled: true
  directory: "./data/cache"
  strategies:
    futures_daily:
      max_age_hours: 12      # 交易日内有效
      refresh_after_close: true  # 收盘后强制刷新
    macro_daily:
      max_age_hours: 24      # 日线数据24小时有效
    macro_weekly:
      max_age_hours: 168     # 周频数据7天有效（CFTC等）
  cleanup:
    enabled: true
    max_cache_size_mb: 500   # 最大缓存大小
    retention_days: 90       # 保留最近90天的缓存
```

##### 增量更新机制

```python
def incremental_update(self, data_type: str, symbol: str, 
                       fetch_func: Callable, start_date: str = None):
    """
    增量更新：只获取新数据，与缓存合并
    """
    if self.cache_exists(data_type, symbol):
        cached_df = self.load_from_cache(data_type, symbol)
        last_date = cached_df.index.max()
        
        # 只获取新数据
        new_df = fetch_func(start_date=last_date + timedelta(days=1))
        
        if not new_df.empty:
            merged_df = pd.concat([cached_df, new_df]).drop_duplicates()
            self.save_to_cache(merged_df, data_type, symbol)
            return merged_df
        return cached_df
    else:
        return self.get_with_cache(data_type, symbol, fetch_func)
```

#### 1.4 数据处理规范

- **格式统一**: 所有数据转为 `pandas.DataFrame`，以 `date` 为索引
- **对齐策略**: 自动右对齐，周频数据前向填充（forward fill）
- **缺失处理**: 
  - 价格数据缺失 < 3 日：线性插值
  - 价格数据缺失 ≥ 3 日：停止交易信号，等待数据恢复
  - 宏观数据延迟：使用最近可用值
- **异常检测**: 价格单日波动 > 10% 时触发人工审核

---

### 2. 因子构建模块

#### 2.1 技术因子（基于价格与成交量）

##### 基础动量因子
- 移动平均线：MA_5、MA_20、MA_60
- 指数移动平均线：EMA_12、EMA_26
- 收益率：Return_1D、Return_5D、Return_10D
- 波动率：Volatility_20D（20日滚动标准差）
- 动量：Momentum_10D（10日涨幅）

##### MACD 增强因子套件

```python
MACD_Basic = {
    'MACD': EMA(12) - EMA(26),
    'MACD_Signal': EMA(MACD, 9),
    'MACD_Histogram': MACD - MACD_Signal
}

MACD_Advanced = {
    'MACD_Cross': 金叉(1) / 死叉(-1) / 无变化(0),
    'MACD_Histogram_Slope': MACD柱状图斜率变化,
    'MACD_Divergence': 背离检测（底背离=1, 顶背离=-1, 无=0）,
    'MACD_Strength': MACD_Histogram / 20日价格波动率
}
```

##### 斐波那契回调因子（V3.0 简化版 ⭐）

```python
class FibonacciFeatures:
    """
    简化版斐波那契因子
    放弃复杂的波浪计数，专注于回调位识别
    """
    
    def __init__(self, zigzag_threshold: float = 0.03, min_distance: int = 5):
        self.zigzag_threshold = zigzag_threshold  # 3% 过滤阈值
        self.min_distance = min_distance           # 最小间隔天数
    
    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算斐波那契相关因子
        """
        features = pd.DataFrame(index=df.index)
        
        # 1. 识别转折点（ZigZag）
        pivots = self._identify_pivots(df['close'])
        features['Pivot_High'] = pivots['high']
        features['Pivot_Low'] = pivots['low']
        
        # 2. 计算斐波那契回调位
        fib_levels = self._calculate_fib_levels(pivots)
        
        # 3. 当前价格与回调位的距离（核心因子）
        features['Fib_38.2_Distance'] = (df['close'] - fib_levels['38.2']) / df['close']
        features['Fib_50_Distance'] = (df['close'] - fib_levels['50']) / df['close']
        features['Fib_61.8_Distance'] = (df['close'] - fib_levels['61.8']) / df['close']
        
        # 4. 是否接近关键回调位（二值特征）
        features['Near_Fib_38.2'] = (abs(features['Fib_38.2_Distance']) < 0.02).astype(int)
        features['Near_Fib_50'] = (abs(features['Fib_50_Distance']) < 0.02).astype(int)
        features['Near_Fib_61.8'] = (abs(features['Fib_61.8_Distance']) < 0.02).astype(int)
        
        # 5. 综合回调位得分
        features['Fib_Score'] = (
            features['Near_Fib_38.2'] * 1 +
            features['Near_Fib_50'] * 1.5 +
            features['Near_Fib_61.8'] * 2  # 61.8% 权重更高（黄金分割）
        )
        
        return features
    
    def _identify_pivots(self, prices: pd.Series) -> dict:
        """使用 ZigZag 算法识别高低点"""
        from scipy.signal import find_peaks
        
        # 找高点
        peaks, _ = find_peaks(prices.values, distance=self.min_distance,
                              prominence=prices.std() * 0.5)
        # 找低点
        troughs, _ = find_peaks(-prices.values, distance=self.min_distance,
                                prominence=prices.std() * 0.5)
        
        pivot_high = pd.Series(np.nan, index=prices.index)
        pivot_low = pd.Series(np.nan, index=prices.index)
        
        pivot_high.iloc[peaks] = prices.iloc[peaks]
        pivot_low.iloc[troughs] = prices.iloc[troughs]
        
        # 前向填充最近的高低点
        pivot_high = pivot_high.ffill()
        pivot_low = pivot_low.ffill()
        
        return {'high': pivot_high, 'low': pivot_low}
    
    def _calculate_fib_levels(self, pivots: dict) -> dict:
        """计算斐波那契回调位"""
        high = pivots['high']
        low = pivots['low']
        diff = high - low
        
        return {
            '0': high,
            '23.6': high - 0.236 * diff,
            '38.2': high - 0.382 * diff,
            '50': high - 0.500 * diff,
            '61.8': high - 0.618 * diff,
            '100': low
        }
```

##### 趋势强度因子
- ATR_14：平均真实波幅
- Bollinger_Width：布林带宽度
- ADX：趋势强度指标

##### 成交量因子
- Volume_MA_Ratio：成交量 / 20日均量
- OBV：能量潮指标
- CMF：资金流量指标

#### 2.2 宏观因子处理

```python
Macro_Factors = {
    'DXY_Change_5D': 美元指数 5 日变化率,
    'GLD_ETF_Change_5D': ETF持仓 5 日净增减,
    'CFTC_Net_Change': CFTC非商业净多仓变化,
    'Real_Yield_Change': 实际利率变化（日/周频差分）,
    'Crude_Gold_Ratio': 原油价格 / 黄金价格,
    'DXY_Gold_Correlation_20D': 20日滚动相关性
}
```

#### 2.3 市场微观结构因子

```python
Microstructure_Factors = {
    'Open_Interest_Change_Pct': 持仓量变化率,
    'Basis_Near_Far': 近月合约 - 远月合约价差,
    'Large_Position_Ratio': 大户持仓占比（如可获取）
}
```

#### 2.4 市场状态因子

使用**隐马尔可夫模型（HMM）**或聚类算法识别市场 regime：

```python
Market_Regime = {
    0: '调整/下跌',
    1: '震荡',
    2: '上涨趋势'
}
```

#### 2.5 目标变量定义

```python
target = 1 if (
    max(future_returns[1:20]) > 3% and  # 未来20日内最大收益 > 3%
    max_drawdown_after_entry < 2%       # 入场后最大回撤 < 2%
) else 0
```

---

### 3. 模型训练与预测模块

#### 3.1 模型集成策略

```python
Ensemble_Models = {
    'XGBoost': {'weight': 0.4, 'max_depth': 6, 'learning_rate': 0.05},
    'LightGBM': {'weight': 0.4, 'num_leaves': 31, 'learning_rate': 0.05},
    'RandomForest': {'weight': 0.2, 'n_estimators': 200, 'max_depth': 10}
}

# 投票方式：Soft Voting
final_prob = 0.4 * XGB_prob + 0.4 * LGB_prob + 0.2 * RF_prob
```

#### 3.2 模型训练策略

- **训练方式**: 时间序列滚动窗口（Walk-Forward）
- **训练窗口**: 过去 2 年数据
- **测试窗口**: 未来 3 个月
- **重训练频率**: 每月重新训练一次
- **交叉验证**: 时间序列 K-Fold（K=5）

#### 3.3 模型监控模块（V3.0 新增 ⭐）

##### 监控系统架构

```python
class ModelMonitor:
    """
    模型性能监控器
    追踪预测 vs 实际结果，及时发现模型衰减
    """
    
    def __init__(self, db_path: str = "./data/monitor/predictions.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """初始化 SQLite 数据库"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY,
                    date TEXT NOT NULL,
                    model_version TEXT,
                    predicted_prob REAL,
                    predicted_signal TEXT,
                    entry_score REAL,
                    actual_return_5d REAL,
                    actual_return_10d REAL,
                    actual_return_20d REAL,
                    is_correct INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.execute('''
                CREATE TABLE IF NOT EXISTS model_metrics (
                    id INTEGER PRIMARY KEY,
                    date TEXT NOT NULL,
                    model_version TEXT,
                    metric_name TEXT,
                    metric_value REAL,
                    window_days INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')
    
    def log_prediction(self, date: str, model_version: str, 
                       predicted_prob: float, signal: str, score: float):
        """记录每日预测"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO predictions 
                (date, model_version, predicted_prob, predicted_signal, entry_score)
                VALUES (?, ?, ?, ?, ?)
            ''', (date, model_version, predicted_prob, signal, score))
    
    def update_actuals(self, date: str, actual_returns: dict, is_correct: bool):
        """更新实际收益（在N日后补充）"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                UPDATE predictions 
                SET actual_return_5d = ?,
                    actual_return_10d = ?,
                    actual_return_20d = ?,
                    is_correct = ?
                WHERE date = ?
            ''', (actual_returns.get('5d'), actual_returns.get('10d'),
                  actual_returns.get('20d'), int(is_correct), date))
    
    def calculate_rolling_metrics(self, window_days: int = 30) -> dict:
        """计算滚动窗口性能指标"""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql('''
                SELECT * FROM predictions 
                WHERE actual_return_20d IS NOT NULL
                ORDER BY date DESC
                LIMIT ?
            ''', conn, params=(window_days,))
        
        if df.empty:
            return {}
        
        metrics = {
            'accuracy': df['is_correct'].mean(),
            'avg_predicted_prob': df['predicted_prob'].mean(),
            'signal_count': len(df[df['predicted_signal'] == '强买入']),
            'hit_rate_strong_signals': self._calc_hit_rate(df, '强买入'),
            'avg_return_after_signal': df[df['predicted_signal'] == '强买入']['actual_return_20d'].mean()
        }
        
        return metrics
    
    def detect_model_decay(self, threshold: float = 0.1) -> dict:
        """
        检测模型衰减
        比较近期 vs 历史性能
        """
        recent_metrics = self.calculate_rolling_metrics(window_days=30)
        historical_metrics = self.calculate_rolling_metrics(window_days=90)
        
        decay_detected = False
        decay_details = {}
        
        for metric in ['accuracy', 'hit_rate_strong_signals']:
            if metric in recent_metrics and metric in historical_metrics:
                recent = recent_metrics[metric]
                historical = historical_metrics[metric]
                
                if historical > 0:
                    decay_pct = (historical - recent) / historical
                    decay_details[metric] = {
                        'recent': recent,
                        'historical': historical,
                        'decay_pct': decay_pct
                    }
                    
                    if decay_pct > threshold:
                        decay_detected = True
        
        return {
            'decay_detected': decay_detected,
            'details': decay_details,
            'recommendation': '建议重新训练模型' if decay_detected else '模型性能正常'
        }
    
    def generate_monitoring_report(self) -> str:
        """生成监控报告（Markdown格式）"""
        metrics_30d = self.calculate_rolling_metrics(30)
        metrics_90d = self.calculate_rolling_metrics(90)
        decay_check = self.detect_model_decay()
        
        report = f"""
# 模型监控报告
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## 近30日性能
- 准确率: {metrics_30d.get('accuracy', 'N/A'):.2%}
- 强买入信号次数: {metrics_30d.get('signal_count', 'N/A')}
- 强买入命中率: {metrics_30d.get('hit_rate_strong_signals', 'N/A'):.2%}
- 信号后平均收益: {metrics_30d.get('avg_return_after_signal', 'N/A'):.2%}

## 模型衰减检测
- 是否衰减: {'⚠️ 是' if decay_check['decay_detected'] else '✅ 否'}
- 建议: {decay_check['recommendation']}

## 详细对比
| 指标 | 近30日 | 近90日 | 变化 |
|------|--------|--------|------|
"""
        for metric, detail in decay_check['details'].items():
            report += f"| {metric} | {detail['recent']:.2%} | {detail['historical']:.2%} | {detail['decay_pct']:+.1%} |\n"
        
        return report
```

##### 监控配置

```yaml
# config.yml 中的监控配置
monitoring:
  enabled: true
  database: "./data/monitor/predictions.db"
  metrics:
    - accuracy
    - hit_rate
    - avg_return
    - sharpe_ratio
  alert:
    decay_threshold: 0.10       # 性能下降10%触发警报
    min_samples: 20             # 最少样本数
    check_frequency: "weekly"   # 检查频率
  report:
    auto_generate: true
    output_dir: "./reports/monitoring"
    format: ["markdown", "html"]
```

##### 预警通知

```python
class AlertManager:
    """模型预警管理"""
    
    def check_and_alert(self, monitor: ModelMonitor):
        decay_result = monitor.detect_model_decay()
        
        if decay_result['decay_detected']:
            self.send_alert(
                level='WARNING',
                title='模型性能衰减预警',
                message=f"""
检测到模型性能下降：
{json.dumps(decay_result['details'], indent=2, ensure_ascii=False)}

建议操作：
1. 检查近期市场环境是否发生重大变化
2. 评估是否需要重新训练模型
3. 考虑暂停自动交易信号
                """,
                channels=['log', 'email']  # 可扩展其他通知渠道
            )
```

---

### 4. 策略信号模块

#### 4.1 多因子打分系统

```python
def calculate_entry_score(features, model_prob, market_state):
    """入场信号综合评分（满分 10 分）"""
    score = 0
    
    # 1. 机器学习模型（权重 40%）
    if model_prob > 0.75: score += 4
    elif model_prob > 0.65: score += 3
    elif model_prob > 0.55: score += 2
    elif model_prob > 0.50: score += 1
    
    # 2. MACD 信号（权重 20%）
    if features['MACD_Cross'] == 1: score += 1  # 金叉
    if features['MACD_Divergence'] == 1: score += 1  # 底背离
    
    # 3. 斐波那契因子（权重 20%，V3.0简化版）
    score += min(features['Fib_Score'], 2)  # 最多贡献2分
    
    # 4. 宏观因子（权重 10%）
    if features['DXY_Change_5D'] < -0.5: score += 0.5
    if features['GLD_ETF_Change_5D'] > 0: score += 0.5
    
    # 5. 市场状态（权重 10%）
    if market_state == 2: score += 1  # 上涨趋势
    elif market_state == 0: score -= 1  # 调整期
    
    return score

# 决策规则
if score >= 8: signal = "强买入"
elif score >= 6: signal = "观察"
else: signal = "空仓"
```

#### 4.2 入场/出场条件

**入场条件**（必须同时满足）:
1. 综合评分 ≥ 8 分
2. 当前无持仓
3. 市场状态 ≠ 0（非下跌调整期）
4. 近 5 日无连续假信号

**止盈条件**（满足任一即平仓）:
- 持仓收益 > 8%
- 模型概率跌破 0.3 且盈利 > 3%
- MACD 出现顶背离 且盈利 > 5%

**止损条件**（满足任一即平仓）:
- 持仓亏损 > 3%（硬止损）
- 模型概率跌破 0.2
- 突然进入市场状态 0

---

### 5. 回测与绩效分析模块

#### 5.1 回测引擎

- **框架选择**: VectorBT（高性能向量化回测）
- **回测周期**: 至少 3 年历史数据
- **滑点设置**: 2 个 tick（约 0.1%）
- **手续费**: 双边 0.02%

#### 5.2 多基准回测对比（V3.0 新增 ⭐）

```python
class BenchmarkComparison:
    """
    多基准策略对比
    用于客观评估 AI 策略的附加价值
    """
    
    def __init__(self, price_data: pd.DataFrame, config: dict):
        self.prices = price_data
        self.config = config
        self.benchmarks = {}
    
    def run_all_benchmarks(self) -> dict:
        """运行所有基准策略"""
        results = {}
        
        # 1. AI 策略（主策略）
        results['AI_Strategy'] = self.run_ai_strategy()
        
        # 2. 买入持有基准
        results['Buy_and_Hold'] = self.run_buy_and_hold()
        
        # 3. MA 金叉策略基准
        results['MA_Crossover'] = self.run_ma_crossover()
        
        # 4. （可选）随机入场基准
        results['Random_Entry'] = self.run_random_entry()
        
        return results
    
    def run_buy_and_hold(self) -> dict:
        """
        基准1: 买入持有策略
        期初买入，期末卖出，不做任何操作
        """
        entry_price = self.prices['close'].iloc[0]
        exit_price = self.prices['close'].iloc[-1]
        
        total_return = (exit_price - entry_price) / entry_price
        
        # 计算回撤
        cummax = self.prices['close'].cummax()
        drawdown = (cummax - self.prices['close']) / cummax
        max_drawdown = drawdown.max()
        
        # 年化
        days = len(self.prices)
        annual_return = (1 + total_return) ** (252 / days) - 1
        annual_volatility = self.prices['close'].pct_change().std() * np.sqrt(252)
        sharpe = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        return {
            'strategy_name': '买入持有',
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'trade_count': 1,
            'win_rate': 1.0 if total_return > 0 else 0.0
        }
    
    def run_ma_crossover(self, fast_period: int = 5, slow_period: int = 20) -> dict:
        """
        基准2: MA 金叉/死叉策略
        - 金叉买入：MA5 上穿 MA20
        - 死叉卖出：MA5 下穿 MA20
        """
        df = self.prices.copy()
        df['MA_fast'] = df['close'].rolling(fast_period).mean()
        df['MA_slow'] = df['close'].rolling(slow_period).mean()
        
        # 生成信号
        df['signal'] = 0
        df.loc[df['MA_fast'] > df['MA_slow'], 'signal'] = 1  # 持仓
        df.loc[df['MA_fast'] <= df['MA_slow'], 'signal'] = 0  # 空仓
        
        # 计算收益
        df['daily_return'] = df['close'].pct_change()
        df['strategy_return'] = df['signal'].shift(1) * df['daily_return']
        
        # 统计交易次数
        df['position_change'] = df['signal'].diff().abs()
        trade_count = df['position_change'].sum() / 2  # 买卖各算一次
        
        # 计算绩效
        cumulative_return = (1 + df['strategy_return']).cumprod()
        total_return = cumulative_return.iloc[-1] - 1
        
        days = len(df)
        annual_return = (1 + total_return) ** (252 / days) - 1
        annual_volatility = df['strategy_return'].std() * np.sqrt(252)
        sharpe = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 计算回撤
        cummax = cumulative_return.cummax()
        drawdown = (cummax - cumulative_return) / cummax
        max_drawdown = drawdown.max()
        
        # 胜率
        winning_trades = (df[df['position_change'] == 1]['strategy_return'] > 0).sum()
        total_trades = trade_count if trade_count > 0 else 1
        win_rate = winning_trades / total_trades
        
        return {
            'strategy_name': f'MA金叉({fast_period}/{slow_period})',
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'trade_count': int(trade_count),
            'win_rate': win_rate
        }
    
    def run_random_entry(self, n_simulations: int = 100) -> dict:
        """
        基准3: 随机入场策略
        模拟随机时点入场，评估AI策略是否优于随机
        """
        random_returns = []
        
        for _ in range(n_simulations):
            # 随机选择 5-15 个入场点（与AI策略年交易次数一致）
            n_trades = np.random.randint(5, 16)
            entry_days = np.random.choice(len(self.prices) - 20, n_trades, replace=False)
            
            trade_returns = []
            for entry_day in entry_days:
                entry_price = self.prices['close'].iloc[entry_day]
                # 持有 10-30 天
                hold_days = np.random.randint(10, 31)
                exit_day = min(entry_day + hold_days, len(self.prices) - 1)
                exit_price = self.prices['close'].iloc[exit_day]
                trade_returns.append((exit_price - entry_price) / entry_price)
            
            random_returns.append(np.mean(trade_returns))
        
        avg_return = np.mean(random_returns)
        std_return = np.std(random_returns)
        
        return {
            'strategy_name': '随机入场（100次模拟平均）',
            'total_return': avg_return,
            'return_std': std_return,
            'percentile_5': np.percentile(random_returns, 5),
            'percentile_95': np.percentile(random_returns, 95),
            'trade_count': '5-15/年',
            'win_rate': 'N/A'
        }
    
    def generate_comparison_report(self, results: dict) -> str:
        """生成对比报告"""
        report = """
# 策略基准对比报告

## 绩效对比表

| 策略 | 累计收益 | 年化收益 | 最大回撤 | 夏普比率 | 交易次数 | 胜率 |
|------|---------|---------|---------|---------|---------|------|
"""
        for name, metrics in results.items():
            report += f"| {metrics['strategy_name']} | {metrics['total_return']:.2%} | "
            report += f"{metrics.get('annual_return', 'N/A'):.2%} | "
            report += f"{metrics.get('max_drawdown', 'N/A'):.2%} | "
            report += f"{metrics.get('sharpe_ratio', 'N/A'):.2f} | "
            report += f"{metrics.get('trade_count', 'N/A')} | "
            report += f"{metrics.get('win_rate', 'N/A'):.1%} |\n"
        
        # AI策略 vs 基准的超额收益
        if 'AI_Strategy' in results and 'Buy_and_Hold' in results:
            excess_return = results['AI_Strategy']['total_return'] - results['Buy_and_Hold']['total_return']
            report += f"\n## AI策略附加价值\n"
            report += f"- 相对买入持有超额收益: {excess_return:+.2%}\n"
        
        if 'AI_Strategy' in results and 'MA_Crossover' in results:
            excess_return = results['AI_Strategy']['total_return'] - results['MA_Crossover']['total_return']
            report += f"- 相对MA金叉超额收益: {excess_return:+.2%}\n"
        
        return report
    
    def plot_comparison(self, results: dict, output_path: str = None):
        """可视化对比"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 累计收益对比
        ax1 = axes[0, 0]
        strategies = [r['strategy_name'] for r in results.values()]
        returns = [r['total_return'] for r in results.values()]
        ax1.bar(strategies, returns, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'])
        ax1.set_title('累计收益对比')
        ax1.set_ylabel('收益率')
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        
        # 2. 夏普比率对比
        ax2 = axes[0, 1]
        sharpes = [r.get('sharpe_ratio', 0) for r in results.values()]
        ax2.bar(strategies, sharpes, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'])
        ax2.set_title('夏普比率对比')
        ax2.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='目标线(1.0)')
        
        # 3. 最大回撤对比
        ax3 = axes[1, 0]
        drawdowns = [r.get('max_drawdown', 0) for r in results.values()]
        ax3.bar(strategies, drawdowns, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'])
        ax3.set_title('最大回撤对比')
        ax3.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='风险线(20%)')
        
        # 4. 风险收益散点图
        ax4 = axes[1, 1]
        for name, r in results.items():
            if 'annual_return' in r and 'max_drawdown' in r:
                ax4.scatter(r['max_drawdown'], r['annual_return'], s=100, label=r['strategy_name'])
        ax4.set_xlabel('最大回撤')
        ax4.set_ylabel('年化收益')
        ax4.set_title('风险收益分布')
        ax4.legend()
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150)
        
        return fig
```

##### 回测配置

```yaml
# config.yml 中的回测配置
backtest:
  initial_capital: 100000
  commission: 0.0002
  slippage: 0.001
  output_dir: "./reports"
  
  # V3.0 新增：基准对比配置
  benchmarks:
    buy_and_hold:
      enabled: true
    ma_crossover:
      enabled: true
      fast_period: 5
      slow_period: 20
    random_entry:
      enabled: true
      simulations: 100
```

#### 5.3 绩效指标

| 指标类别 | 具体指标 | 目标值 |
|---------|---------|--------|
| **收益指标** | 年化收益率 | > 15% |
| | 相对买入持有超额收益 | > 5%（V3.0新增） |
| **风险指标** | 年化波动率 | < 25% |
| | 最大回撤 | < 20% |
| **风险调整收益** | 夏普比率 | > 1.0 |
| | 卡玛比率 | > 0.8 |
| **交易统计** | 胜率 | > 60% |
| | 盈亏比 | > 1.5 |
| | 年交易次数 | 5-15 次 |

---

### 6. 模块接口标准

```python
# 标准数据接口
class DataManager:
    def get_futures_data(start_date, end_date) -> pd.DataFrame
    def get_macro_factors(start_date, end_date) -> pd.DataFrame
    def align_data(*dataframes) -> pd.DataFrame

class DataCacheManager:  # V3.0 新增
    def get_with_cache(data_type, symbol, fetch_func) -> pd.DataFrame
    def incremental_update(data_type, symbol, fetch_func) -> pd.DataFrame
    
class FeatureEngine:
    def build_technical_features(df) -> pd.DataFrame
    def build_macd_features(df) -> pd.DataFrame
    def build_fibonacci_features(df) -> pd.DataFrame  # V3.0 简化
    def build_macro_features(df) -> pd.DataFrame
    def build_market_regime(df) -> pd.DataFrame
    
class MLModel:
    def train_ensemble(X, y) -> dict
    def predict_proba(X) -> np.array
    def get_feature_importance() -> pd.Series
    
class ModelMonitor:  # V3.0 新增
    def log_prediction(date, prob, signal) -> None
    def update_actuals(date, returns) -> None
    def detect_model_decay() -> dict
    def generate_report() -> str
    
class SignalGenerator:
    def calculate_score(features, model_prob, regime) -> float
    def generate_signal(score) -> str
    
class BacktestEngine:
    def run(signals, prices, costs) -> dict
    def run_benchmarks() -> dict  # V3.0 新增
    def compare_strategies() -> dict  # V3.0 新增
    def plot_results()
    def export_report(output_path)
```

---

## 三、开发路线图

### Phase 1: 基础框架（2-3 周）
- [ ] 搭建项目结构
- [ ] 数据获取模块 + Parquet缓存（V3.0）
- [ ] 基础技术因子 + MACD 因子
- [ ] 单一 XGBoost 模型训练
- [ ] 简单回测验证

### Phase 2: 增强功能（2-3 周）
- [ ] 斐波那契回调因子（V3.0简化版）
- [ ] 市场状态识别（HMM）
- [ ] 模型集成（XGB + LGB + RF）
- [ ] 多因子打分系统
- [ ] 基准策略对比（V3.0）

### Phase 3: 优化与验证（2 周）
- [ ] 宏观因子整合
- [ ] 模型监控系统（V3.0）
- [ ] 超参数调优
- [ ] 3 年历史数据回测
- [ ] 生成完整回测报告

### Phase 4: 实盘准备（持续）
- [ ] 纸上交易 1 个月
- [ ] 小资金测试（0.1 手）
- [ ] 模型监控与预警
- [ ] 逐步放大到 1-2 手

---

## 四、项目结构

```
AUTrade/
├── config/
│   ├── config.yml              # 主配置文件
│   └── logging.yml             # 日志配置
├── data/
│   ├── raw/                    # 原始数据
│   ├── cache/                  # Parquet缓存（V3.0新增）
│   ├── processed/              # 处理后数据
│   ├── models/                 # 保存的模型
│   └── monitor/                # 监控数据库（V3.0新增）
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── data_processor.py
│   │   └── cache_manager.py    # 缓存管理（V3.0新增）
│   ├── features/
│   │   ├── technical.py
│   │   ├── macd.py
│   │   ├── fibonacci.py        # 简化版斐波那契（V3.0）
│   │   ├── macro.py
│   │   └── market_regime.py
│   ├── models/
│   │   ├── ensemble.py
│   │   ├── trainer.py
│   │   ├── predictor.py
│   │   ├── evaluator.py
│   │   └── monitor.py          # 模型监控（V3.0新增）
│   ├── strategy/
│   │   ├── signal_generator.py
│   │   └── risk_manager.py
│   ├── backtest/
│   │   ├── engine.py
│   │   ├── benchmarks.py       # 基准策略（V3.0新增）
│   │   ├── metrics.py
│   │   └── visualizer.py
│   └── utils/
│       ├── logger.py
│       └── helpers.py
├── reports/
│   ├── backtest/               # 回测报告
│   └── monitoring/             # 监控报告（V3.0新增）
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

---

## 五、技术栈

```yaml
编程语言: Python 3.9+

数据处理:
  - pandas: 数据清洗与因子计算
  - numpy: 数值计算
  - pyarrow: Parquet缓存（V3.0新增）

数据获取:
  - tushare / akshare: 国内期货数据
  - yfinance: 国际金融数据

机器学习:
  - xgboost / lightgbm: 主力模型
  - scikit-learn: 数据预处理
  - hmmlearn: 市场状态识别

回测:
  - vectorbt: 向量化高性能回测

可视化:
  - matplotlib / plotly / seaborn

监控存储:
  - sqlite3: 预测记录数据库（V3.0新增）

配置管理:
  - pyyaml: 配置文件解析
```

---

## 六、成功标准

### 回测阶段（3 年历史数据）
- ✅ 年化收益 > 15%
- ✅ 最大回撤 < 20%
- ✅ 夏普比率 > 1.0
- ✅ 胜率 > 60%
- ✅ 相对买入持有超额收益 > 5%（V3.0新增）
- ✅ 相对MA金叉策略超额收益 > 3%（V3.0新增）

### 纸上交易阶段（1 个月）
- ✅ 信号准确率 > 55%
- ✅ 无重大系统故障
- ✅ 数据获取稳定性 > 95%
- ✅ 模型监控系统正常运行（V3.0新增）

---

**文档版本**: V3.0  
**编制日期**: 2026-01-17  
**状态**: 待审核
