# 📘《沪金期货 AI 智能策略系统 V2.0》需求说明书（优化版）

> **版本**: V2.0  
> **更新日期**: 2026-01-17  
> **变更说明**: 基于V1.0优化，增加MACD、波浪理论、市场状态识别、模型集成等高级功能

---

## 一、项目目标

构建一个支持多因子驱动的沪金期货**中长线交易系统**，借助机器学习模型识别**最佳入场时机**，并集成信号生成、策略回测、绩效评估等功能，为个人投资者提供长期稳定的操作参考。

### 核心定位调整

- **交易方向**: 基于长期宏观判断，**仅做多沪金期货**，不考虑做空
- **策略目标**: 从"预测涨跌"改为"**识别高质量入场机会**"
- **交易频率**: 精准狙击波段底部，年交易次数控制在 5-15 次
- **仓位管理**: 固定 1-2 手，无需复杂仓位算法
- **系统可独立运行**，未来具备与实盘下单系统对接扩展能力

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
| **油金比**（新增） | 计算得出 | 日线 | 商品相关性 |

#### 1.3 数据处理规范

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

##### **MACD 增强因子套件**（新增 ⭐）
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

**背离检测逻辑**:
- **底背离（看多信号）**: 价格创新低，但 MACD 未创新低
- **顶背离（减仓信号）**: 价格创新高，但 MACD 未创新高

##### **波浪理论量化因子**（新增 ⭐）
```python
Elliott_Wave_Factors = {
    # 1. 转折点识别（ZigZag算法）
    'Pivot_High': 最近高点价格,
    'Pivot_Low': 最近低点价格,
    'Pivot_Distance': 当前价格距离最近转折点的距离,
    
    # 2. 斐波那契回调位
    'Fib_38.2_Distance': (当前价 - 38.2%回调位) / 当前价,
    'Fib_50_Distance': (当前价 - 50%回调位) / 当前价,
    'Fib_61.8_Distance': (当前价 - 61.8%回调位) / 当前价,
    
    # 3. 波浪形态（简化版）
    'Wave_Position': 当前可能处于第几浪（1/2/3/4/5/A/B/C/0=不确定）,
    'Wave_Completion_Pct': 当前浪的完成度（0-1）,
    'Wave_Pattern_Quality': 波浪形态质量评分（0-1）
}
```

**ZigZag 参数**:
- 价格变化阈值：3%（过滤小幅波动）
- 最小距离：5 个交易日

**波浪识别策略**:
- **第 1 浪**: 调整后首次明显上涨（幅度 > 5%）
- **第 3 浪**: 突破前高，且成交量放大
- **第 5 浪**: 涨幅递减，可能形成背离
- **简化处理**: 初期只关注 1/3 浪识别，不追求完美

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
    'Crude_Gold_Ratio': 原油价格 / 黄金价格,  # 新增
    'DXY_Gold_Correlation_20D': 20日滚动相关性  # 新增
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

#### 2.4 **市场状态因子**（新增 ⭐）

使用**隐马尔可夫模型（HMM）**或聚类算法识别市场 regime：

```python
Market_Regime = {
    0: '调整/下跌',
    1: '震荡',
    2: '上涨趋势'
}

# 用于模型训练和信号过滤
# 例如：只在状态 1、2 时发出买入信号
```

#### 2.5 目标变量定义（重新设计）

```python
# V1.0 原设计（废弃）
target_v1 = 1 if future_5d_return > 0 else 0

# V2.0 优化设计（采用）
target_v2 = 1 if (
    max(future_returns[1:20]) > 3% and  # 未来20日内最大收益 > 3%
    max_drawdown_after_entry < 2%       # 入场后最大回撤 < 2%
) else 0
```

**设计理念**:
- **关注收益质量**：不仅要涨，还要涨得够、跌得少
- **适应中长线**：20 日观察窗口匹配持仓周期
- **降低假信号**：过滤短期波动后立即回撤的情况

**可选扩展**（Phase 2）:
```python
# 多分类目标
target_multiclass = {
    2: '强入场点'（预期收益 > 5%, 回撤 < 2%）,
    1: '一般入场点'（预期收益 2-5%, 回撤 < 3%）,
    0: '观望'
}
```

---

### 3. 模型训练与预测模块

#### 3.1 **模型集成策略**（新增 ⭐）

采用多模型投票机制，提高稳健性：

```python
Ensemble_Models = {
    'XGBoost': {
        'weight': 0.4,
        'params': {
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 200,
            'subsample': 0.8
        }
    },
    'LightGBM': {
        'weight': 0.4,
        'params': {
            'num_leaves': 31,
            'learning_rate': 0.05,
            'n_estimators': 200
        }
    },
    'RandomForest': {
        'weight': 0.2,
        'params': {
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 20
        }
    }
}

# 投票方式：Soft Voting（概率投票）
final_prob = 0.4 * XGB_prob + 0.4 * LGB_prob + 0.2 * RF_prob
```

#### 3.2 模型训练策略

- **训练方式**: 时间序列滚动窗口（Walk-Forward）
- **训练窗口**: 过去 2 年数据
- **测试窗口**: 未来 3 个月
- **重训练频率**: 每月重新训练一次
- **交叉验证**: 时间序列 K-Fold（K=5），严格避免未来数据泄露

#### 3.3 特征工程

```python
Feature_Engineering = {
    # 1. 特征标准化
    'normalization': 'RobustScaler',  # 对异常值不敏感
    
    # 2. 特征选择
    'feature_selection': {
        'method': 'Feature Importance + IC筛选',
        'threshold': 'Top 30 因子'
    },
    
    # 3. 特征交叉（可选）
    'interaction': [
        'MACD × Market_Regime',
        'Fib_Distance × Volatility',
        'DXY_Change × GLD_Change'
    ]
}
```

#### 3.4 模型评估指标

| 指标类型 | 具体指标 | 目标值 |
|---------|---------|--------|
| 分类性能 | Accuracy | > 60% |
| | F1-score | > 0.60 |
| | AUC | > 0.65 |
| | Recall（召回率） | > 65%（不错过好机会） |
| 特征分析 | Feature Importance | Top 10 因子贡献度 |
| 稳健性 | 测试集 vs 训练集性能差 | < 10% |

#### 3.5 特征重要性分析

- 每次训练后输出各因子重要性排序
- 识别最关键的驱动因子（如 MACD、宏观因子等）
- 定期剔除无效因子（重要性 < 阈值）

---

### 4. 策略信号模块

#### 4.1 **多因子打分系统**（新增 ⭐）

替代简单的 0/1 信号，采用综合打分机制：

```python
def calculate_entry_score(features, model_prob, market_state):
    """
    入场信号综合评分（满分 10 分）
    """
    score = 0
    
    # 1. 机器学习模型（权重 40%）
    if model_prob > 0.75:
        score += 4
    elif model_prob > 0.65:
        score += 3
    elif model_prob > 0.55:
        score += 2
    elif model_prob > 0.50:
        score += 1
    
    # 2. MACD 信号（权重 20%）
    if features['MACD_Cross'] == 1:  # 金叉
        score += 1
    if features['MACD_Divergence'] == 1:  # 底背离
        score += 1
    
    # 3. 波浪理论（权重 20%）
    if features['Wave_Position'] in [1, 3]:  # 第1或第3浪
        score += 1
    if 0.05 < features['Fib_61.8_Distance'] < 0.15:  # 接近61.8%回调
        score += 1
    
    # 4. 宏观因子（权重 10%）
    if features['DXY_Change_5D'] < -0.5:  # 美元走弱
        score += 0.5
    if features['GLD_ETF_Change_5D'] > 0:  # ETF持仓增加
        score += 0.5
    
    # 5. 市场状态（权重 10%）
    if market_state == 2:  # 上涨趋势
        score += 1
    elif market_state == 0:  # 调整期
        score -= 1
    
    return score

# 决策规则
if score >= 8:
    signal = "强买入"  # 立即建仓
elif score >= 6:
    signal = "观察"    # 下一个确认信号可建仓
else:
    signal = "空仓"    # 继续等待
```

#### 4.2 入场条件

**必须同时满足**:
1. 综合评分 ≥ 8 分
2. 当前无持仓
3. 市场状态 ≠ 0（非下跌调整期）
4. 近 5 日无连续假信号（避免追高）

#### 4.3 平仓（减仓）条件

##### 止盈条件（满足任一即平仓）
- 持仓收益 > 8%
- 模型概率跌破 0.3 且盈利 > 3%
- MACD 出现顶背离 且盈利 > 5%

##### 止损条件（满足任一即平仓）
- 持仓亏损 > 3%（硬止损）
- 模型概率跌破 0.2（信号彻底转弱）
- 突然进入市场状态 0（转为下跌）

##### 时间止损
- 持仓超过 30 日 且盈利 < 2%：平仓观望

#### 4.4 仓位管理（简化版）

```python
Position_Management = {
    '仓位': '固定 1-2 手',
    '加仓规则': '初始建仓 1 手，信号持续强化可加至 2 手',
    '减仓规则': '触发平仓条件时全部平仓'
}
```

**说明**: 由于个人交易者资金规模固定，不采用复杂的 Kelly 公式或动态仓位。

---

### 5. 回测与绩效分析模块

#### 5.1 回测引擎

- **框架选择**: 
  - Phase 1（快速验证）：Pandas 向量化回测
  - Phase 2（专业版）：Backtrader 或 VectorBT
- **回测周期**: 至少 3 年历史数据
- **滑点设置**: 2 个 tick（约 0.1%）

#### 5.2 交易成本

```python
Trading_Costs = {
    '手续费': 0.0002,  # 双边 0.02%（每手）
    '滑点': 0.001,     # 0.1%
    '保证金': '不考虑（简化）',
    '过夜费': '不考虑（中长线影响小）'
}
```

#### 5.3 绩效指标

| 指标类别 | 具体指标 | 目标值 |
|---------|---------|--------|
| **收益指标** | 年化收益率 | > 15% |
| | 累计收益率 | > 50%（3年） |
| **风险指标** | 年化波动率 | < 25% |
| | 最大回撤 | < 20% |
| **风险调整收益** | 夏普比率 | > 1.0 |
| | 卡玛比率 | > 0.8 |
| **交易统计** | 胜率 | > 60% |
| | 盈亏比 | > 1.5 |
| | 年交易次数 | 5-15 次 |
| | 平均持仓天数 | 10-30 天 |

#### 5.4 可视化输出

```python
Visualization = {
    # 1. 核心图表
    'equity_curve': '策略净值曲线 vs 沪金价格（双坐标）',
    'drawdown_curve': '回撤曲线',
    'position_chart': '持仓状态图（多/空/空仓）',
    
    # 2. 信号分析
    'signal_points': '在价格图上标注买入/卖出点',
    'score_heatmap': '每日综合评分热力图',
    
    # 3. 因子分析
    'factor_importance': '特征重要性柱状图',
    'macd_wave_overlay': 'MACD + 波浪识别叠加图',
    
    # 4. 绩效分析
    'monthly_returns': '月度收益热力图',
    'trade_distribution': '单笔收益分布直方图'
}
```

#### 5.5 回测报告

自动生成 Markdown/PDF 报告，包含：
- 策略概述
- 关键绩效指标
- 所有图表
- 详细交易记录（CSV 导出）
- 风险提示

---

### 6. 模块接口标准

#### 6.1 数据流管理

所有中间数据以 `pandas.DataFrame` 管理，统一索引为 `date`。

```python
# 标准数据接口
class DataManager:
    def get_futures_data(start_date, end_date) -> pd.DataFrame
    def get_macro_factors(start_date, end_date) -> pd.DataFrame
    def align_data(*dataframes) -> pd.DataFrame  # 数据对齐

class FeatureEngine:
    def build_technical_features(df) -> pd.DataFrame
    def build_macd_features(df) -> pd.DataFrame  # 新增
    def build_elliott_wave_features(df) -> pd.DataFrame  # 新增
    def build_macro_features(df) -> pd.DataFrame
    def build_market_regime(df) -> pd.DataFrame  # 新增
    
class MLModel:
    def train_ensemble(X, y) -> dict  # 新增集成模型
    def predict_proba(X) -> np.array
    def get_feature_importance() -> pd.Series
    
class SignalGenerator:
    def calculate_score(features, model_prob, regime) -> float  # 新增
    def generate_signal(score) -> str
    
class BacktestEngine:
    def run(signals, prices, costs) -> dict
    def plot_results()
    def export_report(output_path)
```

#### 6.2 配置文件设计

`config.yml` 示例：

```yaml
# 数据配置
data:
  source: "tushare"  # tushare, akshare, wind
  futures_code: "AU"  # 沪金主力合约
  start_date: "2019-01-01"
  end_date: "2024-12-31"

# 因子配置
features:
  technical:
    - MA_5
    - MA_20
    - MA_60
    - ATR_14
  macd:
    fast_period: 12
    slow_period: 26
    signal_period: 9
    enable_divergence: true
  elliott_wave:
    zigzag_threshold: 0.03  # 3%
    enable_fibonacci: true
  macro:
    - DXY_Change_5D
    - GLD_ETF_Change_5D
    - Real_Yield_Change

# 模型配置
model:
  ensemble:
    xgboost:
      weight: 0.4
      max_depth: 6
      learning_rate: 0.05
    lightgbm:
      weight: 0.4
      num_leaves: 31
    random_forest:
      weight: 0.2
      n_estimators: 200
  retrain_frequency: "monthly"
  min_train_samples: 500

# 信号配置
signal:
  entry_score_threshold: 8
  model_prob_threshold: 0.55
  enable_market_regime_filter: true
  
# 风控配置
risk:
  stop_loss_pct: 0.03  # 3%
  take_profit_pct: 0.08  # 8%
  max_holding_days: 30
  position_size: 1  # 固定1手

# 回测配置
backtest:
  initial_capital: 100000
  commission: 0.0002
  slippage: 0.001
  output_dir: "./reports"
```

#### 6.3 主流程脚本

`main.py` 结构：

```python
# 主流程
def main():
    # 1. 加载配置
    config = load_config("config.yml")
    
    # 2. 数据获取
    data = DataManager().get_all_data(config)
    
    # 3. 因子构建
    features = FeatureEngine().build_all_features(data)
    
    # 4. 市场状态识别
    regime = MarketRegimeDetector().fit_predict(features)
    
    # 5. 模型训练
    model = MLModel().train_ensemble(features, target)
    
    # 6. 信号生成
    signals = SignalGenerator().generate(features, model, regime)
    
    # 7. 回测
    results = BacktestEngine().run(signals, data['price'], config['costs'])
    
    # 8. 输出报告
    BacktestEngine().export_report(results, config['output_dir'])
```

---

## 三、扩展预留（非首期交付，但结构需支持）

### 1. **SHAP 模型解释模块**

```python
# 用途
- 评估每个因子对预测的边际贡献
- 识别 MACD、波浪理论等因子的实际有效性
- 生成因子归因分析图表

# 实现
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)
```

### 2. **ChatGPT 接口集成**

- 自动生成每日策略说明
- 市场环境分析摘要
- 风险提示生成

示例输出：
> "今日综合评分 8.5 分，达到入场条件。主要驱动因素：MACD 金叉 + 接近 61.8% 斐波那契回调位 + 美元指数走弱。建议建仓 1 手，止损设在 3%。"

### 3. **实盘交易接口**

- 对接 CTP 接口
- 自动下单执行（需人工确认）
- 实时持仓监控
- 风控熔断机制

---

## 四、开发路线图

### Phase 1: 基础框架（2-3 周）
- [ ] 搭建项目结构
- [ ] 数据获取模块（TuShare/AkShare）
- [ ] 基础技术因子 + MACD 因子
- [ ] 单一 XGBoost 模型训练
- [ ] 简单回测验证

### Phase 2: 增强功能（2-3 周）
- [ ] 波浪理论量化（ZigZag + 斐波那契）
- [ ] 市场状态识别（HMM）
- [ ] 模型集成（XGB + LGB + RF）
- [ ] 多因子打分系统
- [ ] 完善回测与可视化

### Phase 3: 优化与验证（2 周）
- [ ] 宏观因子整合
- [ ] 超参数调优
- [ ] 3 年历史数据回测
- [ ] 风控逻辑完善
- [ ] 生成完整回测报告

### Phase 4: 实盘准备（持续）
- [ ] 纸上交易 1 个月
- [ ] 小资金测试（0.1 手）
- [ ] 模型监控与预警
- [ ] 逐步放大到 1-2 手

---

## 五、关键风险与应对

### 风险 1: 数据质量问题

**风险**:
- CFTC 数据每周更新，存在延迟
- 宏观数据节假日缺失
- 第三方 API 可能限流或中断

**应对**:
- 准备多个备用数据源
- 实现数据缓存机制
- 缺失数据时使用降级策略（仅用技术因子）

### 风险 2: 模型过拟合

**风险**:
- 因子过多（30+ 因子）可能过拟合
- 波浪理论主观性强，量化可能失效

**应对**:
- 使用严格的时间序列交叉验证
- 定期在 out-of-sample 数据上测试
- 波浪因子初期给予较低权重（10-20%）

### 风险 3: 市场环境变化

**风险**:
- 基于历史数据的模型可能在 regime change 时失效
- 长期看多策略在熊市中受限

**应对**:
- 每月重新训练模型
- 加入市场状态识别，下跌期自动降低交易频率
- 监控模型性能衰减，及时人工介入

### 风险 4: 技术实现难度

**风险**:
- 波浪理论完全量化很困难
- 多系统集成可能出现 bug

**应对**:
- 波浪识别先做简化版本，不追求完美
- 充分的单元测试和回测验证
- 模块化开发，逐步迭代

---

## 六、成功标准

### 回测阶段（3 年历史数据）
- ✅ 年化收益 > 15%
- ✅ 最大回撤 < 20%
- ✅ 夏普比率 > 1.0
- ✅ 胜率 > 60%
- ✅ 年交易次数 5-15 次

### 纸上交易阶段（1 个月）
- ✅ 信号准确率 > 55%
- ✅ 无重大系统故障
- ✅ 数据获取稳定性 > 95%

### 小资金实盘（3 个月）
- ✅ 实际收益 vs 回测偏差 < 30%
- ✅ 无违反风控规则
- ✅ 系统自动化运行正常

---

## 七、技术栈

```yaml
编程语言: Python 3.9+

数据处理:
  - pandas: 数据清洗与因子计算
  - numpy: 数值计算
  - ta-lib: 技术指标库（可选）

数据获取:
  - tushare / akshare: 国内期货数据
  - yfinance: 国际金融数据
  - requests: API 调用

机器学习:
  - xgboost: 主力模型
  - lightgbm: 集成模型
  - scikit-learn: 数据预处理、RandomForest
  - hmmlearn: 市场状态识别（HMM）
  - optuna: 超参数优化（可选）

回测:
  - backtrader: 专业回测框架
  - vectorbt: 向量化高性能回测（推荐）

可视化:
  - matplotlib: 基础图表
  - plotly: 交互式图表
  - seaborn: 统计分析图

配置管理:
  - pyyaml: 配置文件解析
  - python-dotenv: 环境变量管理

扩展功能:
  - shap: 模型解释
  - openai: ChatGPT 集成
```

---

## 八、项目结构

```
AUTrade/
├── config/
│   ├── config.yml              # 主配置文件
│   └── logging.yml             # 日志配置
├── data/
│   ├── raw/                    # 原始数据
│   ├── processed/              # 处理后数据
│   └── models/                 # 保存的模型
├── src/
│   ├── data/
│   │   ├── data_loader.py      # 数据获取
│   │   └── data_processor.py   # 数据预处理
│   ├── features/
│   │   ├── technical.py        # 技术因子
│   │   ├── macd.py             # MACD 因子（新增）
│   │   ├── elliott_wave.py     # 波浪理论（新增）
│   │   ├── macro.py            # 宏观因子
│   │   └── market_regime.py    # 市场状态（新增）
│   ├── models/
│   │   ├── ensemble.py         # 模型集成（新增）
│   │   ├── trainer.py          # 模型训练
│   │   ├── predictor.py        # 预测引擎
│   │   └── evaluator.py        # 模型评估
│   ├── strategy/
│   │   ├── signal_generator.py # 信号生成（多因子打分）
│   │   └── risk_manager.py     # 风控管理
│   ├── backtest/
│   │   ├── engine.py           # 回测引擎
│   │   ├── metrics.py          # 绩效指标
│   │   └── visualizer.py       # 可视化
│   └── utils/
│       ├── logger.py           # 日志工具
│       └── helpers.py          # 辅助函数
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_macd_analysis.ipynb        # 新增
│   ├── 03_elliott_wave_demo.ipynb    # 新增
│   └── 04_model_comparison.ipynb     # 新增
├── tests/
│   └── test_*.py               # 单元测试
├── reports/                    # 回测报告输出
├── main.py                     # 主入口
├── requirements.txt            # 依赖包
└── README.md                   # 项目说明
```

---

## 九、附录

### A. MACD 背离检测算法

```python
from scipy.signal import find_peaks

def detect_macd_divergence(df, lookback=20):
    """
    检测 MACD 背离
    """
    # 找价格高点和低点
    price_peaks, _ = find_peaks(df['close'], distance=5)
    price_troughs, _ = find_peaks(-df['close'], distance=5)
    
    # 找 MACD 高点和低点
    macd_peaks, _ = find_peaks(df['MACD'], distance=5)
    macd_troughs, _ = find_peaks(-df['MACD'], distance=5)
    
    divergence = pd.Series(0, index=df.index)
    
    # 底背离：价格创新低，MACD 未创新低
    for i in range(1, len(price_troughs)):
        if df['close'].iloc[price_troughs[i]] < df['close'].iloc[price_troughs[i-1]]:
            # 找对应的 MACD 低点
            # ... 判断 MACD 是否创新低
            # 如果未创新低，标记为底背离
            divergence.iloc[price_troughs[i]] = 1
    
    # 顶背离类似逻辑
    # ...
    
    return divergence
```

### B. 斐波那契回调位计算

```python
def calculate_fibonacci_levels(high, low):
    """
    计算斐波那契回调位
    """
    diff = high - low
    
    levels = {
        '0%': high,
        '23.6%': high - 0.236 * diff,
        '38.2%': high - 0.382 * diff,
        '50%': high - 0.500 * diff,
        '61.8%': high - 0.618 * diff,
        '100%': low
    }
    
    return levels
```

### C. 参考资料

**量化交易**:
- 《Python 与量化投资》
- 《机器学习与资产定价》
- 《Advances in Financial Machine Learning》

**技术分析**:
- 《艾略特波浪理论》
- 《MACD 指标详解》

**数据源文档**:
- TuShare: https://tushare.pro/
- AkShare: https://akshare.akfamily.xyz/
- CFTC: https://www.cftc.gov/

---

**文档版本**: V2.0  
**编制日期**: 2026-01-17  
**状态**: 待审核
