# 沪金期货 AI 智能策略系统 V3.0

基于多因子驱动的沪金期货中长线做多交易系统。

## 项目结构

```
AUTrade/
├── config/              # 配置文件
│   ├── config.yml       # 主配置
│   └── logging.yml      # 日志配置
├── data/                # 数据目录
│   ├── raw/             # 原始数据
│   ├── cache/           # Parquet 缓存
│   ├── processed/       # 处理后数据
│   ├── models/          # 模型文件
│   └── monitor/         # 监控数据
├── src/                 # 源代码
│   ├── data/            # 数据模块
│   ├── features/        # 因子模块
│   ├── models/          # 模型模块
│   ├── strategy/        # 策略模块
│   ├── backtest/        # 回测模块
│   └── utils/           # 工具模块
├── reports/             # 报告输出
├── tests/               # 测试用例
├── main.py              # 主入口
└── requirements.txt     # 依赖
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 TuShare Token

编辑 `config/config.yml`，设置你的 TuShare Token：

```yaml
data_sources:
  tushare:
    token: "YOUR_TUSHARE_TOKEN"
```

### 3. 运行

```bash
# 完整流程（训练 + 回测 + 预测）
python main.py --mode full

# 仅训练
python main.py --mode train

# 仅回测
python main.py --mode backtest

# 今日预测
python main.py --mode predict
```

## 核心功能

### 数据模块
- 多数据源支持（TuShare/AkShare/YFinance）
- Parquet 本地缓存
- 自动增量更新

### 因子模块
- 技术因子（MA/EMA/RSI/ADX 等）
- MACD 增强（金叉/背离检测）
- 斐波那契回调（Phase 2）

### 模型模块
- XGBoost/LightGBM/RandomForest
- 时间序列交叉验证
- 特征重要性分析

### 回测模块
- 基于信号的向量化回测
- 滑点/手续费模拟
- 完整绩效报告

## V3.0 新增功能

- ✅ Parquet 数据缓存
- 🔲 模型监控系统（Phase 3）
- 🔲 多基准回测对比（Phase 2）
- 🔲 斐波那契简化因子（Phase 2）

## 开发进度

- [x] Phase 1: 基础框架
- [ ] Phase 2: 增强功能
- [ ] Phase 3: 优化与验证

---

版本: V3.0.0  
更新日期: 2026-01-17
