# SLG+RPG 新用户 D7 流失预警

本项目用于构建“赛季制 SLG + 大地图 + RPG 养成”游戏的新用户 D7 流失预警模型。模型使用注册后前 72 小时的用户行为，预测用户是否会在 D7 流失，并输出风险等级和运营可行动原因标签。

## 当前模型

现在跑的是 **两个基模型 + 一个融合器**，不是三个独立模型。

- `LightGBM`：表格特征基模型，使用用户级业务聚合特征。
- `LSTM-Transformer`：序列基模型，使用 0-72 小时行为事件序列。
- `Ensemble`：加权融合器，不是独立第三模型；它根据验证集效果融合两个基模型分数。

最终概率：

```text
churn_probability = lgbm_weight * lgbm_score + sequence_weight * sequence_score
```

当前融合权重：

```text
lgbm_weight = 0.8
sequence_weight = 0.2
```

## 环境状态

已验证可用：

```text
LightGBM: 4.6.0
PyTorch: 2.5.1+cu121
CUDA in PyTorch: 12.1
GPU available: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
FastAPI: 0.136.1
Uvicorn: 0.46.0
```

LSTM-Transformer 训练和推理会在检测到 CUDA 时自动使用 GPU。

## src 目录结构

`src` 已按职责拆分，旧入口仍保留兼容。

```text
src/
  common/       配置、字段、指标、数据切分等通用能力
  data/         模拟数据生成、字段别名转换、数据校验
  models/       LSTM-Transformer 和序列向量器
  training/     LightGBM、LSTM-Transformer、融合器训练逻辑
  inference/    批量预测、风险等级和原因标签
```

推荐使用新入口：

```powershell
python -m src.data.simulator --config configs/default.yaml
python -m src.data.validation --config configs/default.yaml
python -m src.training.train_lgbm --config configs/default.yaml
python -m src.training.train_sequence --config configs/default.yaml
python -m src.training.train_ensemble --config configs/default.yaml
python -m src.inference.predict --config configs/default.yaml --input data/processed/users.csv --events data/processed/events.csv --output reports/predictions.csv
```

兼容旧入口仍可用：

```powershell
python -m src.data_simulator --config configs/default.yaml
python -m src.validate_data --config configs/default.yaml
python -m src.train_lgbm --config configs/default.yaml
python -m src.train_sequence --config configs/default.yaml
python -m src.train_ensemble --config configs/default.yaml
python -m src.predict --config configs/default.yaml --input data/processed/users.csv --events data/processed/events.csv --output reports/predictions.csv
```

## 数据口径

- 观察窗口：注册后前 72 小时。
- 标签：D7 流失，`是否D7流失 = 1` 表示注册后第 7 天未回流，`是否D7流失 = 0` 表示 D7 留存。
- 当前数据：由 `src.data.simulator` 生成的业务模拟数据。
- 真实上线：需要替换为真实埋点和真实 D7 回流标签。

## 数据字段

数据集字段使用中文表头，便于业务阅读。代码保留英文到中文的字段映射，旧英文表头数据会被自动转换为当前中文字段。

`data/processed/users.csv`：用户级宽表，一行一个用户，用于 LightGBM。

核心字段示例：

- `用户ID`
- `是否D7流失`
- `前3日登录天数`
- `前3日会话次数`
- `距最后活跃小时`
- `首次进入大地图小时`
- `采集次数`
- `行军次数`
- `主城等级`
- `战力增长`
- `资源缺口比例`
- `PVE胜率`
- `是否加入联盟`
- `前3日付费金额`

`data/processed/events.csv`：行为事件表，一行一个事件，用于 LSTM-Transformer。

核心字段示例：

- `用户ID`
- `事件发生小时`
- `事件类型`
- `距上次事件小时`
- `等级数值`
- `战力变化`
- `资源变化`
- `付费金额`
- `关卡编号`
- `战损比例`
- `失败次数`

所有训练特征必须只来自注册后前 72 小时，不能使用 D7 之后的信息。

## 评价指标

报告 JSON 中的评价指标采用“英文指标名（中文解释）”格式：

- `auc（ROC曲线下面积）`
- `pr_auc（PR曲线下面积）`
- `recall_at_top10（Top10%召回率）`
- `lift_at_top10（Top10%提升倍数）`

## 输出文件

- `models/lgbm_model.joblib`：LightGBM 模型。
- `models/sequence_model.pt`：LSTM-Transformer 模型。
- `models/sequence_vectorizer.joblib`：事件序列向量器。
- `models/ensemble.joblib`：融合权重。
- `reports/lgbm_metrics.json`：LightGBM 指标。
- `reports/sequence_metrics.json`：序列模型指标。
- `reports/ensemble_metrics.json`：融合指标。
- `reports/predictions.csv`：最终预测结果。

批量预测输出字段：

- `用户ID`
- `churn_probability`
- `risk_level`
- `lgbm_score`
- `sequence_score`
- `reason_tags`

## API

启动服务：

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

健康检查：

```text
GET /health
```

预测接口：

```text
POST /predict
```

输入支持单用户或批量用户，也可以附带事件序列。无事件序列时，系统会退化为 LightGBM 路径。
