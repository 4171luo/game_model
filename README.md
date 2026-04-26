  # SLG+RPG 新用户 D7 流失预警

本项目用于构建“赛季制 SLG + 大地图 + RPG 养成”游戏的新用户流失预警模型。当前目标是使用注册后前 72 小时的行为，预测用户是否会在 D7 流失，并输出可用于运营召回/补偿的风险原因标签。

## 当前模型状态

现在跑的是 **两个基模型 + 一个融合器**：

- `LightGBM`：基于用户级业务聚合特征，例如活跃、主线推进、大地图行为、养成、战斗、联盟、付费等。
- `LSTM-Transformer`：基于用户 0-72 小时事件序列，学习行为顺序和事件间隔。
- `Ensemble`：不是第三个独立模型，而是验证集上的加权融合器，用来合并 `lgbm_score` 和 `sequence_score`。

当前融合权重：

```text
lgbm_weight = 0.9
sequence_weight = 0.1
```

也就是说，当前最终 `churn_probability` 主要来自 LightGBM，同时引入了 LSTM-Transformer 的序列分数。

## 当前环境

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

因此当前项目可以使用 GPU 训练和推理 LSTM-Transformer。

## 快速开始

```powershell
python -m src.data_simulator --config configs/default.yaml
python -m src.validate_data --config configs/default.yaml
python -m src.train_lgbm --config configs/default.yaml
python -m src.train_sequence --config configs/default.yaml
python -m src.train_ensemble --config configs/default.yaml
python -m src.predict --config configs/default.yaml --input data/processed/users.csv --events data/processed/events.csv --output reports/predictions.csv
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

如果只想重新跑训练，不想重新生成模拟数据，可以从 `validate_data` 开始执行。

## 数据口径

- 观察窗口：注册后前 72 小时。
- 标签：D7 流失，`label = 1` 表示注册后第 7 天未回流，`label = 0` 表示 D7 留存。
- 当前数据：由 `src.data_simulator` 生成的业务模拟数据。
- 真实上线：需要替换为真实埋点和真实 D7 回流标签。

## 数据文件

`data/processed/users.csv`：用户级宽表，一行一个用户，用于 LightGBM。

必须包含：

- `user_id`
- `label`
- `src/schema.py` 中的 `BUSINESS_FEATURES`

`data/processed/events.csv`：行为事件表，一行一个事件，用于 LSTM-Transformer。

必须包含：

- `user_id`
- `event_time_hours`
- `event_type`
- `delta_hours`
- `level_value`
- `power_delta`
- `resource_delta`
- `pay_amount`
- `stage_no`
- `battle_loss_ratio`
- `failure_count`

所有训练特征必须只来自注册后前 72 小时，不能使用 D7 之后的信息。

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

- `user_id`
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

