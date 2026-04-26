# 项目架构和流程

## 总览

项目面向“赛季制 SLG + 大地图 + RPG 养成”的新用户 D7 流失预警。整体链路是：

```text
数据准备 -> 数据校验 -> LightGBM训练 -> LSTM-Transformer训练 -> 融合器训练 -> 批量/API预测
```

模型结构是两个基模型加一个融合器：

- `LightGBM`：学习用户级业务聚合特征。
- `LSTM-Transformer`：学习用户行为事件序列。
- `Ensemble`：Logistic Regression 二层融合两个基模型的分数，不作为第三个独立模型。

## src 分层

```text
src/
  common/
    config.py      读取配置、创建输出目录
    schema.py      中文字段、事件类型、字段别名映射
    metrics.py     AUC、PR-AUC、Top10%召回、Top10%提升
    splits.py      训练/验证/测试集切分

  data/
    simulator.py   生成模拟用户宽表和事件序列
    validation.py  字段别名转换、数据完整性校验、泄漏检查

  models/
    sequence.py    事件序列向量器和 LSTM-Transformer 结构

  training/
    train_lgbm.py      训练 LightGBM 表格模型
    train_sequence.py  训练 LSTM-Transformer 序列模型
    train_ensemble.py  训练 Logistic Regression 二层融合器，并保存线性 fallback

  inference/
    predict.py     批量预测、融合分数、输出预测结果
    reasons.py     风险等级和运营原因标签
```

根目录下仍保留旧入口 wrapper，例如 `src/train_lgbm.py`、`src/predict.py`，用于兼容原来的命令。

## 数据流

1. `data.simulator` 生成两张中文字段数据表：
   - `users.csv`：用户级宽表，供 LightGBM 使用。
   - `events.csv`：事件序列表，供 LSTM-Transformer 使用。
2. `data.validation` 统一处理中文字段和旧英文别名，并检查：
   - 必需字段是否存在。
   - 标签是否只包含 0/1。
   - 事件是否超过注册后 72 小时观察窗口。
3. `training.train_lgbm` 训练表格模型，保存模型和特征重要性。
4. `training.train_sequence` 训练 LSTM-Transformer，CUDA 可用时自动使用 GPU。
5. `training.train_ensemble` 在验证集上训练 Logistic Regression 二层融合器，同时保留按 `recall_at_top10（Top10%召回率）` 搜索出的线性 fallback。
6. `inference.predict` 输出最终预测结果。

## 特征设计

LightGBM 使用中文业务字段，覆盖：

- 活跃节奏：登录天数、会话次数、在线时长、最后活跃间隔。
- 新手推进：教程完成率、主线章节、赛季任务进度、功能解锁数量。
- 大地图行为：采集、行军、侦查、迁城、占地、打野、体力消耗。
- 养成成长：主城等级、建筑升级、英雄等级、战力增长、装备/技能强化。
- 战斗体验：PVE 胜率、连续失败、卡关时长、战损率。
- 社交联盟：是否加入联盟、联盟帮助、联盟任务、联盟聊天。
- 付费商业化：首充、付费金额、购买次数、礼包曝光、看过未买。

LSTM-Transformer 使用 0-72 小时事件序列，事件类型包括登录、教程完成、章节推进、进入大地图、采集、行军、战斗胜负、加入联盟、礼包曝光、充值和退出等。

## 命令

推荐新入口：

```powershell
python -m src.data.simulator --config configs/default.yaml
python -m src.data.validation --config configs/default.yaml
python -m src.training.train_lgbm --config configs/default.yaml
python -m src.training.train_sequence --config configs/default.yaml
python -m src.training.train_ensemble --config configs/default.yaml
python -m src.inference.predict --config configs/default.yaml --input data/processed/users.csv --events data/processed/events.csv --output reports/predictions.csv
```

兼容旧入口：

```powershell
python -m src.data_simulator --config configs/default.yaml
python -m src.validate_data --config configs/default.yaml
python -m src.train_lgbm --config configs/default.yaml
python -m src.train_sequence --config configs/default.yaml
python -m src.train_ensemble --config configs/default.yaml
python -m src.predict --config configs/default.yaml --input data/processed/users.csv --events data/processed/events.csv --output reports/predictions.csv
```

API 启动：

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## 真实数据接入

真实数据可以直接使用中文字段。若使用旧英文表头，系统会通过 `schema.py` 中的别名映射自动转换。

`users.csv` 必须包含：

- `用户ID`
- `是否D7流失`
- `src.common.schema.BUSINESS_FEATURES` 中定义的业务字段

`events.csv` 必须包含：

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

所有输入特征必须只来自注册后前 72 小时，不能使用 D7 之后的信息。

## 当前验证状态

- LightGBM 已使用真实 `lightgbm` 包训练。
- LSTM-Transformer 已使用 CUDA 版 PyTorch 在 GPU 上训练。
- 当前模拟训练规模为 50000 用户、2249736 条事件，训练/验证/测试切分为 30000/10000/10000。
- 融合器已切换为 Logistic Regression 二层融合器，当前系数为 `intercept = -2.2711`、`lgbm_score = 3.1763`、`sequence_score = 1.4051`。
- 线性 fallback 当前权重为 `lgbm_weight = 0.4`、`sequence_weight = 0.6`。
- 5 万用户批量预测已改为分批序列推理，避免 RTX 3050 4GB 显存一次性 OOM。
- 指标字段已使用“英文指标名（中文解释）”格式。
- 数据集字段已使用中文表头。
