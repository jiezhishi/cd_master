# sem-NCD + LLM Profile + Online Prior 最终流程

## 版本 2.0

本版本只保留最终效果最好的实现。1.0 对应 `master` 的初始版本；2.0 在此基础上加入两轮结构化 LLM 画像、CF 样本隔离和增强统计特征。

当前 2.0 最好结果来自 `xes3g5m`：

```text
run: online_prior_struct_cf_nohist_seq_s42
Test AUC: 0.815994
Accuracy: 0.854952
RMSE: 0.327022
```

### 2.0 尝试记录

以下只记录实际验证过的方案；未提升效果的中间代码和运行产物不纳入版本提交。

| 方案 | Test AUC | 结论 |
| --- | ---: | --- |
| 1.0 原始主线 | 0.803851 | 基线 |
| 两轮结构化 LLM 画像，19 维统计特征 | 0.803779 | 未提升 |
| CF 样本直接更新 online history | 0.803016 | 负面，产生统计污染 |
| CF 样本不更新 online history，19 维特征 | 0.804320 | 略有提升 |
| 增加显式 user structured 数值画像分支 | 0.802350 | 未提升，未保留 |
| 增加 GRU 历史序列分支 | 0.814703 | 略低于最终版本 |
| 增加 pairwise ranking loss | 0.815950 | 略低于最终版本 |
| 24 维轻量时序统计特征，无 GRU | **0.815994** | 2.0 最终版本 |

最终版本的关键设置：

- 两轮结构化 LLM profile，使用 `user_emb_struct_pass2.pkl` 和 `item_emb_struct_pass2.pkl`。
- 统计特征为原始 19 维，加上近 5/20/50 次正确率、最近得分、连续作答情况，共 24 维。
- teacher-filtered CF 样本保留在训练损失中，但不更新 online history。
- 使用语义残差和 online prior；不启用 GRU，不启用 ranking loss。
- `cf_weight_scale=1.2`、`aux_prior_weight=0.2`、`epoch=6`、`lr=5e-4`、`batch_size=512`、`seed=42`。

后续实验应从 2.0 分支开始，不要直接修改 2.0 基准。

## 0. 数据目录要求

本仓库从已经预处理好的认知诊断 CSV 开始，不包含原始平台数据到 `train.csv/valid.csv/test.csv/item.csv/info.json` 的预处理脚本。

每个数据集目录需要至少包含：

```text
data/<dataset>/
  info.json
  item.csv
  train.csv
  valid.csv
  test.csv
```

其中：

- `train.csv/valid.csv/test.csv` 至少包含 `user_id,item_id,score`，如果有 `timestamp` 会自动用于时序统计。
- `item.csv` 至少包含 `item_id,knowledge_code`，如果有 `content,option,answer,typetext`，LLM 题目画像会更完整。
- `info.json` 需要包含 `student_cnt` 和 `problem_cnt`。

后续流程会生成这些中间文件：

```text
user_prompts.jsonl
item_prompts.jsonl
user_profiles.jsonl
item_profiles.jsonl
user_emb.pkl
item_emb.pkl
cf_candidates.csv
cf_candidates_pred.csv
cf_negative_filtered.csv
train_cf_filtered.csv
```

## 1. 环境准备

训练默认使用你的 conda 环境：

```bash
conda run -n ollama-py310 python --version
```

LLM 画像和 embedding 需要本地 Ollama 服务。先启动 Ollama：

```bash
ollama serve
```

确认模型存在，缺的话先拉取：

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:4b
```

下面所有命令都可以用变量切换数据集。默认示例用 `xes3g5m`：

```bash
DATASET=xes3g5m
DATA_ROOT=data
```

另一个数据集例如 `mooccubex` 时，把第一行改成：

```bash
DATASET=mooccubex
DATA_ROOT=data
```

## 2. 生成学生和题目 prompt

脚本：

```text
build_prompt.py
```

输入：

```text
data/${DATASET}/train.csv
data/${DATASET}/item.csv
```

输出：

```text
data/${DATASET}/user_prompts.jsonl
data/${DATASET}/item_prompts.jsonl
```

命令：

```bash
conda run -n ollama-py310 python build_prompt.py \
  --dataset-dir "${DATA_ROOT}/${DATASET}" \
  --user-output "${DATA_ROOT}/${DATASET}/user_prompts.jsonl" \
  --item-output "${DATA_ROOT}/${DATASET}/item_prompts.jsonl"
```

这一步做的事：

- 对每个学生统计整体正确率、近期正确率、知识点正确率。
- 为每个学生挑选近期、错误、正确的代表性作答记录。
- 对每道题统计作答次数、正确率、答对/答错学生的历史平均水平。
- 把这些结构化信息压缩成 LLM prompt。

## 3. 用 LLM 生成学生画像

脚本：

```text
generate_profile.py
```

系统 prompt：

```text
prompts/user_system_prompt.txt
```

输入：

```text
data/${DATASET}/user_prompts.jsonl
```

输出：

```text
data/${DATASET}/user_profiles.jsonl
```

命令：

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/user_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/user_prompts.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_profiles.jsonl" \
  --model qwen3:4b \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 1024 \
  --timeout 600
```

如果只是测试前几条能不能跑：

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/user_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/user_prompts.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_profiles.smoke.jsonl" \
  --model qwen3:4b \
  --limit 5
```

注意：`generate_profile.py` 支持断点续跑。如果输出文件已经有部分结果，再运行会跳过已有的 `user_id`。

## 4. 用 LLM 生成题目画像

脚本：

```text
generate_profile.py
```

系统 prompt：

```text
prompts/exer_system_prompt.txt
```

输入：

```text
data/${DATASET}/item_prompts.jsonl
```

输出：

```text
data/${DATASET}/item_profiles.jsonl
```

命令：

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/exer_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/item_prompts.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/item_profiles.jsonl" \
  --model qwen3:4b \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 1024 \
  --timeout 600
```

题目画像会总结题目考查内容、所需能力、难度和适合答对的学生类型。

## 5. 生成 user/item embedding

脚本：

```text
generate_emb.py
```

先从 `info.json` 读取学生数和题目数：

```bash
USER_N=$(python -c "import json;print(json.load(open('${DATA_ROOT}/${DATASET}/info.json'))['student_cnt'])")
ITEM_N=$(python -c "import json;print(json.load(open('${DATA_ROOT}/${DATASET}/info.json'))['problem_cnt'])")
```

生成学生 embedding：

```bash
conda run -n ollama-py310 python generate_emb.py \
  --input "${DATA_ROOT}/${DATASET}/user_profiles.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_emb.pkl" \
  --id-key user_id \
  --num-entities "${USER_N}" \
  --model-name qwen3-embedding:4b \
  --base-url http://127.0.0.1:11434 \
  --batch-size 32 \
  --normalize
```

生成题目 embedding：

```bash
conda run -n ollama-py310 python generate_emb.py \
  --input "${DATA_ROOT}/${DATASET}/item_profiles.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/item_emb.pkl" \
  --id-key item_id \
  --num-entities "${ITEM_N}" \
  --model-name qwen3-embedding:4b \
  --base-url http://127.0.0.1:11434 \
  --batch-size 32 \
  --normalize
```

输出的矩阵必须满足：

```text
user_emb.pkl shape = (student_cnt, embedding_dim)
item_emb.pkl shape = (problem_cnt, embedding_dim)
```

训练时 `main.py` 会检查行数是否和 `info.json` 对齐。

## 6. 先训练一个 teacher 模型

生成反事实样本前，需要一个 teacher checkpoint 给候选 CF 样本打分。teacher 只用真实训练集 `train.csv`。

命令：

```bash
conda run -n ollama-py310 python main.py \
  -ds "${DATASET}" \
  --data-root "${DATA_ROOT}" \
  --train-file train.csv \
  -e 6 \
  -lr 5e-4 \
  -b 512 \
  -g cuda \
  --user-emb-file user_emb.pkl \
  --item-emb-file item_emb.pkl \
  --semantic-scale 0.02 \
  --semantic-hidden-dim 256 \
  --semantic-dropout 0.20 \
  --cf-weight-scale 1.0 \
  --stat-prior-scale 1.0 \
  --stat-smoothing 5.0 \
  --aux-prior-weight 0.2 \
  --seed 42 \
  --run-name "teacher_${DATASET}_s42" \
  --output-root runs
```

输出：

```text
runs/teacher_${DATASET}_s42/model/best_model.pt
```

如果同名目录已存在，程序会自动写到 `_r1`、`_r2` 后缀目录。

## 7. 生成并过滤反事实 CF 样本

脚本：

```text
run_cf_pipeline.sh
```

该脚本内部执行三步：

```text
cf/generate_cf_negatives.py
-> cf/predict_pairs.py
-> cf/filter_cf_by_teacher.py
```

输入：

```text
data/${DATASET}/train.csv
data/${DATASET}/valid.csv
data/${DATASET}/test.csv
data/${DATASET}/item.csv
runs/teacher_${DATASET}_s42/model/best_model.pt
```

输出：

```text
data/${DATASET}/cf_candidates.csv
data/${DATASET}/cf_candidates_pred.csv
data/${DATASET}/cf_negative_filtered.csv
data/${DATASET}/train_cf_filtered.csv
data/${DATASET}/cf_candidates_summary.json
data/${DATASET}/cf_teacher_filter_summary.json
```

命令：

```bash
DATASET="${DATASET}" DATA_ROOT="${DATA_ROOT}" \
bash run_cf_pipeline.sh "runs/teacher_${DATASET}_s42/model/best_model.pt"
```

如果 teacher 实际保存到了 `_r1`，就把 checkpoint 路径改成：

```bash
DATASET="${DATASET}" DATA_ROOT="${DATA_ROOT}" \
bash run_cf_pipeline.sh "runs/teacher_${DATASET}_s42_r1/model/best_model.pt"
```

这一步做的事：

- `generate_cf_negatives.py`：从真实正样本出发，找同知识点或学生薄弱知识点上的更难候选题，构造伪负样本。
- `predict_pairs.py`：用 teacher 模型预测候选 CF 的答对概率，并计算源题和候选题的预测差值。
- `filter_cf_by_teacher.py`：只保留 teacher 认为足够像负样本、且和源题有明显难度差的候选，最后拼回真实 `train.csv` 得到 `train_cf_filtered.csv`。

## 8. 训练最终最好模型

最终训练使用：

```text
train_cf_filtered.csv
user_emb.pkl
item_emb.pkl
online statistical prior
CF sample weight
prior auxiliary loss
```

最简单命令：

```bash
DATASET="${DATASET}" DATA_ROOT="${DATA_ROOT}" \
RUN_NAME="online_prior_aux02_${DATASET}_s42" \
bash run_best_online_prior.sh
```

`xes3g5m` 复现实验原始 run name：

```bash
DATASET=xes3g5m DATA_ROOT=data \
RUN_NAME=online_prior_aux02_s42_repro \
bash run_best_online_prior.sh
```

`run_best_online_prior.sh` 等价于：

```bash
conda run -n ollama-py310 python main.py \
  -ds "${DATASET}" \
  --data-root "${DATA_ROOT}" \
  --train-file train_cf_filtered.csv \
  -e 6 \
  -lr 5e-4 \
  -b 512 \
  -g cuda \
  --user-emb-file user_emb.pkl \
  --item-emb-file item_emb.pkl \
  --semantic-scale 0.02 \
  --semantic-hidden-dim 256 \
  --semantic-dropout 0.20 \
  --cf-weight-scale 1.2 \
  --stat-prior-scale 1.0 \
  --stat-smoothing 5.0 \
  --aux-prior-weight 0.2 \
  --seed 42 \
  --run-name "${RUN_NAME}" \
  --output-root runs
```

最终模型输出：

```text
runs/${RUN_NAME}/logs/sem-NCD.log
runs/${RUN_NAME}/model/best_model.pt
```

## 9. 查看结果

查看最终 test AUC：

```bash
rg "on test data|model params" "runs/${RUN_NAME}/logs/sem-NCD.log"
```

如果因为同名目录自动写到了 `_r1`：

```bash
rg "on test data|model params" "runs/${RUN_NAME}_r1/logs/sem-NCD.log"
```

查看 CF 过滤数量：

```bash
cat "${DATA_ROOT}/${DATASET}/cf_teacher_filter_summary.json"
```

查看当前数据目录有哪些关键文件：

```bash
find "${DATA_ROOT}/${DATASET}" -maxdepth 1 -type f | sort
```

## 10. 当前最好模型公式

模型主干是 NCD：

```text
NCD_logit = f(q_i * (theta_u - beta_i) * alpha_i)
```

LLM 画像 embedding 进入语义残差分支：

```text
semantic_logit = MLP([user_profile_emb, item_profile_emb, q_i])
match_logit = NCD_logit + semantic_scale * semantic_gate * semantic_logit
```

online prior 分支使用训练过程中的在线统计特征：

```text
final_logit = match_logit + stat_prior_scale * prior_logit
```

训练目标：

```text
loss = BCE(final_pred, y) + aux_prior_weight * BCE(prior_pred, y)
```

最终最好配置：

```text
semantic_scale = 0.02
semantic_hidden_dim = 256
semantic_dropout = 0.20
cf_weight_scale = 1.2
stat_prior_scale = 1.0
stat_smoothing = 5.0
aux_prior_weight = 0.2
epoch = 6
lr = 5e-4
batch_size = 512
seed = 42
```
