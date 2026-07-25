# 我们复现了 CompactRL，然后花了大部分时间证明自己没有骗自己

> 一次从公式、96 步模拟、公开 slime 集成，到真实 Qwen actor–critic
> 训练的复现。结果是：算法链路成立，长时程压缩确实可以通过 RL 学到；
> 但在小模型上，critic、奖励路由和 summary 的局部 credit assignment
> 比“把 PPO 跑起来”困难得多。

## 先说结论

我们复现的是 [CompactionRL](https://arxiv.org/abs/2607.05378) 的公开算法核心，
并把它接入了 [THUDM/slime](https://github.com/THUDM/slime)。公开资料表明，
它被用于 GLM-5.2 的训练流水线；但 GLM-5.2 并没有公开一份足以逐项重建内部
训练的完整 recipe。因此，这个仓库**不声称复现论文中的 30B/106B
benchmark 分数**。

我们能支持的结论分三层：

1. **算法层成立。** Compaction trigger、context reconstruction、summary token
   provenance、全局 token-normalized PPO、跨轨迹 GAE correction 都有独立测试。
2. **受控长时程实验成立。** 在 96 步、三次 context reset 的 memory chain
   中，联合训练 execution 与 summary 的方法达到 `99.69%`，冻结 summary
   的对照为 `51.81%`，三颗种子平均提升 `47.88` 个百分点。
3. **真实 LLM 链路成立，但稳定能力提升尚未闭环。** 我们在 Modal 上用公开
   slime 和 Qwen2.5-0.5B 完成了 rollout、actor、critic、checkpoint 和
   deterministic audit；也多次在特定任务上看到显著提升。但跨种子、
   跨任务类型和 summary 质量约束还不能同时满足，所以没有继续 scale。

这最后一点很重要：项目最终没有用一个最好看的 checkpoint 代替完整结论。

## 先厘清“GLM-5.2 tech report”指什么

公开证据实际上分散在三份材料里：

1. [GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2) 描述模型和训练
   流水线；
2. [GLM-5 technical report](https://arxiv.org/abs/2602.15763) 更详细地描述
   asynchronous agent RL 和 slime 基础设施；
3. [CompactionRL paper](https://arxiv.org/abs/2607.05378) 才给出本文复现的
   compaction rollout、loss 和跨轨迹 credit 公式。

所以这里不存在一份名为“GLM-5.2 tech report”、同时包含可直接照抄的完整
CompactRL recipe 的单一文档。我们的目标是把这三份公开信息的交集实现出来，
并对没有公开的 prompt、数据顺序、reward implementation 和大模型训练参数
保持明确边界。

## CompactRL 到底做了什么

普通 agent 在 context 快满时，往往由外部规则压缩历史。这样做能够继续推理，
但 summary 不是 policy action，任务成败也无法直接训练 summary。

CompactRL 把一次长轨迹拆成：

```text
execution segment
      ↓ context 接近上限
summary segment（由同一个 policy 采样）
      ↓ 重建 context
execution segment
      ↓
terminal task reward
```

重建后的 context 是：

```text
system prompt + resume(summary) + 最近 k 个原子 action–observation pair
```

这里有四个容易被实现错的细节：

- **Summary 是 action。** 只有模型实际采样 summary 的那一刻计算 actor loss。
- **复制后的 summary 是 context。** 它再次出现在 resume prompt 中时必须
  mask，不能重复算 loss。
- **工具调用与 observation 必须保持原子性。** 不能在中间截断，否则环境状态
  和 token provenance 都会损坏。
- **跨 segment 的 credit 不能重置。** 对 summary segment 中的 token，
  本地 GAE 还要乘上论文给出的 reward-distance correction：

  \[
  \hat A_{s,i}=(\gamma\lambda_s)^{N_{\text{after},s}} A^{\text{local}}_{s,i}.
  \]

我们使用论文描述的 length-adaptive
\(\lambda_s=1-\frac{1}{1.5\,l_s}\)，并在整个 global batch 的有效 token 上
归一化 PPO loss，而不是先对 trajectory 求平均。

完整公式、公开信息和缺失项见
[技术分析](../docs/TECHNICAL_ANALYSIS.md)，具体 slime contract 见
[集成文档](../docs/SLIME_INTEGRATION.md)。

### 论文公开结果有多大

论文报告的主结果如下；这里列出来是为了说明为什么值得复现，而不是暗示我们的
0.5B synthetic experiment 与它等价：

| 模型规模 / benchmark | Base | 无 compaction PPO | CompactionRL |
|---|---:|---:|---:|
| 30B / SWE-bench Verified | 50.5 | 48.0 | 56.0 |
| 30B / Terminal | 13.4 | 12.4 | 20.2 |
| 106B / SWE-bench Verified | 59.8 | 62.5 | 66.8 |
| 106B / Terminal | 21.4 | 23.6 | 24.5 |

106B compacted setting 的公开 ablation 也很有信息量：完整方法为
`66.8/24.5`；去掉 token-level loss normalization 后为 `60.0/21.3`；
去掉 cross-trajectory GAE correction 后为 `63.0/22.5`。也就是说，收益不只
来自“允许模型写摘要”，loss reduction 和跨 segment credit 都是算法的一部分。

## 最关键的问题：value function 应该怎么处理

这是整个复现里最容易产生“看似在学，实际 actor 信号已经坏了”的地方。

### 公开算法中的默认处理

CompactRL 不需要一个专门预测“summary 好不好”的 critic。默认 critic 仍然
预测**任务回报**：

\[
V_\phi(s_t)\approx \mathbb E[R_{\text{task}}\mid s_t].
\]

summary token 与 execution token 都处在同一个任务回报链条中。我们先按任务
reward 计算 value target、return 和 GAE，再对跨 segment 的 summary advantage
应用 reward-distance correction。换句话说，compaction 改变的是轨迹结构和
credit 的传播距离，不是 critic 的语义。

具体实现遵守以下不变量：

- critic 看见需要估值的 summary 状态，但 copied context token 不产生重复
  policy loss；
- execution 与 summary segment 共享 terminal task reward；
- critic warm-up 可以先于 actor，公开论文设置为 50 个 critic-only step；
- actor 与 critic checkpoint 路径分离，避免后保存的 critic shard 覆盖 actor；
- 如果基础 checkpoint 缺少训练过的 scalar value head，则将新 head
  **zero-initialize**，不能随机初始化后直接做 PPO。

最后一条曾经造成非常具体的故障：零奖励 replay 上，随机 value head 给出
`0.9747` 左右的值，critic gradient norm 达 `785.3`，连 actor gradient norm
也达到 `47.8`。改成 zero initialization 后，同一个零奖励审计得到精确的
zero value、return、advantage 和 gradient。

### 后续 summary credit 为什么不进入 critic

Phase 7–17 引入过 fidelity reward、positive routing、token-local credit、
coverage-stop pressure 和 causal-prefix redistribution。最终形成的原则是：

> 任务 critic 只学习环境定义的 task return；人为设计的 summary 质量信号，
> 在 task GAE 计算之后，以 actor-only auxiliary advantage 注入。

原因不是审美，而是因果边界。一个“重复字段”“遗漏 milestone”之类的局部
启发式，并不等价于环境价值。如果把它混进 return，critic 会准确拟合一个
被我们改写过的目标，却不再是 task value。Phase 17 的 exact-paired audit
证明了当前实现的边界：48/48 task stream、outcome 和 trajectory 与 Phase 16
完全一致，所有 critic/value 指标 bit-identical；只有 actor loss 和 gradient
按预期发生了微小变化。

因此，现在仓库中的处理是：

```text
environment reward
    → return / task GAE
    → critic target
    → cross-trajectory correction
    → actor-only summary credit（可选）
    → PPO actor loss
```

而不是让一个 critic 同时承担 task success、summary fidelity、长度和重复率
四种互相冲突的目标。

## 先用一个真的长时程实验证明算法

我们没有一上来就租 GPU。第一道门是 dependency-free 的 96 步 memory chain：

- 一条 episode 有 96 步；
- context 会被重置三次；
- agent 必须把早期信息写进 learned summary，后续才能答对；
- joint arm 同时训练 execution 与 summary；
- control arm 使用相同 actor–critic，但冻结 summary policy。

三颗种子 `7/17/29` 的平均结果：

| 方法 | 平均成功率 |
|---|---:|
| Frozen-summary control | 51.81% |
| Joint CompactionRL | 99.69% |
| 提升 | +47.88 pp |

这不是语言模型 benchmark，但它回答了一个更基础的问题：当 reward 只能在长
轨迹末端观察到时，跨 compaction 的 advantage 能否让早期 summary action
学会保留信息？答案是可以。

实验代码在
[`experiments/long_horizon_memory_chain.py`](../experiments/long_horizon_memory_chain.py)，
可读轨迹与学习曲线在
[`results/long_horizon_memory_chain.md`](../results/long_horizon_memory_chain.md)。

## 接入公开 slime

我们审计的公开 slime commit 是
`fb42ae456fac8166afb604f13b30d22bb3c75053`。它已经提供 PPO、critic、
per-token loss、自定义 advantage hook、`list[Sample]` fan-out，以及
agent adapter 等基础设施；但当时没有一个可直接打开的“CompactionRL
estimator + rollout”。

所以仓库采取薄集成：

- 核心公式放在 framework-neutral 的 `src/compactionrl/`；
- rollout 和 slime adapter 放在 `integrations/slime/`；
- 只通过公开 extension point 注入 custom advantage；
- 对 critic loop 使用最小、固定 commit 的 patch；
- 每次真实运行保存 immutable run identity、token trajectory、mask、
  advantage/return audit、actor/critic gradient 和 role-specific checkpoint。

这样做的价值不是目录整洁，而是能在不启动分布式训练时测试公式；升级 slime
时，也能明确知道兼容层在哪里。

### Phase 编号前的校准与对照

后面的 Phase 2–17 并不是从一张空白 GPU 开始。此前我们用一系列对照，逐步
排除了 sampling、checkpoint、grammar 和 full-context learnability 问题：

| 实验 | 结果 | 学到什么 |
|---|---|---|
| 首个五 update scale pilot | Full `7/40`，summary-masked `5/40`；两臂 `early_fact` 均 `0/23` | E2E 路径成立，尚无 summary retention 证据 |
| 修正 value mask 的三臂训练 | 60 updates 和 50-step critic warm-up 均完成，但发现 actor/critic 共用保存目录 | 训练成立，旧 checkpoint 能力结论作废 |
| role-specific checkpoint eval | trained `12/60`，base `14/60` | 两个 actor update 没有 held-out 提升 |
| 第二条 seed continuation | seed 17 `20/60`、seed 23 `12/60`，base `14/60` | 正结果没有跨 seed 复现 |
| critic LR `3e-6→1e-6` | mean value loss 约减半，score `12→13/60`，`p=1` | 优化更稳，不等于能力更强 |
| reference KL 初筛 | KL `0.01` 得 `14/60`，但 early-fact 降到 `1/20`；KL `0.05` 一度得 `21/60` | KL 效果必须做 paired replication |
| deterministic sampling | 两个独立 4×A10 run 的 8 条温度 1 trajectory 与 183 个 request seed 完全一致 | common-random-number 对照可用 |
| controlled KL replication | no-KL `26/60`，KL `0.05` 为 `19/60` | 初始 KL 正结果被推翻 |
| no-KL 独立 rerun | 原 run `26/60`，rerun `25/60`，base `14/60` | 同 seed 的收益可重复 |
| deterministic optimizer gate | 两次独立 2-update run 的 token、actor gradient、4 个 critic update 全部一致 | 短程 optimizer 对照可审计 |
| 第二模型种子 | seed 17 no-KL `29/60`，base `14/60`；seed 23 亦为正 | no-KL 在两 model seed 上有正信号 |
| full-context control | `40/60`；early/latest 各 `20/20`，ordered-plan `0/20` | ordered-plan 首先是输出 grammar 问题 |
| schema hint / fixed example | ordered-plan 仍分别 `0/20`、`1/20` | prompt patch 不足以修语法 |
| grammar SFT | full-context 稳定 `20/20`，compacted `8/20` | 终于隔离出真正的 summary-transfer gap |

这批实验的详细报告也都在 [`reports/`](../reports/) 中。特别是 KL `0.05` 的
反转说明：不固定 task stream 和采样随机数时，RL 中一个很漂亮的差值也可能
只是两条不同训练轨迹。

## 所有实验结果：从 Phase 1 到 Phase 17

下面是完整实验脉络。`PASS` 表示该 phase 的**机制或预注册 gate**通过，不等于
“模型能力已经复现论文”。

| Phase | 干预与目的 | 关键结果 | 决定 |
|---|---|---|---|
| 1 | 首个公开 slime/Qwen live pilot | 5 updates 后 Full `7/40`、summary-masked `5/40`；但 reward-critical `early_fact` 两臂均 `0/23` | 链路 PASS，能力未证实 |
| 2 | grammar SFT 后做真正 reward-bearing CompactRL | seed 23 `16/20` vs `8/20`，seed 29 `15/20`；locked ordered-plan 为 `16/20`、`13/20` vs SFT `6/20`；seed 37 退化到 `2/20` | 2/3 seeds，有信号但不稳 |
| 3 | fresh preregistered data、batch 24 | SFT `22/60`，三颗训练种子 `31/60`、`41/60`、`36/60`；一颗种子 invention gate 失败 | 不 scale |
| 4 | actor reference KL `0.01` | KL 降低 invention/长度，但两组 exact 都低于 no-KL：`25 vs 28`、`39 vs 52`（/60） | KL 不是默认答案 |
| 5 | actor 只接收 positive-trajectory advantage | 有正样本时 `44/60` vs batch-gate `42/60`；无正样本时两者均停在 `19/60` | 路由有效，但仍依赖稀疏成功 |
| 6 | 放大 positive-advantage 实验 | 两颗种子均不优于 batch gate：`50 vs 55`、`48 vs 52`（/60），且重复严重 | 拒绝 scale |
| 7 | scalar fidelity reward `y·q` | critic 能正确拟合；失败 summary 全部 target=0，质量仍不可辨识；两 seed 无稳定收益 | 奖励过稀疏 |
| 8 | dense signed reward `R=y+q-1` | candidate 崩到 `0/60`、`2/60`，summary 仅 `2.9/5.6` token；controls 为 `53/60`、`55/60` | 负 advantage 伤害 actor |
| 9 | nonpositive advantage 只对 actor 置零，critic 保持原样 | 把 Phase 8 两组从 `5/60`、`0/60` 救到 `51/60`、`55/60` | value/actor 路由原则确立 |
| 10 | 仅 `R>0.999` 的 summary 进入 actor | perfect-fidelity `54/60` vs any-success `57/60`；重复率 `93.75%→37.89%`，但绝对质量 gate 仍失败 | 有效约束，未闭环 |
| 11 | summary-only k3 KL `0.01`，原 token denominator | `54/60` vs matched no-KL `50/60`；invention `7.53% vs 26.88%`，长度 `107.58 vs 138.93`，但重复仍 `65.59%` | 最佳折中 checkpoint，停止扩量 |
| 12 | KL 从 `0.01` 提到 `0.03` | exact `55/60`，但 invention `9.68%`、重复 `82.8%`、长度 `131.67`，质量反而恶化 | 不做 full retrain |
| 13 | actor-only scalar summary fidelity offset | exact `57/60`，但 invention `13.98%`、重复 `88.17%`、长度 `134.72` | 标量 credit 太粗 |
| 14 | supported/repeated token 的局部 credit | 第一次发现 sampled-token re-encode 对齐错误；修复后第二次被 nested diagnostic logger 阻断，未产 checkpoint | 找到两处工程故障 |
| 15 | 修 logger，闭合 token-credit update | actor optimizer PASS，critic target/value tensors 保持不变；actor-only eval `55/60` vs Phase 11 `54/60`，`p=1`，质量更差 | 机制 PASS，能力 FAIL |
| 16 | 降低 token 系数 + coverage-stop tail pressure | 双 checkpoint PASS；eval `52/60`，低于 Phase 11/15，重复和长度未改善 | 不 scale |
| 17 | marker-gated causal-prefix credit，保持 event mass | corrected exact pair 中 critic bit-identical；actor loss `-0.0384168→-0.0384282`，grad norm 仅 `-0.0588%`；信号有效但太小 | 机制 PASS，不值得 eval/scale |

每个数字都可以回到 [`reports/`](../reports/) 中的 phase report 和
[`configs/`](../configs/) 中的 frozen decision artifact，而不是只存在于这张表。

## 那些差点让结论变假的故障

复现中最有价值的产物，可能不是最好看的分数，而是以下失败：

### 1. 随机 value head

缺失的 critic head 被随机初始化，导致零奖励也产生巨大 advantage。修复为
zero initialization，并加入 zero-reward replay gate。

### 2. Actor/critic 共用 checkpoint 目录

critic 后保存的 shard 覆盖了 actor，早期“saved checkpoint evaluation”实际
没有评估预期角色。修复为 role-specific path，并把 checkpoint inventory
加入 publication gate。

### 3. Token 文本重新编码不等于 sampled token

Phase 14 最初从解码文本重新 tokenize 来定位 credit。真实 tokenizer 并不保证
逐段 decode–encode 等价。修复为基于 sampled-token prefix decode 的对齐，
并逐 offset 审计 credit 类型和总 mass。

### 4. Logger 让有效训练看起来像失败

嵌套 diagnostic 不能被 slime logger 序列化，导致 rollout 和 critic 已有效
完成，但 run 没有 checkpoint。修 logger 后才把 Phase 15 闭合。

### 5. Phase 17 第一次不是 exact pair

launcher 漏掉 Phase 17 profile，错误地路由到了 `synthetic`，而对照 Phase 16
使用 `synthetic_phase10`。即使运行本身成功，它也不能作为配对证据。我们明确
拒绝这次比较，冻结 dataset routing 测试后重新运行；第二次才得到 48/48
完全相同的 task stream 和 trajectory。

这些错误共同说明：RL 的“不稳定”不能成为所有差异的解释。先排除数据、采样、
value initialization、checkpoint 和 logging 的确定性错误，剩下的才有资格
叫 optimization variance。

## 为什么最后没有 scale

我们曾经得到过很强的局部结果：

- deterministic no-KL seed 23：`26/60`，base `14/60`，paired `p=0.00754`；
- 独立同 seed rerun：`25/60`；
- seed 17：`29/60`，base `14/60`，paired `p=0.000729`；
- Phase 2 ordered-plan 两颗种子显著提升；
- Phase 11 同时改善 exact、invention 和长度。

但更严格的证据也同时存在：

- KL `0.05` 的初始正结果在 common-random-number 对照下反转；
- ordered-plan 的 full-context control 一开始仍是 `0/20`，根因是输出 grammar，
  不是 memory；
- grammar SFT 修好后，compaction 又把 `20/20` 降到 `8/20`，这才真正隔离出
  summary transfer 问题；
- Phase 2 第三颗种子失败；
- Phase 3 的 absolute invention gate 失败；
- Phase 11–17 多数干预提高某一项，却让重复、invention 或长度中的另一项变坏；
- Phase 17 对真实 actor gradient 的影响只有约 `0.059%`，继续烧 GPU 很难
  带来可辨识结论。

所以“所有 criteria 很难同时满足”不是降低标准的理由，反而是结论本身：
当前小模型与奖励设计处在多目标冲突区，盲目加卡只会更昂贵地采样这种冲突。

## 成本纪律

后期实验采用逐级授权：

1. 本地 analytic/counterfactual gate；
2. tokenizer 与 dataset preflight；
3. 单 update mechanism probe；
4. 只有机制和质量 gate 都通过才允许 evaluation；
5. 只有 evaluation 通过才允许多 seed 或 scale。

因此 Phase 15、16、17 的保守 GPU 成本上界分别约为 `$0.75`、`$0.69` 和
`$1.07`（Phase 17 包含一次被拒绝的错误路由运行和一次 corrected pair）。
Phase 17 没有继续花钱做 eval，因为 exact-paired gradient audit 已经告诉我们
信号太小。

这里的经验是：便宜的运行不是“反正不到一美元就跑”，而是要让每次运行只回答
一个能改变下一步决策的问题。

## 如何复现

核心算法和长时程模拟不需要第三方包：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/toy_joint_training.py
PYTHONPATH=src python3 experiments/long_horizon_memory_chain.py
```

生成并检查 deterministic synthetic data：

```bash
PYTHONPATH=src python3 scripts/generate_sim_data.py
PYTHONPATH=src python3 scripts/summarize_sim_data.py
```

检查一个 pinned slime checkout：

```bash
python3 scripts/check_slime_compat.py --slime-root /path/to/slime
```

真实 Modal 运行不建议从“最大实验”开始。先阅读
[slime 集成文档](../docs/SLIME_INTEGRATION.md)中的 preflight、evidence download
和 publication gate，再选择 [`configs/`](../configs/) 中已冻结的 profile。

## 如果继续，下一步是什么

不是 scale Phase 17。更值得做的是改变建模假设：

1. 保持 task critic 纯净，训练一个**独立、可校准的 summary-quality model**，
   只作为 constraint 或 actor-side control variate；
2. 把 summary 拆成结构化 memory slots，使“写入、覆盖、停止”成为显式 action，
   减少 token-local heuristic 的歧义；
3. 在已经证明 full-context 可解的任务上，先做短 horizon curriculum，再逐步
   增加 compaction 次数；
4. 预注册跨 seed 的 Pareto gate：task success、milestone recall、invention、
   repetition、summary length 必须共同不劣，而不是只看 exact；
5. 等小模型上出现稳定、足够大的 gradient effect 后，再迁移到更大模型。

## 最后的判断

CompactRL 的核心想法是可信且可复现的：让 summary 成为 policy action，并让
终局奖励穿过 context reset 回到 summary token。在受控 96 步实验里，它几乎
完美地解决了冻结 summary 无法解决的问题；在公开 slime 上，我们也证明了
actor、critic、GAE、mask、checkpoint 和 deterministic trajectory 可以形成
一条可审计的真实训练链。

但“算法能工作”和“这组小模型 recipe 已经稳定工作”是两句话。我们目前只愿意
坚定地说前一句。后一句需要新的 summary 表示或 credit model，而不是把 Phase 17
原样放大。

这也是这个仓库最希望保留的东西：不仅有一次成功实验，还有足够多的反例，
让下一个人不用重新花钱发现同样的问题。
