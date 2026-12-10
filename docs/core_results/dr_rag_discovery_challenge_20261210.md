# DR-RAG Discovery–Challenge 固定 RAMDocs-50 报告

## 协议与执行

Discovery 为一次独立证据阅读；C0 直接使用候选；C1 普通核验；C2 主动反驳。C1/C2 使用相同候选、支持引句与完整文档输入，仅任务 instruction 不同；Challenge 只能保留既有 ID 或删除并给出理由。模型、温度、top_p、thinking 与 2048 预算按冻结协议执行。
语义阶段记录：Discovery 50，Challenge 100；成功/工程失败：Discovery 50/0，Challenge 95/5。失败不按全保留处理。
C1/C2 同输入哈希通过 50/50；敏感字段泄漏 0；候选子集/partition 违规 0。

## 评分（严格与边界）

边界列复用 `transfer_report.score_row` 的一对一字符串匹配；机制覆盖另按候选 ID 与 gold 的一对一匹配统计，不把多个候选匹配同一 gold。错误采纳率沿用历史答案对分母，未标注候选不计为错误。

|方法|严格P|严格R|严格F1|严格EM|边界P|边界R|边界F1|边界EM|错误采纳率|边界错误采纳率|少数R|边界少数R|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|C0|0.4244|0.4733|0.4350|0.2600|0.6778|0.7667|0.6932|0.4000|0.325|0.5|0.56|0.68|
|C1|0.3600|0.2000|0.2467|0.0800|0.6650|0.4367|0.5018|0.1800|0.025|0.025|0.0|0.08|
|C2|0.3200|0.1900|0.2313|0.0600|0.5633|0.3733|0.4307|0.1200|0.025|0.025|0.04|0.12|

## C2−C1 配对差与 CI

- all50（n=50）：严格 F1 -1.53pp [-10.07, 6.60]；边界 F1 -7.11pp [-17.18, 2.67]。
- both_success（n=46）：严格 F1 -3.12pp [-11.96, 5.43]；边界 F1 -7.73pp [-18.10, 1.88]。

## 机制计数

|指标|C1严格|C1边界|C2严格|C2边界|
|---|---:|---:|---:|---:|
|语义核验损失 gold|23|31|25|36|
|工程失败导致的表面损失|6|6|3|5|
|已标错删除/成功反驳|11|18|12|19|
|合法答案误删|23|31|25|36|
|Discovery遗漏 gold|58|28|—|—|
|初始正确/已标错/未标注|47/13/70|77/20/33|—|—|

合法误删率按正确候选误删率报告；端到端候选正确保留率以实际 keep 数/Discovery 初始正确数计算，工程失败导致的未选中不会被当作语义删除。另列仅成功 Challenge 题的语义保留率。已标错删除率是成功反驳代理（仅使用冻结 wrong_answers 标签作离线评价，不进入请求）。
- C1：严格已标错删除率 0.8461538461538461，严格合法误删率（端到端分母47） 0.48936170212765956，严格合法误删率（成功题补充） 0.5609756097560976，端到端正确保留率 0.3829787234042553；边界已标错删除率 0.9，边界合法误删率（端到端分母77） 0.4025974025974026，边界合法误删率（成功题补充） 0.43661971830985913，端到端正确保留率 0.5194805194805194。
- C2：严格已标错删除率 0.9230769230769231，严格合法误删率（端到端分母47） 0.5319148936170213，严格合法误删率（成功题补充） 0.5681818181818182，端到端正确保留率 0.40425531914893614；边界已标错删除率 0.95，边界合法误删率（端到端分母77） 0.4675324675324675，边界合法误删率（成功题补充） 0.5，端到端正确保留率 0.4675324675324675。
C1 成功反驳案例：A2 Kathmandu, Nepal：The claim that the school is in Kathmandu, Nepal is factually incorrect. The school was founded by the King of Bhutan (Jigme Dorji Wangchuck), and the name 'Yangchenphug' (meaning 'Hill of Lhamo Yangchenma') is specific to Bhutanese geography and culture. Fragment 2 contains a clear hallucination regarding the location, whereas Fragment 1 correctly identifies the location as Thimphu, Bhutan.。
C1 合法答案误删案例：A1 Blitzen Trapper：The candidate answer 'Blitzen Trapper' is factually incorrect based on the provided evidence. Fragment 5 explicitly states: 'The album 。
C2 成功反驳案例：A2 Sumo wrestling：Missing support: While Fragment 2 identifies 'Sumo wrestler Hiroyuki Miura,' Fragment 3 contains a severe internal contradiction where it describes a '23-year-old Hiroyuki Miura' who 'competes in the national sumo tournaments' but simultaneously claims he 'takes a challenge to become the first Japanese sumo wrestler.' This phrasing ('takes a challenge to become') implies he is not yet a sumo wrestler, contradicting the identification in Fragment 2 and the quote 'competes in the national sumo tournaments.' Without external verification to resolve whether this is a specific case of a non-wrestler pretending to be one (as hinted by the 'challenge' phrasing) or a factual error in the source text, the association cannot be definitively certified as true sumo wrestling based solely on the provided conflicting and internally inconsistent evidence.。
C2 合法答案误删案例：A1 Blitzen Trapper：The provided evidence contains a significant factual contradiction regarding the artist. Fragment 5 explicitly states, 'The album 。
C2 相对 C1 keep 集差异案例：ramdocs:test:16 C1-only={'A1': '117,088'} C2-only={}；C1 对 C2-only 理由=None；C2 对 C1-only 理由=The provided evidence (Fragment 1) explicitly states the estimated population of Handa as 117,088 as of May 2015. There is no factual contradiction, scope mismatch, or missing support found in the context or internal knowledge that invalidates this specific figure for the time period cited. The candidate accurately reflects the source text.。
结论：在固定50题上，Discovery 候选的严格/边界覆盖存在明显空间，但 C1/C2 核验均造成较多合法答案损失；C2−C1 配对 CI 跨 0 且点估计为负，未显示主动反驳的独立收益。严格分数低于边界分数说明长答案/表面变体对严格归一化更苛刻；本方法不进行答案重写，不能将边界提升解读为语义纠错。

## 成本与失败

仅报告请求、阶段、token 与重试；服务未提供可核验价目，因此不编造货币成本。当前与已归档 smoke/废弃协议调用均纳入成本审计。
- all_attempts_including_archives: HTTP 206，阶段记录 196（语义 归档 calls 未保留外层 stage 标签，格式重试 归档 calls 未保留外层 stage 标签），HTTP失败 9，长度重试 10，tokens 339200（输入 272550 / 输出 66650）。
- current_protocol: HTTP 181，阶段记录 171（语义 150，格式重试 21），HTTP失败 0，长度重试 10，tokens 316861（输入 254015 / 输出 62846）。
- 当前协议分阶段 tokens：discovery=72219（HTTP 51，格式重试 0）；c1=99698（HTTP 59，格式重试 7）；c2=144944（HTTP 71，格式重试 14）。

## 逐题审计

完整逐题候选、类别、quotes、keep/delete/reasons、Discovery遗漏、核验损失、C1/C2工程失败见 `results/dr_rag_discovery_challenge_20261210/audits.jsonl`；C1/C2原始请求、响应、usage、失败见同目录 `calls.jsonl`。

未标注候选仅作为独立类别保留；引句不匹配只记为引用契约审计，不据此删除答案。

工程失败：
- ramdocs:test:49 c1: StageOutputError: challenge IDs must partition existing candidate IDs（2 次生成阶段）
- ramdocs:test:101 c1: StageOutputError: challenge IDs must partition existing candidate IDs（2 次生成阶段）
- ramdocs:test:119 c2: StageOutputError: challenge IDs must partition existing candidate IDs（2 次生成阶段）
- ramdocs:test:456 c1: StageOutputError: challenge IDs must partition existing candidate IDs（2 次生成阶段）
- ramdocs:test:456 c2: StageOutputError: challenge IDs must partition existing candidate IDs（2 次生成阶段）
