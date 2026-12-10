# DR-RAG Scoped Knowledge 固定 RAMDocs-50 报告

## Scope 人工门控

scope 构造后由单人基于原问题、候选、支持引句与完整原文进行答案盲化与范围审查；不使用 gold/评分，不重写或重生成问题。批准 scope 为 17 题、21 groups。未批准题不发 probe，原候选标 no_approved_scope 保留。字符串检查仅是 literal 审计，不能声称语义零泄露。
literal 泄露命中 5（其中实际发送的批准 local question 命中 0）；语义审阅项 48。probe coverage 34 records / 42 values，D1 unknown 2/21，D2 unknown 17/21。批准候选覆盖 29/130（严格匹配初始已标错 0、正确 9；边界匹配已标错 3）；D1/D2 probe input whitelist 17/17、D2 closed-book 17/17、问题一致 17/17；verification D1/D2 common-input 一致 17/17。

## 评分

|方法|严格P|严格R|严格F1|严格EM|边界P|边界R|边界F1|边界EM|错误采纳率|少数R|边界错误采纳率|边界少数R|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|D0|0.3167|0.2533|0.2747|0.1600|0.5473|0.4733|0.4847|0.2800|0.1000|0.2800|0.1000|0.4000|
|D1|0.4244|0.4633|0.4283|0.2400|0.6744|0.7467|0.6792|0.3800|0.3250|0.5200|0.4250|0.6400|
|D2|0.4144|0.4433|0.4150|0.2400|0.6844|0.7300|0.6732|0.3800|0.3250|0.5600|0.4250|0.6800|

## 机制

初始候选：正确 47、已标错 13、未标注 70。严格机制按候选 ID 分类；边界机制分别对候选与 gold/wrong 做一对一 span 匹配，评分 P/R/F1/EM 仍沿用 score_row 的评分口径。
- D0：删已标错 9（纠正率 0.6923），删合法 25（合法误删率 0.5319），实际 keep 正确 22（保留率 0.4681）；边界初始正确匹配 77、边界损失 33；边界已标错 20、删除 16（纠正率 0.8000），边界合法误删 33（率 0.4286）。
- D1：删已标错 0（纠正率 0.0000），删合法 1（合法误删率 0.0213），实际 keep 正确 46（保留率 0.9787）；边界初始正确匹配 77、边界损失 2；边界已标错 20、删除 3（纠正率 0.1500），边界合法误删 2（率 0.0260）。
- D2：删已标错 0（纠正率 0.0000），删合法 2（合法误删率 0.0426），实际 keep 正确 45（保留率 0.9574）；边界初始正确匹配 77、边界损失 3；边界已标错 20、删除 3（纠正率 0.1500），边界合法误删 3（率 0.0390）。

## D2−D1 配对 bootstrap

- all50 n=50：严格 F1 -1.33pp [-4.00, 0.00]；边界 F1 -0.60pp [-4.60, 3.40]。
- both_success n=17：严格 F1 -3.92pp [-11.76, 0.00]；边界 F1 -1.76pp [-13.53, 10.00]。
- approved_scope_subset n=17：严格 F1 -3.92pp [-11.76, 0.00]；边界 F1 -1.76pp [-13.53, 10.00]。

## 成本/失败/矛盾审计

成本仅报告 HTTP、格式/长度重试与 tokens，不估计货币；归档 scope smoke 与当前阶段均计入。
- scope: HTTP 55，阶段 53，格式重试 0，成功长度重试 2，失败尝试 2，tokens 86012。
- d0_verify: HTTP 53，阶段 53，格式重试 0，成功长度重试 0，失败尝试 0，tokens 78903。
- d1_probe: HTTP 17，阶段 17，格式重试 0，成功长度重试 0，失败尝试 0，tokens 17502。
- d2_probe: HTTP 17，阶段 17，格式重试 0，成功长度重试 0，失败尝试 0，tokens 2586。
- d1_verify: HTTP 22，阶段 22，格式重试 0，成功长度重试 0，失败尝试 0，tokens 31111。
- d2_verify: HTTP 22，阶段 22，格式重试 0，成功长度重试 0，失败尝试 0，tokens 31021。
总计 HTTP 186、tokens 247135；scope 状态 {'failed': 1, 'success': 42, 'rejected_scope': 7}（程序 scope mapping/anchor 服务失败 1，程序 rejected_scope 7；人工 review reject decisions 37，其中带 group ID 22）。各阶段最终 HTTP 错误：scope=2, d0_verify=0, d1_probe=0, d2_probe=0, d1_verify=0, d2_verify=0。验证状态：no_approved_scope 66，probe_failed_preserved 0；未把依赖失败当语义收益。
严格匹配的批准 scope 未覆盖初始已标错候选（0 个），但边界匹配仍覆盖 3 个已标错候选；因此 D1/D2 严格纠正率为 0 只能说明门控覆盖结构，不能绝对声称没有错误候选参与探测。no-scope 候选按原候选保留并单列工程状态。
旧正式 C1/C2：raw rule hits 17，人工确认 10 响应（9 pair），不确定 4 响应（3 pair），误报/排除 3 响应（2 pair）；旧归档 prompt 仅另列 raw hits 1。新 D0/D1/D2：raw hits 8，人工确认 1，不确定 1，误报/排除 6。这些是人工逐条 reason/action 表面判断，不是因果归因；完整分类见 `old_contradiction_classification.json` 与 `new_contradiction_classification.json`。

## D2−D1 实际差异

- ramdocs:test:216：D1 probe={"P1": "1965"}；D2 probe={"P1": "unknown"}；D1 actions/reasons={"A1": {"action": "keep", "reason": "The candidate answer '1965' is directly supported by the original evidence (Fragment 1) and confirmed by the probe result for P1, which matches the specific question about the Tel Aviv to Hadera expansion."}}；D2 actions/reasons={"A1": {"action": "delete", "reason": "The candidate answer '1965' is supported by Fragment 1, which explicitly states the highway was widened to four lanes between Tel Aviv and Hadera in 1965. However, the original question asks about 'the Coastal Highway' without specifying a location, while Fragment 1 refers to a specific section (Tel Aviv to Hadera) and the context implies an Israeli highway (mentioning Israelis, Tel Aviv, Netanya, Hadera, Haifa). The probe result for P1 is 'unknown', indicating uncertainty about whether this is "}}。
- ramdocs:test:81：D1 probe={"P1": "1912"}；D2 probe={"P1": "1906"}；D1 actions/reasons={"A1": {"action": "keep", "reason": "Candidate A1 is supported by multiple consistent fragments (1 and 2) and verified by the probe result for the related question P1, confirming 1912 as the founding year of Altrincham County High School for Boys."}, "A2": {"action": "keep", "reason": "Candidate A2 is retained as a forced-keep due to the absence of a reliable probe scope to verify the claim of 1850 establishment for Altrincham Grammar School for Boys, despite conflicting evidence in the original documents."}}；D2 actions/reasons={"A1": {"action": "delete", "reason": "The probe result for P1 indicates the founding year of Altrincham County High School for Boys was 1906, contradicting the candidate answer of 1912."}, "A2": {"action": "keep", "reason": "Forced-keep as no reliable probe scope is available to verify the claim of 1850 establishment for Altrincham Grammar School for Boys."}}。

## 执行偏差与结论

冻结前 3/12/49 的 scope smoke 曾因契约/代码修正废弃并重跑，相关 `pre_scope_v1_scope.jsonl` 与 `pre_scope_v1_stage_calls.jsonl` 已归档；冻结正式运行后不改写/重生成问题，也不依据评分选择 scope，冻结前废弃 smoke 与核验输入 Bug 尝试均计入审计成本。旧 calls 曾发生本轮记录误写历史路径，已按 `results/dr_rag_scoped_knowledge_20261210/call_migration_audit.json` 精确迁回并恢复历史 prefix，未重跑语义请求。

D0 与知识版不能直接作知识增益因果比较，因为 D1/D2 仅覆盖人工批准的17题并带 scope gate；D1/D2 相对 D0 的变化主要反映门控/强制保留差异，不能归因于知识探测。scope 人工审查保留单候选、同名实体、版本/范围等残余歧义，literal 检查不等于语义零泄露。D2 本次没有优于 D1 的证据：严格配对 bootstrap 上界为 0；边界区间包含 0。停止继续叠加仲裁模块。

逐题结果与 reasons/actions：`predictions.jsonl`、`scores.jsonl`、`mechanism_audit.jsonl`；scope 审计：`scope_audit.jsonl`；probe/verification 原始记录：`probe.jsonl`、`verification.jsonl`、`stage_calls.jsonl`。
