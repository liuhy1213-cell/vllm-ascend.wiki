# IQuest-Q1 2P:1D（1024 口径）配比结论摘要

**日期**：2026-11-09　**站点**：P=new2(10.222.42.240) / D=new8(10.222.41.88)
**代码**：vllm-ascend 分支 `iquest-q1-pd-quant-prof` @ `72dedd23c`
**权重**：`/models/IQuest-Q1-W8A8C8-mxfp8`（W8A8C8 mxfp8，`--quantization ascend`）+ MTP depth3
**压测工具**：evalscope（客户端容器 `iquest-evalscope-client`，`TORCH_DEVICE_BACKEND_AUTOLOAD=0`）

---

## 1. 结论

在 **0% 前缀、OSL=1024** 口径下：

- 单 P 容量：**rps_P = 0.42 req/s**（R4 纯P，c2 最优档）
- 单 D 容量：**rps_D@1024 = 0.2841 req/s**（R2 纯D，parallel_7 收敛档）

配比计算：

```text
n/m = rps_P / rps_D = 0.42 / 0.2841 = 1.48 ≈ 2
→ 2P:1D（1024 口径）
```

即：**2 个 P 实例供给 1 个 D 实例消化**。

⚠ 注意：0% 前缀下 110k 输入全档 TTFT 破 4s（最低 4437ms），**2P:1D 仅表示吞吐配平，不代表满足 4s TTFT SLA**；冷请求需豁免门限、前缀预热或限制输入长度。

---

## 2. 支撑数据

### 2.1 R4 纯P（0% 前缀，110k 输入 / max_tokens=1）

| 档位 | req/s | avgTTFT(ms) | 判定 |
|---|---|---|---|
| c1 | 0.1975 | 5060 | FAIL |
| **c2（最优）** | **0.4167** | **4437** | FAIL |
| c4 | 0.2517 | 14751 | FAIL |
| c8 | 0.2417 | 30278 | FAIL |

→ **rps_P = 0.42 req/s**（c2 最优档）；全档 TTFT 破 4s，0% 前缀下 110k 输入不可服务。

### 2.2 R2 纯D（99% 前缀，110k / 1024 输出，TTFT≤4000ms + TPOT≤25ms）

| level | req/s | avgTTFT(ms) | avgTPOT(ms) | 判定 |
|---|---|---|---|---|
| parallel_6 | 0.2583 | 2492.9 | 11.95 | PASS |
| **parallel_7（收敛）** | **0.2841** | **3910.3** | 11.95 | **PASS** |
| parallel_8 | 0.2917 | 6408.3 | 12.46 | FAIL |

→ **rps_D@1024 = 0.2841 req/s**。7→8 档吞吐仅 +2.7% 而 TTFT +64%，吞吐饱和；D 侧 `Running: 6 reqs`、KV 使用率 88.0-88.2%。

---

## 3. 配比公式

```text
m × rps_P = n × rps_D
n/m = rps_P / rps_D = 0.42 / 0.2841 = 1.48 ≈ 2
→ 2P:1D（1024 口径）
```

物理含义：0% 前缀下 P 为瓶颈，需要 2 个 P 实例才能喂满 1 个 D 实例的 1024 输出消化能力。

---

## 4. 关键约束

- **TPOT 不是约束**：全程 7-14ms ≪ 25ms 门限。
- **D 侧瓶颈是 KV 传输而非 decode**：110k KV（~40GB/请求）逐请求 RDMA 传输导致 rps_D 低于理论值 0.490。
- **4s TTFT 依赖前缀缓存**：0% 前缀下 c1 即 5060ms 出局；2P:1D 是吞吐配平点，不是 SLA 满足点。
- 必要测试条件：P `max_num_seqs=8` / `max_num_batched_tokens=32768`；D `max_num_seqs=6` / `max_num_batched_tokens=192` / `kv-cache-memory=34359738368`；OSL=1024。

---

## 5. 相关存档

```text
pd-ration/logs/
├── runs/pureP_hit0_c1~c8/     # R4 0% 前缀纯P
├── runs/pureD_auto/           # R2 99% 前缀纯D @1024
├── cmds/                      # 精确命令行 + serve_cmds.literal.txt
└── REPORT_pd_ration_110k.md   # 报告存档
```
