# GdnReplaySpec 接口契约

- 算子名称：`GdnReplaySpec`
- Python 入口：`fla_npu.ops.ascendc.gdn_replay_spec`
- ACLNN 入口：`aclnnGdnReplaySpecGetWorkspaceSize` / `aclnnGdnReplaySpec`
- 算法域：`algorithm_family=linear_attention`
- 工作流：`workflow_id=catlass-linear-attention-v1`
- 目标架构：`ascend950`（Ascend 950PR/Ascend 950DT）
- 参考资料：用户提供的 `replay.txt` 中 `gdn_replayssm_spec_circular_kernel` 的 Triton 实现及公式
- 本次范围：**只实现 `has_history == false` 的 verify 输出路径**。即不读取 `d_cache/k_cache/g_cache`
  历史，不执行 flush/fold 分支；带历史重放、flush fold 和缓存读写副作用不在本次接口内。

## 接口签名

### Python

```python
def npu_gdn_replay_spec(
    q: torch.Tensor,                 # [T, H, K]   BF16
    k: torch.Tensor,                 # [T, H, K]   BF16
    v: torch.Tensor,                 # [T, HV, V]  BF16
    a: torch.Tensor,                 # [T, HV]     BF16
    b: torch.Tensor,                 # [T, HV]     BF16
    a_log: torch.Tensor,             # [HV]        FP32
    dt_bias: torch.Tensor,           # [HV]        FP32
    h0: torch.Tensor,                # [N, HV, V, K] FP32 或 BF16
    query_start_loc: torch.Tensor,   # [B+1]       INT32
    ssm_state_indices: torch.Tensor, # [B]         INT32
    scale: float,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
) -> torch.Tensor:                   # [T, HV, V]  BF16
```

`T` 为 packed token 总数，`B` 为请求数，`H` 为 key head 数，`HV` 为 value head 数，
`K` 为 key 维度，`V` 为 value 维度，`N` 为 checkpoint 槽位数。

### ACLNN

```cpp
aclnnStatus aclnnGdnReplaySpecGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *a,
    const aclTensor *b,
    const aclTensor *aLog,
    const aclTensor *dtBias,
    const aclTensor *h0,
    const aclTensor *queryStartLoc,
    const aclTensor *ssmStateIndices,
    double scale,
    double softplusThreshold,
    bool useQkL2normInKernel,
    int64_t nullBlockId,
    aclTensor *o,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnGdnReplaySpec(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 参数

| 参数 | 方向 | 必选 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- | --- |
| `q` | 输入 | 是 | `[T, H, K]` | BF16 | 查询；`K` 维连续 |
| `k` | 输入 | 是 | `[T, H, K]` | BF16 | 键；`K` 维连续 |
| `v` | 输入 | 是 | `[T, HV, V]` | BF16 | 值；`V` 维连续 |
| `a` | 输入 | 是 | `[T, HV]` | BF16 | softplus 门控原始输入 |
| `b` | 输入 | 是 | `[T, HV]` | BF16 | beta 原始输入 |
| `a_log` | 输入 | 是 | `[HV]` | FP32 | 门控尺度，`A_log` |
| `dt_bias` | 输入 | 是 | `[HV]` | FP32 | 门控偏置 |
| `h0` | 输入 | 是 | `[N, HV, V, K]` | FP32/BF16 | 只读 checkpoint；`K` 维连续 |
| `query_start_loc` | 输入 | 是 | `[B+1]` | INT32 | packed 累计 token 偏移，单调不降 |
| `ssm_state_indices` | 输入 | 是 | `[B]` | INT32 | 每个请求使用的 checkpoint 槽位 |
| `scale` | 属性 | 是 | 标量 | float | 乘到 Query 上的缩放 |
| `softplus_threshold` | 属性 | 否 | 标量 | float | softplus 线性化阈值，默认 `20.0` |
| `use_qk_l2norm_in_kernel` | 属性 | 否 | 标量 | bool | 是否在 kernel 内做 Q/K L2 归一化，默认 `true` |
| `null_block_id` | 属性 | 否 | 标量 | int64 | 空槽位上界；`ssm_state_indices[n] <= null_block_id` 时输出 0，默认 `0` |
| `o` | 输出 | 是 | `[T, HV, V]` | BF16 | verify 注意力输出 |

### 数学语义

对每个请求 $n$，令 $b_n$ 为 `query_start_loc[n]`，$e_n$ 为 `query_start_loc[n+1]`，
$S=e_n-b_n$，$i_h=\lfloor h_v / (H_V/H)\rfloor$。若 `ssm_state_indices[n] <= null_block_id`，
该请求所有输出写 0。否则从 $H_0 = h_0[\text{ssm\_state\_indices}[n], h_v]$（形状 $V\times K$）开始：

1. 门控与 beta：

$$
g_i = -\exp(A\_log[h_v])\cdot \operatorname{softplus}(a[b_n+i,h_v]+dt\_bias[h_v]),\qquad
\beta_i = \operatorname{sigmoid}(b[b_n+i,h_v])
$$

$$
\operatorname{softplus}(x)=
\begin{cases}
\log(1+e^{x}), & x \le \text{softplus\_threshold}\\
x, & x > \text{softplus\_threshold}
\end{cases}
$$

2. Q/K 归一化（`use_qk_l2norm_in_kernel=true` 时）：

$$
\hat q_i = \frac{q[b_n+i,i_h]}{\sqrt{\lVert q[b_n+i,i_h]\rVert_2^2+10^{-6}}},\qquad
\hat k_i = \frac{k[b_n+i,i_h]}{\sqrt{\lVert k[b_n+i,i_h]\rVert_2^2+10^{-6}}}
$$

关闭归一化时 $\hat q_i=q[b_n+i,i_h]$、$\hat k_i=k[b_n+i,i_h]$。查询统一乘缩放：
$q'_i=\text{scale}\cdot\hat q_i$。

3. 递推状态与输出（$i=0,\dots,S-1$）：

$$
H \leftarrow \exp(g_i)\,H
$$

$$
d_i = \beta_i\left(v[b_n+i,h_v] - \exp(g_i)\,H\hat k_i\right)
$$

$$
H \leftarrow H + d_i\,\hat k_i^{\top}
$$

$$
o[b_n+i,h_v] = H\,q'_i
$$

上述递推与用户 Triton 实现中 `has_history=false` 的块内公式数学等价：
`hw_q = H0 q'`、`hw_k = H0 k̂`、`A_ij = β_i exp(G_i-G_j) k̂_i·k̂_j (i>j)`、
`T=(I+A)^{-1}`、`R = β(v-exp(G)hw_k)`、`D = R T^T`、
`F_ij = exp(G_j-G_i) k̂_i·q'_j (i≤j)`、`O = exp(G)hw_q + D F`。
本次实现采用递推等价式，计算顺序在 `reference/reference.md` 中登记。

## 支持范围

- SoC：`ascend950`（Ascend 950PR/Ascend 950DT）。
- 维度：`K = V = 128`；`H > 0`；`HV > 0` 且 `HV % H == 0`；`HV <= 256`。
- 序列：packed varlen；每个请求的有效长度 `0 <= S <= 8`（推测解码 draft 窗口）。
- `h0`：`N` 个只读槽位；`ssm_state_indices[n]` 必须在 `[0, N)` 内。
- dtype：`q/k/v/a/b/o` 为 BF16；`a_log/dt_bias` 为 FP32；`h0` 为 FP32 或 BF16。
- 布局：`q/k` 为 token-major、head-major、`K` 连续；`v/o` 为 token-major、head-major、`V` 连续；
  支持由 `stride(0)` 表达的非连续 token/head 步长。
- `query_start_loc` 必须单调不降，`query_start_loc[0] >= 0`，`query_start_loc[B] <= T`；
  无效前缀不写输出。
- 不读取 `d_cache/k_cache/g_cache`，因此本算子不覆盖 `has_history == true`、flush fold、
  commit 或 cache 写回语义。
- 用户 workspace 上限：未指定。

## 边界行为

| 场景 | 行为 |
| --- | --- |
| 某请求 `S == 0` | 不写该请求任何输出 |
| `ssm_state_indices[n] <= null_block_id` | 该请求 `[b_n,e_n)` 的输出写 0 |
| `S > 8` | op_host 校验失败并报错 |
| `query_start_loc` 非单调或越界 | op_host 校验失败并报错 |
| `HV % H != 0` 或 `K/V != 128` | op_host 校验失败并报错 |
| `h0` 槽位索引越界 | op_host 校验失败并报错 |
| NaN/Inf 输入 | 不做额外清洗，按 IEEE 语义传播到输出 |
| 非连续 `q/k/v/o` 的 token/head 维度 | 通过 stride 支持；`K/V` 最内维必须连续 |
| `T == 0` | op_host 校验失败并报错 |

## 主 case

- 来源：用户提供的 `replay.txt` 中 Triton 实现注释给出的 Qwen3.5 MTP 典型形状
  （`max_cache_len=16, max_spec_len=4, K=V=128, batch>=32`），本次任务确认采用该形状作为性能主 case。
- 形状：`B=32`，`S=4`，`T=128`，`H=8`，`HV=16`，`K=V=128`，`N=32`。
- dtype：`q/k/v/a/b/o=BF16`，`a_log/dt_bias=FP32`，`h0=FP32`。
- 主 case 用于 CANNBot 05 的性能必测；功能用例还覆盖 `S=1..8`、`H/HV` 比例、`h0=BF16`、
  空请求、`null_block_id` 和 `T=0`。
- 用户确认：本次任务明确要求按 `has_history=false` 场景生成 AscendC 算子，主 case 采用上述
  参考实现注释形状。
