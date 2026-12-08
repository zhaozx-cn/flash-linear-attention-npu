# GdnReplaySpec 方案设计

## 1. 范围与契约

接口契约见 `docs/api.md`。本设计只覆盖 `has_history == false` 的 verify 输出：

- 输入 10 个：`query, key, value, a, b, a_log, dt_bias, h0, query_start_loc, ssm_state_indices`。
- 输出 1 个：`out = [T, HV, V]` BF16。
- 不读取 `d_cache/k_cache/g_cache`，不写 cache，不输出 final state。
- `K = V = 128`，单请求窗口 `S <= 8`。

## 2. 计算重写

chunked 公式（Triton 参考）与逐 token 递推等价：

```
H_i = exp(g_i) * H_{i-1}
d_i = beta_i * (v_i - H_i k_i)
H_i = H_i + d_i k_i^T
o_i = H_i (scale * q_i)
```

因此 kernel 直接实现递推，避免 `(I+A)^{-1}`、`T` 矩阵求逆与 `[S,S]` 中间矩阵。

## 3. Stage 划分（Ascend 950 / arch35）

| Stage | 内容 | 数据位置 |
| --- | --- | --- |
| S1 | 一次请求内加载 `a/b[a0:a1]`（连续 `[S,HV]` 展平）、`dt_bias`、`a_log` | GM → UB |
| S2 | `x=a+dt_bias`；数值稳定 softplus；`g=-exp(a_log)*softplus`；`gama=exp(g)`；`beta=sigmoid(b)` | UB 向量 |
| S3 | 加载当前 head 的 `q/k/v`，Cast 到 FP32 | GM → UB |
| S4 | 对 `q/k` 逐行 L2 归一化；`q *= scale` | UB 向量 |
| S5 | 按 `vStep=64` 分块加载 `h0[slot, head, v0:v0+64, :]` 到 FP32 | GM → UB |
| S6 | 逐 token：`H*=gama`，`H·k`，`d=beta*(v-Hk)`，`H+=d⊗k`，`H·q` | UB 向量 |
| S7 | 输出 `o[token, head, v0:v0+64]` | UB → GM |

`gama/beta` 只依赖 `(token, head)`，在 S2 一次算完整请求所有 head，S6 按
`gama[(i-a0)*HV+head]` 取值。

`ssm_state_indices[request] <= null_block_id` 时：把本 head 状态清零、`beta=0`、
`gama=1`，递推自然输出全 0，无需单独清零输出。

## 4. 任务映射

- 任务单元：`request * HV + head`，按 `% blockDim` 轮转分配给 AIV。
- 每个 task 内 `vStep=64` 切分 V 维，共 2 个 V 分块。
- 同一请求的 S2 只在该 block 至少拥有一个 head 时执行一次。

## 5. 片上缓冲

- `qIn/kIn/vIn`：`[8,128]` BF16 队列。
- `aIn/bIn`：`[8,HV]` BF16 队列。
- `biasIn`：`dt_bias` 与 `a_log` 各 `[HV]` FP32。
- `stateIn`：`[64,128]` h0 分块（FP32/BF16）。
- `attnOut`：`[64]` BF16。
- `tmpBuff`：`q/k/v` FP32、`state` FP32、`a/b/gama/beta`、softplus 标量临时。
- UB 预算在 op_host 中按 `Align32` 计算，`ubRestBytes` 精确等于 `tmpBuff` 大小，
  `vStep` 固定 64，预算不足时 op_host 报错。

## 6. 精度策略

- S2/S4/S6 全部 FP32 计算，仅输入 Cast 和输出 Cast 使用 BF16。
- softplus 使用 `max(x,0)+log1p(exp(-|x|))` 的数值稳定形式，并用
  `log1p(u)=ln(1+u)+(u-((1+u)-1))/(1+u)` 修正，避免小门控时相对误差放大。
- 归一化 `rstd=1/sqrt(sum(x^2)+1e-6)`，与 Triton 参考一致。
- 标杆：`operators/gdn_replay_spec/reference/reference.py`，FP64 递推与 FP64 chunked
  互相校验为 0 误差。

## 7. 已知边界

- `S > 8`、`K/V != 128`、`HV % H != 0`、`query_start_loc` 越界/非单调、
  `ssm_state_indices` 越界由 op_host 拒绝。
- 仅支持 `ascend950`；未实现 A2/A3 分支。
- 不实现 `has_history == true`、flush/fold 与 cache 写回。

## 8. 实现要点

- 门控与 beta 在 kernel 内计算：先把 `dt_bias`、`a_log` 各一次 DMA 到 UB，并按
  `[S, HV]` 展平广播成 `dtTile_/aLogTile_`（`biasStride_` 32B 对齐），随后整块
  `[S*HV]` 向量化做 softplus / sigmoid，避免逐行标量广播。
- 输出只在 `arch35` header 实现；`op_kernel/gdn_replay_spec.cpp` 按 `h0` dtype
  实例化 `GRS<..., StateType>`，`state_dtype` 决定 tiling key。
- `stateStride0/1/2` 在 shape 解析完成后按连续布局推导（`dk`,
  `dv*dk`, `nv*dv*dk`），不依赖可空的输入 stride 元信息。
- h0 分块预取：先 `PrefetchState` 下一块，再 `LoadPrefetchedState` 当前块，
  V 维按 `vStep=64` 两级流水。

## 9. 验证记录

- 构建：`--soc=ascend950 --ops=gdn_replay_spec` 构建成功；算子源码在 `-Werror` 下无告警
  （构建日志中的告警只来自 `third_party/ascend_protobuf` 和 `__FILE__` 宏重定义）。
- CPU 标杆：`reference/reference.py` 的 chunked 公式与逐 token 递推在 FP64 下
  逐元素一致（最大绝对差 0）。
- 设备精度：
  - `tests/atk/gdn_replay_spec/` 49 条 ATK 用例（FP32/BF16 state、`S=0..8`、
    varlen、GQA、空块/`null_block_id`、非连续视图、关闭 L2、数值极值、复合布局）
    在 ascend950 上全部通过；BF16 输出最大绝对误差 `1.6e-5`、最大相对误差 `7.8e-3`，多条用例逐位一致。
  - 补充探针覆盖 `B=8,HV=16`、`H=8,HV=16` 等较大形状，结论一致。
- 已修复：首次上板 MTE 非对齐访问（`dt_bias/a_log` tile 步长补齐 32B）、
  `stateStride` 早于 shape 解析导致 GM 越界（改为 shape 解析后推导）。
