# GdnReplaySpec

`GdnReplaySpec` 是 GDN ReplaySSM 推测解码 verify 阶段的 AscendC 算子，只实现
`has_history == false` 的路径：从只读 checkpoint `h0` 出发执行门控 delta-rule 递推，
输出 verify 注意力结果 `o`，不读取 `d_cache/k_cache/g_cache`，也不写回任何 cache。

- 算法域：`linear_attention`
- 目标 SoC：`ascend950`（Ascend 950PR/Ascend 950DT）
- 入口：`aclnnGdnReplaySpecGetWorkspaceSize` / `aclnnGdnReplaySpec`
- 参考：`operators/gdn_replay_spec/reference/reference.py`

## 数学语义

对每个请求 $n$（`query_start_loc[n] <= i < query_start_loc[n+1]`，长度 $S \le 8$）：

$$
g_i = -\exp(A\_log[h_v])\cdot\operatorname{softplus}(a_i + dt\_bias[h_v]),\quad
\beta_i=\sigma(b_i)
$$

$$
\hat q_i=\frac{q_i}{\sqrt{\lVert q_i\rVert^2+10^{-6}}},\quad
\hat k_i=\frac{k_i}{\sqrt{\lVert k_i\rVert^2+10^{-6}}}
$$

$$
H\leftarrow e^{g_i}H,\quad
d_i=\beta_i\left(v_i-e^{g_i}H\hat k_i\right),\quad
H\leftarrow H+d_i\hat k_i^\top,\quad
o_i=H\left(\text{scale}\cdot\hat q_i\right)
$$

其中初始状态 $H=h_0[\text{ssm\_state\_indices}[n],h_v]$。该递推与 Triton chunked
公式（`hw_q/hw_k/A/T/R/D/F`）数学等价，`reference/reference.py` 同时提供两者做交叉校验。
`ssm_state_indices[n] <= null_block_id` 的请求输出全 0。

## 目录

| 路径 | 说明 |
| --- | --- |
| `op_host/gdn_replay_spec_def.cpp` | OpDef：10 输入 / 1 输出 / 4 属性 |
| `op_host/gdn_replay_spec_tiling.cpp` | 形状校验、UB 预算与 tiling key |
| `op_host/gdn_replay_spec_infershape.cpp` | `out` shape/dtype 推导 |
| `op_host/op_api/` | L0 与 aclnn 两段式接口 |
| `op_kernel/gdn_replay_spec.cpp` | kernel 入口（按 h0 dtype 模板化） |
| `op_kernel/arch35/gdn_replay_spec.h` | Ascend 950 向量 kernel |

## 构建

```bash
D=$(pwd)
PATH=/tmp/opencode/bin:$PATH FLA_NPU_DISABLE_PTH=1 bash build.sh --pkg --soc=ascend950 --ops=gdn_replay_spec -j8
```

## 支持范围

- `K = V = 128`，`H > 0`，`HV % H == 0`，`HV <= 256`。
- `q/k/v/a/b/o` 为 BF16，`a_log/dt_bias` 为 FP32，`h0` 为 FP32 或 BF16。
- packed varlen，每请求有效长度 `0 <= S <= 8`。
- 默认开启 kernel 内 Q/K L2 归一化；`use_qk_l2norm_in_kernel=false` 时跳过。

## 验证

- CPU 标杆：`python3 operators/gdn_replay_spec/reference/reference.py`（函数 `run_reference`）。
  `run_reference` 与 `run_reference_recurrence` 在 FP64 下逐元素一致。
- 设备精度：`tests/atk/gdn_replay_spec/` 提供 49 条 ATK 用例（`GRSS-P001`-`GRSS-P049`），
  在 ascend950 上全部通过；BF16 输出最大绝对误差 `1.6e-5`、最大相对误差 `7.8e-3`，多条用例逐位一致。
- 构建：`--soc=ascend950 --ops=gdn_replay_spec` 构建成功；算子源码在 `-Werror` 下无告警
  （构建日志中的告警仅来自 `third_party/ascend_protobuf` 与 `__FILE__` 宏重定义）。
- 测试入口：

```bash
python3 tests/atk/gdn_replay_spec/gen_gdn_replay_spec.py --summary
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950
```

- 设计与实现细节见 `docs/design.md`，接口见 `docs/api.md`。
