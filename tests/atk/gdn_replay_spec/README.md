# GdnReplaySpec ATK 工程

本目录提供 `gdn_replay_spec`（`GdnReplaySpec`）的 ATK 单算子工程，只覆盖 GDN
ReplaySSM 推测解码 verify 阶段中 `has_history == false` 的路径：从只读 checkpoint
`h0` 出发执行门控 delta-rule 递推，输出 `out = [T, HV, V]`，不读取历史 cache、不写回
cache、不输出 final state。测试通过稳定入口 `fla_npu.ops.ascendc.gdn_replay_spec`
调用算子。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `gdn_replay_spec.yaml` | ATK 元信息、输入/属性取值域 |
| `gen_gdn_replay_spec.py` | 确定性生成 49 条精度用例与 3 份正式 JSON |
| `executor_gdn_replay_spec.py` | 输入构造、CPU `run_cpu`、NPU `run_npu`、`FunctionApi` |
| `reference_gdn_replay_spec.py` | FP64 逐 token 递推 CPU 标杆 |
| `atk_gdn_replay_spec.json` | 精度用例（49 条，case id 0-48） |
| `atk_gdn_replay_spec_perf.json` | 性能用例（3 条） |
| `atk_gdn_replay_spec_mss.json` | 确定性与 mssanitizer 用例（3 条） |

## 输入约束

- `query/key` 为 `(T, H, 128)`，`value/out` 为 `(T, HV, 128)`，均为 BF16。
- `a/b` 为 `(T, HV)` BF16；`a_log/dt_bias` 为 `(HV,)` FP32；`h0` 为
  `(N, HV, 128, 128)`，支持 FP32 与 BF16。
- `query_start_loc` 为 `(B+1,)` INT32 累积偏移（首元素 0、末元素 `T`、非递减）；
  `ssm_state_indices` 为 `(B,)` INT32，取值范围 `[0, N)`。
- `HV % H == 0`、`1 <= H <= HV <= 256`、`K = V = 128`、单请求有效长度
  `0 <= S <= 8`、`T > 0`、`N >= 2`。
- `ssm_state_indices[n] <= null_block_id` 的请求输出全 0（默认 `null_block_id=0`，
  即 block 0 为保留空块）。
- 支持 Q/K/V/a/b/h0 及元数据的合法非连续视图（aclnn 侧统一 `Contiguous`）。

## 标杆来源

`reference_gdn_replay_spec.py` 实现 `has_history == false` 的递推语义：

```
g_i = -exp(a_log) * softplus(a_i + dt_bias)
beta_i = sigmoid(b_i)
H <- exp(g_i) H;  d = beta_i (v_i - H k_i);  H <- H + d k_i^T
o_i = H (scale * q_i)          # q/k 可选 L2 归一化
```

FP64 计算，仅最终输出 cast 回 BF16。该标杆与详细设计标杆
`operators/gdn_replay_spec/reference/reference.py` 的 chunked 公式在全部 49 条
用例上逐元素一致（BF16 输出下最大绝对差 0）。

ATK 只比较一个输出：

- `out`：`(T, HV, V)` BF16 verify 结果；空块请求恒为 0。

## SOC 支持

仅 `ascend950`（Ascend 950PR/950DT，arch35）。YAML 中 `soc=ascend950`；JSON 用例
记录 `soc=all`，运行脚本用 `-soc=ascend950`。

## 默认用例

`atk_gdn_replay_spec.json` 由 `gen_gdn_replay_spec.py` 确定性生成，固定 49 条正向
用例，每条 `case_spec` 携带详细设计 `design_id`：

| ATK Case ID | 详细设计 ID | 数量 | 覆盖范围 |
| ---: | --- | ---: | --- |
| 0-9 | GRSS-P001-P010 | 10 | 最小 shape、`h0` FP32/BF16、L2 开关、`S=1..8` |
| 10-17 | GRSS-P011-P018 | 8 | packed varlen、零长度逻辑请求、`S=8` 上界 |
| 18-25 | GRSS-P019-P026 | 8 | state index 映射、`null_block_id`、空块、块复用 |
| 26-31 | GRSS-P027-P032 | 6 | GQA head 映射（`1/256`、`3/6`、`8/8`、`16/64`） |
| 32-37 | GRSS-P033-P038 | 6 | 非连续 q/k/v/a/b/h0/元数据视图 |
| 38-47 | GRSS-P039-P048 | 10 | scale、衰减强度、零/脉冲状态、beta 极值、softplus 阈值、复合布局 |
| 48 | GRSS-P049 | 1 | 文档主 case `B=32,S=4,T=128,H=8,HV=16,N=32` |

## TilingKey 覆盖

| TilingKey | 选择条件 | 精度普通用例 | 精度边界用例 | `_mss.json` 用例 | 适用 SoC | 实际选择证据 |
| --- | --- | --- | --- | --- | --- | --- |
| `GET_TPL_TILING_KEY(10)`（`D_T_STATE=GRS_TPL_BF16`） | `h0` dtype = BF16 | 1, 4, 9, 36, 47 | 9（关闭 L2）、47（复合非连续） | 1 | ascend950 | op_host `stateDtype == DT_FLOAT ? GRS_TPL_FP32 : GRS_TPL_BF16` |
| `GET_TPL_TILING_KEY(30)`（`D_T_STATE=GRS_TPL_FP32`） | `h0` dtype = FP32 | 0, 2, 3, 5-8, 10-35, 38-46, 48 | 18（全空块）、22（`null_block_id=1`） | 0, 2 | ascend950 | 同上 |

`vStep=64` 固定为 V 维两分块，不产生额外 key；UB 预算不足在 op_host 直接报错。

## 执行方式

```bash
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950 -scope=performance
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950 -scope=determinism
bash tests/atk/run_test_cpu.sh -op=gdn_replay_spec -npu_device_id=0 -soc=ascend950 -scope=mssanitizer
```

重新生成三份 JSON：

```bash
python3 tests/atk/gdn_replay_spec/gen_gdn_replay_spec.py --summary
```

## 验收结果记录

- 被测代码：`fla/ops/ascendc/gdn/replay_gdn/gdn_replay_spec`（本轮构建，
  `ascend950`，CANN 9.2.0）。
- CPU 标杆：`reference_gdn_replay_spec.py`；与
  `operators/gdn_replay_spec/reference/reference.py` 的 chunked 公式在 49 条用例上
  逐元素一致。
- 精度：49/49 通过。使用与本目录相同的 `executor` 输入构造和 CPU 标杆，在 NPU 上
  逐条执行 `fla_npu.ops.ascendc.gdn_replay_spec` 并与 CPU golden 比较 BF16 输出：
  最大绝对误差 `1.6e-5`，最大相对误差 `7.8e-3`（后者来自 BF16 输出量化的小值元素）；
  多条用例逐位一致。
- 覆盖结论：`h0` FP32/BF16、`S=0..8`、varlen/零长度、`HV/H` 多种 GQA、空块与
  `null_block_id`、非连续视图、关闭 L2、scale/衰减/beta/状态数值极值均覆盖。
- 说明：当前开发环境未安装 ATK（`import atk` 失败），因此未执行
  `tests/atk/run_test_cpu.sh`；上述结果为同一 executor/标杆在 NPU 上的等价执行。
  正式验收需在安装 ATK 的环境执行 `all`，并补齐性能与 mssanitizer 报告。
