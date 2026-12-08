/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/gdn_replay_spec.h"
#else
#include "gdn_replay_spec.h"
#endif
#include "gdn_replay_spec_tiling_data.h"

using namespace AscendC;
using namespace GdnReplaySpec;

namespace GdnReplaySpec {

template <int D_T>
struct GRSDTypeTraits;

template <>
struct GRSDTypeTraits<GRS_TPL_BF16> {
    using type = bfloat16_t;
};

template <>
struct GRSDTypeTraits<GRS_TPL_FP32> {
    using type = float;
};

} // namespace GdnReplaySpec

#ifndef TORCH_MODE
template <int D_T_STATE>
__global__ __aicore__ void gdn_replay_spec(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR a, GM_ADDR b,
                                           GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initState, GM_ADDR queryStartLoc,
                                           GM_ADDR ssmStateIndices, GM_ADDR out, GM_ADDR workspaceGM,
                                           GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(GdnReplaySpecTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    using StateType = typename GRSDTypeTraits<D_T_STATE>::type;
    GRS<bfloat16_t, bfloat16_t, StateType> op(&tilingData);
    GdnReplaySpecInitParams initParams{query, key, value, a, b, aLog, dtBias, initState,
                                       queryStartLoc, ssmStateIndices, out};
    op.Init(initParams, &pipe);
    op.Process();
}
#endif
