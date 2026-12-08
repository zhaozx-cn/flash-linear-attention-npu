/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec_struct.h
 * \brief Plain tiling struct shared by aclnn tiling and fast kernel launch.
 */

#ifndef GDN_REPLAY_SPEC_STRUCT_H
#define GDN_REPLAY_SPEC_STRUCT_H

#include <cstdint>

#ifndef TORCH_MODE
#include "ascendc/host_api/tiling/template_argument.h"
#endif

namespace GdnReplaySpec {

#define GRS_TPL_BF16 10
#define GRS_TPL_FP32 30

#ifndef TORCH_MODE
ASCENDC_TPL_ARGS_DECL(GdnReplaySpec,
    ASCENDC_TPL_DTYPE_DECL(D_T_STATE, GRS_TPL_BF16, GRS_TPL_FP32),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(D_T_STATE, GRS_TPL_BF16),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(D_T_STATE, GRS_TPL_FP32),
    ),
);
#endif

#pragma pack(push, 8)
struct alignas(8) GdnReplaySpecTilingData {
    uint32_t vectorCoreNum;
    uint32_t ubRestBytes;
    uint32_t t;
    uint32_t nk;
    uint32_t dk;
    uint32_t nv;
    uint32_t dv;
    uint32_t b;
    uint32_t vStep;
    float scale;
    float softplusThreshold;
    uint32_t useQkL2norm;
    uint32_t nullBlockId;
    uint32_t stateStride0;
    uint32_t stateStride1;
    uint32_t stateStride2;
};
#pragma pack(pop)

} // namespace GdnReplaySpec

#endif // GDN_REPLAY_SPEC_STRUCT_H
