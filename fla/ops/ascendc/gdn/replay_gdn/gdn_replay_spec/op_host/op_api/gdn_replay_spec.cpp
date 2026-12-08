/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Adapted for flash-linear-attention-npu by Tianjin University.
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
#include "gdn_replay_spec.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GdnReplaySpec);

const aclTensor *GdnReplaySpec(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                               const aclTensor *a, const aclTensor *b, const aclTensor *aLog,
                               const aclTensor *dtBias, const aclTensor *h0, const aclTensor *queryStartLoc,
                               const aclTensor *ssmStateIndices, float scale, float softplusThreshold,
                               bool useQkL2norm, int64_t nullBlockId, aclOpExecutor *executor)
{
    L0_DFX(GdnReplaySpec, query, key, value, a, b, aLog, dtBias, h0, queryStartLoc, ssmStateIndices, scale,
           softplusThreshold, useQkL2norm, nullBlockId);

    DataType outType = DataType::DT_BF16;
    Format format = Format::FORMAT_ND;
    auto out = executor->AllocTensor(outType, format, format);
    OP_CHECK(out != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "out AllocTensor failed."), return nullptr);

    auto ret = INFER_SHAPE(
        GdnReplaySpec,
        OP_INPUT(query, key, value, a, b, aLog, dtBias, h0, queryStartLoc, ssmStateIndices),
        OP_OUTPUT(out), OP_ATTR(scale, softplusThreshold, useQkL2norm, nullBlockId));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return nullptr, "GdnReplaySpec InferShape failed.");

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GdnReplaySpec,
        OP_INPUT(query, key, value, a, b, aLog, dtBias, h0, queryStartLoc, ssmStateIndices),
        OP_OUTPUT(out), OP_ATTR(scale, softplusThreshold, useQkL2norm, nullBlockId));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                         "GdnReplaySpec ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return out;
}
} // namespace l0op
