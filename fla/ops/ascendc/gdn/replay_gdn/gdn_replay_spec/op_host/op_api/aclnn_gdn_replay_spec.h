/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef OP_API_ACLNN_GDN_REPLAY_SPEC_H
#define OP_API_ACLNN_GDN_REPLAY_SPEC_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief GdnReplaySpec first stage: computes the workspace size and builds the executor.
 * @param [in] query: [T, H, K] bfloat16.
 * @param [in] key: [T, H, K] bfloat16.
 * @param [in] value: [T, HV, V] bfloat16.
 * @param [in] a: [T, HV] bfloat16.
 * @param [in] b: [T, HV] bfloat16.
 * @param [in] aLog: [HV] float32.
 * @param [in] dtBias: [HV] float32.
 * @param [in] h0: [N, HV, V, K] float32 or bfloat16.
 * @param [in] queryStartLoc: [B+1] int32.
 * @param [in] ssmStateIndices: [B] int32.
 * @param [in] scale: query scale.
 * @param [in] softplusThreshold: softplus linearisation threshold.
 * @param [in] useQkL2norm: whether to L2-normalise q/k in kernel.
 * @param [in] nullBlockId: upper bound of a null state slot.
 * @param [out] out: [T, HV, V] bfloat16.
 */
ACLNN_API aclnnStatus aclnnGdnReplaySpecGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *a, const aclTensor *b,
    const aclTensor *aLog, const aclTensor *dtBias, const aclTensor *h0, const aclTensor *queryStartLoc,
    const aclTensor *ssmStateIndices, double scale, double softplusThreshold, bool useQkL2norm,
    int64_t nullBlockId, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnGdnReplaySpec(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                         aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_ACLNN_GDN_REPLAY_SPEC_H
