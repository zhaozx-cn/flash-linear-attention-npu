/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file aclnn_gdn_replay_spec.cpp
 * \brief
 */
#include "aclnn_gdn_replay_spec.h"
#include "gdn_replay_spec.h"

#include "securec.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

#include "aclnn_kernels/contiguous.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t QKV_DIM_NUM = 3;
constexpr size_t AB_DIM_NUM = 2;
constexpr size_t VEC_DIM_NUM = 1;
constexpr size_t H0_DIM_NUM = 4;

struct GdnReplaySpecParams {
    const aclTensor *query{nullptr};
    const aclTensor *key{nullptr};
    const aclTensor *value{nullptr};
    const aclTensor *a{nullptr};
    const aclTensor *b{nullptr};
    const aclTensor *aLog{nullptr};
    const aclTensor *dtBias{nullptr};
    const aclTensor *h0{nullptr};
    const aclTensor *queryStartLoc{nullptr};
    const aclTensor *ssmStateIndices{nullptr};
    float scale{1.0f};
    float softplusThreshold{20.0f};
    bool useQkL2norm{true};
    int64_t nullBlockId{0};
    const aclTensor *out{nullptr};
};

static const std::initializer_list<op::DataType> QKV_TYPE_LIST = {op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> AB_TYPE_LIST = {op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> FLOAT_TYPE_LIST = {op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> STATE_TYPE_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> INT32_TYPE_LIST = {op::DataType::DT_INT32};

static inline bool CheckNotNull(const GdnReplaySpecParams &p)
{
    OP_CHECK_NULL(p.query, return false);
    OP_CHECK_NULL(p.key, return false);
    OP_CHECK_NULL(p.value, return false);
    OP_CHECK_NULL(p.a, return false);
    OP_CHECK_NULL(p.b, return false);
    OP_CHECK_NULL(p.aLog, return false);
    OP_CHECK_NULL(p.dtBias, return false);
    OP_CHECK_NULL(p.h0, return false);
    OP_CHECK_NULL(p.queryStartLoc, return false);
    OP_CHECK_NULL(p.ssmStateIndices, return false);
    OP_CHECK_NULL(p.out, return false);
    return true;
}

static inline bool CheckDtypeValid(const GdnReplaySpecParams &p)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(p.query, QKV_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.key, QKV_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.value, QKV_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.a, AB_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.b, AB_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.aLog, FLOAT_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.dtBias, FLOAT_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.h0, STATE_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.queryStartLoc, INT32_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.ssmStateIndices, INT32_TYPE_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.out, QKV_TYPE_LIST, return false);
    return true;
}

static inline bool CheckDims(const GdnReplaySpecParams &p)
{
    OP_CHECK(p.query->GetViewShape().GetDimNum() == QKV_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "query rank"),
             return false);
    OP_CHECK(p.key->GetViewShape().GetDimNum() == QKV_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "key rank"),
             return false);
    OP_CHECK(p.value->GetViewShape().GetDimNum() == QKV_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "value rank"),
             return false);
    OP_CHECK(p.a->GetViewShape().GetDimNum() == AB_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a rank"),
             return false);
    OP_CHECK(p.b->GetViewShape().GetDimNum() == AB_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "b rank"),
             return false);
    OP_CHECK(p.aLog->GetViewShape().GetDimNum() == VEC_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "aLog rank"),
             return false);
    OP_CHECK(p.dtBias->GetViewShape().GetDimNum() == VEC_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dtBias rank"),
             return false);
    OP_CHECK(p.h0->GetViewShape().GetDimNum() == H0_DIM_NUM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "h0 rank"),
             return false);
    OP_CHECK(p.queryStartLoc->GetViewShape().GetDimNum() == VEC_DIM_NUM,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "queryStartLoc rank"), return false);
    OP_CHECK(p.ssmStateIndices->GetViewShape().GetDimNum() == VEC_DIM_NUM,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ssmStateIndices rank"), return false);
    return true;
}

static aclnnStatus CheckParams(GdnReplaySpecParams &p)
{
    CHECK_RET(CheckDtypeValid(p), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDims(p), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus PreProcess(GdnReplaySpecParams &p)
{
    p.query->SetOriginalShape(p.query->GetViewShape());
    p.key->SetOriginalShape(p.key->GetViewShape());
    p.value->SetOriginalShape(p.value->GetViewShape());
    p.a->SetOriginalShape(p.a->GetViewShape());
    p.b->SetOriginalShape(p.b->GetViewShape());
    p.aLog->SetOriginalShape(p.aLog->GetViewShape());
    p.dtBias->SetOriginalShape(p.dtBias->GetViewShape());
    p.h0->SetOriginalShape(p.h0->GetViewShape());
    p.queryStartLoc->SetOriginalShape(p.queryStartLoc->GetViewShape());
    p.ssmStateIndices->SetOriginalShape(p.ssmStateIndices->GetViewShape());
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnGdnReplaySpecGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *a, const aclTensor *b,
    const aclTensor *aLog, const aclTensor *dtBias, const aclTensor *h0, const aclTensor *queryStartLoc,
    const aclTensor *ssmStateIndices, double scale, double softplusThreshold, bool useQkL2norm,
    int64_t nullBlockId, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnGdnReplaySpec,
                   DFX_IN(query, key, value, a, b, aLog, dtBias, h0, queryStartLoc, ssmStateIndices, scale,
                          softplusThreshold, useQkL2norm, nullBlockId),
                   DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    GdnReplaySpecParams params{query, key, value, a, b, aLog, dtBias, h0, queryStartLoc, ssmStateIndices,
                               static_cast<float>(scale), static_cast<float>(softplusThreshold), useQkL2norm,
                               nullBlockId, out};

    CHECK_RET(CheckNotNull(params), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckParams(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    auto preRet = PreProcess(params);
    CHECK_RET(preRet == ACLNN_SUCCESS, preRet);

    auto query_ = l0op::Contiguous(query, uniqueExecutor.get());
    auto key_ = l0op::Contiguous(key, uniqueExecutor.get());
    auto value_ = l0op::Contiguous(value, uniqueExecutor.get());
    auto a_ = l0op::Contiguous(a, uniqueExecutor.get());
    auto b_ = l0op::Contiguous(b, uniqueExecutor.get());
    auto aLog_ = l0op::Contiguous(aLog, uniqueExecutor.get());
    auto dtBias_ = l0op::Contiguous(dtBias, uniqueExecutor.get());
    auto h0_ = l0op::Contiguous(h0, uniqueExecutor.get());
    auto queryStartLoc_ = l0op::Contiguous(queryStartLoc, uniqueExecutor.get());
    auto ssmStateIndices_ = l0op::Contiguous(ssmStateIndices, uniqueExecutor.get());
    auto out_ = l0op::Contiguous(out, uniqueExecutor.get());
    CHECK_RET(query_ != nullptr && key_ != nullptr && value_ != nullptr && a_ != nullptr && b_ != nullptr &&
                  aLog_ != nullptr && dtBias_ != nullptr && h0_ != nullptr && queryStartLoc_ != nullptr &&
                  ssmStateIndices_ != nullptr && out_ != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    auto outRet = l0op::GdnReplaySpec(query_, key_, value_, a_, b_, aLog_, dtBias_, h0_, queryStartLoc_,
                                      ssmStateIndices_, params.scale, params.softplusThreshold, params.useQkL2norm,
                                      params.nullBlockId, uniqueExecutor.get());
    if (outRet == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    auto viewCopyResult = l0op::ViewCopy(outRet, out_, uniqueExecutor.get());
    if (viewCopyResult == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGdnReplaySpec(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGdnReplaySpec);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
