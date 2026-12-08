/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec_tiling.cpp
 * \brief
 */
#include "gdn_replay_spec_tiling.h"

#include "tiling_base/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "err/ops_err.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>

namespace optiling {

REGISTER_OPS_TILING_TEMPLATE(GdnReplaySpec, GdnReplaySpecTiling, 0);

const size_t QUERY_INDEX = 0;
const size_t KEY_INDEX = 1;
const size_t VALUE_INDEX = 2;
const size_t A_INDEX = 3;
const size_t B_INDEX = 4;
const size_t ALOG_INDEX = 5;
const size_t DTBIAS_INDEX = 6;
const size_t STATE_INDEX = 7;
const size_t QSL_INDEX = 8;
const size_t SSM_INDEX = 9;

void GdnReplaySpecTiling::InitCompileInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context_->GetNodeName(), "platformInfoPtr is null");
        return;
    }
    const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo_.aivNum == 0) {
        OP_LOGE(context_->GetNodeName(), "aivNum is 0");
    }
    tilingData_.vectorCoreNum = static_cast<uint32_t>(compileInfo_.aivNum);
}

GdnReplaySpecTilingContext GdnReplaySpecTiling::BuildProcessorContext() const
{
    GdnReplaySpecTilingContext ctx;
    ctx.nodeName = context_->GetNodeName();
    ctx.queryShape = &context_->GetInputShape(QUERY_INDEX)->GetOriginShape();
    ctx.keyShape = &context_->GetInputShape(KEY_INDEX)->GetOriginShape();
    ctx.valueShape = &context_->GetInputShape(VALUE_INDEX)->GetOriginShape();
    ctx.aShape = &context_->GetInputShape(A_INDEX)->GetOriginShape();
    ctx.bShape = &context_->GetInputShape(B_INDEX)->GetOriginShape();
    ctx.aLogShape = &context_->GetInputShape(ALOG_INDEX)->GetOriginShape();
    ctx.dtBiasShape = &context_->GetInputShape(DTBIAS_INDEX)->GetOriginShape();
    ctx.stateShape = &context_->GetInputShape(STATE_INDEX)->GetOriginShape();
    ctx.queryStartLocShape = &context_->GetInputShape(QSL_INDEX)->GetOriginShape();
    ctx.ssmStateShape = &context_->GetInputShape(SSM_INDEX)->GetOriginShape();
    ctx.aivNum = compileInfo_.aivNum;
    ctx.ubSize = compileInfo_.ubSize;
    ctx.stateDtype = context_->GetInputDesc(STATE_INDEX)->GetDataType();
    return ctx;
}

ge::graphStatus GdnReplaySpecTiling::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid context."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(AnalyzeDtype() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid dtypes."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid attrs."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(AnalyzeFormat() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid format."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::DoOpTiling()
{
    GdnReplaySpecTilingProcessor processor(BuildProcessorContext());
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    OP_CHECK_IF(processor.Process(tilingData_, blockDim, workspaceSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(inputParams_.opName, "tiling process failed."), return ge::GRAPH_FAILED);
    inputParams_.usedCoreNum = blockDim;
    tilingData_.vectorCoreNum = blockDim;
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::DoLibApiTiling()
{
    const auto stateDtype = context_->GetInputDesc(STATE_INDEX)->GetDataType();
    const uint64_t stateDtypeKey = stateDtype == ge::DT_FLOAT ? GRS_TPL_FP32 : GRS_TPL_BF16;
    tilingKey_ = GET_TPL_TILING_KEY(stateDtypeKey);
    return ge::GRAPH_SUCCESS;
}

uint64_t GdnReplaySpecTiling::GetTilingKey() const
{
    return tilingKey_;
}

ge::graphStatus GdnReplaySpecTiling::GetWorkspaceSize()
{
    workspaceSize_ = static_cast<int64_t>(GRS_SYS_WORKSPACE_SIZE);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::PostTiling()
{
    context_->SetBlockDim(tilingData_.vectorCoreNum);
    auto tilingDataSize = sizeof(GdnReplaySpecTilingData);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void *>(&tilingData_), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "workspaces is null"),
                return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::CheckContext()
{
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(QUERY_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(QUERY_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(KEY_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(KEY_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(VALUE_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(VALUE_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(A_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(A_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(B_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(B_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(ALOG_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(ALOG_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(DTBIAS_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(DTBIAS_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(STATE_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(STATE_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(QSL_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(QSL_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(SSM_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(SSM_INDEX));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::AnalyzeDtype()
{
    auto q = context_->GetInputDesc(QUERY_INDEX)->GetDataType();
    auto k = context_->GetInputDesc(KEY_INDEX)->GetDataType();
    auto v = context_->GetInputDesc(VALUE_INDEX)->GetDataType();
    auto a = context_->GetInputDesc(A_INDEX)->GetDataType();
    auto b = context_->GetInputDesc(B_INDEX)->GetDataType();
    auto alog = context_->GetInputDesc(ALOG_INDEX)->GetDataType();
    auto dtb = context_->GetInputDesc(DTBIAS_INDEX)->GetDataType();
    auto h0 = context_->GetInputDesc(STATE_INDEX)->GetDataType();
    auto qsl = context_->GetInputDesc(QSL_INDEX)->GetDataType();
    auto idx = context_->GetInputDesc(SSM_INDEX)->GetDataType();
    OP_CHECK_IF(q != ge::DT_BF16 || k != ge::DT_BF16 || v != ge::DT_BF16 || a != ge::DT_BF16 ||
                    b != ge::DT_BF16 || alog != ge::DT_FLOAT || dtb != ge::DT_FLOAT ||
                    (h0 != ge::DT_FLOAT && h0 != ge::DT_BF16) || qsl != ge::DT_INT32 || idx != ge::DT_INT32,
                OP_LOGE(context_->GetNodeName(), "unsupported dtype combination"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GdnReplaySpecTiling::GetAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "attrs is null"), return ge::GRAPH_FAILED);
    const float *scalePtr = attrs->GetAttrPointer<float>(0);
    float scale = (scalePtr == nullptr) ? 1.0f : *scalePtr;
    OP_CHECK_IF(!std::isfinite(scale), OP_LOGE(context_->GetNodeName(), "scale must be finite"),
                return ge::GRAPH_FAILED);
    tilingData_.scale = scale;

    const float *spPtr = attrs->GetAttrPointer<float>(1);
    tilingData_.softplusThreshold = (spPtr == nullptr) ? 20.0f : *spPtr;

    const bool *l2Ptr = attrs->GetAttrPointer<bool>(2);
    tilingData_.useQkL2norm = (l2Ptr == nullptr || *l2Ptr) ? 1U : 0U;

    const int64_t *nullPtr = attrs->GetAttrPointer<int64_t>(3);
    tilingData_.nullBlockId = (nullPtr == nullptr) ? 0U : static_cast<uint32_t>(*nullPtr);
    return ge::GRAPH_SUCCESS;
}

bool GdnReplaySpecTiling::CheckFormat(ge::Format format, const std::string &desc)
{
    if (format == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGE(context_->GetNodeName(), "%s format does not support NZ", desc.c_str());
        return false;
    }
    return true;
}

ge::graphStatus GdnReplaySpecTiling::AnalyzeFormat()
{
    if (!CheckFormat(context_->GetInputDesc(QUERY_INDEX)->GetStorageFormat(), "query") ||
        !CheckFormat(context_->GetInputDesc(KEY_INDEX)->GetStorageFormat(), "key") ||
        !CheckFormat(context_->GetInputDesc(VALUE_INDEX)->GetStorageFormat(), "value") ||
        !CheckFormat(context_->GetInputDesc(A_INDEX)->GetStorageFormat(), "a") ||
        !CheckFormat(context_->GetInputDesc(B_INDEX)->GetStorageFormat(), "b") ||
        !CheckFormat(context_->GetInputDesc(STATE_INDEX)->GetStorageFormat(), "h0")) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void GdnReplaySpecTiling::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "vectorCoreNum: [%u]", tilingData_.vectorCoreNum);
    OP_LOGD(context_->GetNodeName(), "ubRestBytes: [%u]", tilingData_.ubRestBytes);
    OP_LOGD(context_->GetNodeName(), "t: [%u], nk: [%u], dk: [%u], nv: [%u], dv: [%u], b: [%u]",
            tilingData_.t, tilingData_.nk, tilingData_.dk, tilingData_.nv, tilingData_.dv, tilingData_.b);
    OP_LOGD(context_->GetNodeName(), "vStep: [%u], scale: [%f], softplus: [%f], l2: [%u], null: [%u]",
            tilingData_.vStep, tilingData_.scale, tilingData_.softplusThreshold, tilingData_.useQkL2norm,
            tilingData_.nullBlockId);
}

static ge::graphStatus GdnReplaySpecTilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OPS_REPORT_CUBE_INNER_ERR("GdnReplaySpec", "context is null"),
                return ge::GRAPH_FAILED);
    return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepareForGdnReplaySpec(gert::TilingParseContext *context)
{
    OP_CHECK_IF(context == nullptr, OPS_REPORT_CUBE_INNER_ERR("GdnReplaySpec", "context is null"),
                return ge::GRAPH_FAILED);
    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<GdnReplaySpecCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "compileInfoPtr is null"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GdnReplaySpec)
    .Tiling(GdnReplaySpecTilingFunc)
    .TilingParse<GdnReplaySpecCompileInfo>(TilingPrepareForGdnReplaySpec);
} // namespace optiling
