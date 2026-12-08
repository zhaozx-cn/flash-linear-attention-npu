/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec_infershape.cpp
 * \brief
 */
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "err/ops_err.h"

using namespace gert;
namespace ops {

const size_t VALUE_INDEX = 2;
const size_t VALUE_DIM = 3;

static ge::graphStatus InferShapeGdnReplaySpec(InferShapeContext *context)
{
    if (context == nullptr) {
        OP_LOGE("GdnReplaySpec", "inference context is null");
        return ge::GRAPH_FAILED;
    }
    auto opName = context->GetNodeName();
    auto shapeValue = context->GetInputShape(VALUE_INDEX);
    auto shapeOut = context->GetOutputShape(0);
    if (shapeValue == nullptr || shapeOut == nullptr) {
        OP_LOGE(opName, "[InferShape] shape is null");
        return ge::GRAPH_FAILED;
    }
    shapeOut->SetDimNum(VALUE_DIM);
    for (size_t i = 0; i < VALUE_DIM; ++i) {
        shapeOut->SetDim(i, shapeValue->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeGdnReplaySpec(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GdnReplaySpec)
    .InferShape(InferShapeGdnReplaySpec)
    .InferDataType(InferDataTypeGdnReplaySpec);
} // namespace ops
