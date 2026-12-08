/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec_tiling_processor.h
 * \brief Shape validation and UB budget for GdnReplaySpec.
 */

#ifndef GDN_REPLAY_SPEC_TILING_PROCESSOR_H
#define GDN_REPLAY_SPEC_TILING_PROCESSOR_H

#include "../op_kernel/gdn_replay_spec_struct.h"
#include "err/ops_err.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include <cstddef>
#include <cstdint>
#include <string>

using GdnReplaySpecTilingData = GdnReplaySpec::GdnReplaySpecTilingData;

namespace optiling {

static constexpr uint32_t GRS_MAX_MTP = 8;
static constexpr uint32_t GRS_REQUIRED_DIM = 128;
static constexpr uint32_t GRS_SYS_WORKSPACE_SIZE = 16U * 1024U * 1024U;
static constexpr uint32_t GRS_VSTEP_PREFERRED = 64;
static constexpr uint32_t GRS_FP32_PER_VL = 64;

struct GdnReplaySpecTilingContext {
    const char *nodeName = "GdnReplaySpec";
    const gert::Shape *queryShape = nullptr;
    const gert::Shape *keyShape = nullptr;
    const gert::Shape *valueShape = nullptr;
    const gert::Shape *aShape = nullptr;
    const gert::Shape *bShape = nullptr;
    const gert::Shape *aLogShape = nullptr;
    const gert::Shape *dtBiasShape = nullptr;
    const gert::Shape *stateShape = nullptr;
    const gert::Shape *queryStartLocShape = nullptr;
    const gert::Shape *ssmStateShape = nullptr;
    ge::DataType stateDtype = ge::DT_FLOAT;
    uint64_t aivNum = 0;
    uint64_t ubSize = 0;
};

class GdnReplaySpecTilingProcessor {
public:
    explicit GdnReplaySpecTilingProcessor(const GdnReplaySpecTilingContext &ctx) : ctx_(ctx) {}

    ge::graphStatus ProcessShapes(GdnReplaySpecTilingData &tiling) const
    {
        if (ctx_.queryShape == nullptr || ctx_.keyShape == nullptr || ctx_.valueShape == nullptr ||
            ctx_.aShape == nullptr || ctx_.bShape == nullptr || ctx_.aLogShape == nullptr ||
            ctx_.dtBiasShape == nullptr || ctx_.stateShape == nullptr || ctx_.queryStartLocShape == nullptr ||
            ctx_.ssmStateShape == nullptr) {
            OP_LOGE(ctx_.nodeName, "shape pointer is null");
            return ge::GRAPH_FAILED;
        }
        const gert::Shape &q = *ctx_.queryShape;
        const gert::Shape &k = *ctx_.keyShape;
        const gert::Shape &v = *ctx_.valueShape;
        const gert::Shape &a = *ctx_.aShape;
        const gert::Shape &b = *ctx_.bShape;
        const gert::Shape &alog = *ctx_.aLogShape;
        const gert::Shape &dtb = *ctx_.dtBiasShape;
        const gert::Shape &h0 = *ctx_.stateShape;
        const gert::Shape &qsl = *ctx_.queryStartLocShape;
        const gert::Shape &idx = *ctx_.ssmStateShape;

        if (q.GetDimNum() != 3 || k.GetDimNum() != 3 || v.GetDimNum() != 3 || a.GetDimNum() != 2 ||
            b.GetDimNum() != 2 || alog.GetDimNum() != 1 || dtb.GetDimNum() != 1 || h0.GetDimNum() != 4 ||
            qsl.GetDimNum() != 1 || idx.GetDimNum() != 1) {
            OP_LOGE(ctx_.nodeName, "unexpected input rank");
            return ge::GRAPH_FAILED;
        }

        tiling.t = static_cast<uint32_t>(q.GetDim(0));
        tiling.nk = static_cast<uint32_t>(q.GetDim(1));
        tiling.dk = static_cast<uint32_t>(q.GetDim(2));
        tiling.nv = static_cast<uint32_t>(v.GetDim(1));
        tiling.dv = static_cast<uint32_t>(v.GetDim(2));
        tiling.b = static_cast<uint32_t>(qsl.GetDim(0) - 1);
        tiling.vectorCoreNum = static_cast<uint32_t>(ctx_.aivNum);

        // h0 is [N, HV, V, K] contiguous: the aclnn layer forces h0 contiguous
        // before launching the kernel, so derive the element strides from shape.
        tiling.stateStride2 = tiling.dk;
        tiling.stateStride1 = tiling.dv * tiling.stateStride2;
        tiling.stateStride0 = tiling.nv * tiling.stateStride1;

        bool ok = true;
        ok = ok && (k.GetDim(0) == q.GetDim(0) && k.GetDim(1) == q.GetDim(1) && k.GetDim(2) == q.GetDim(2));
        ok = ok && (v.GetDim(0) == q.GetDim(0));
        ok = ok && (a.GetDim(0) == q.GetDim(0) && a.GetDim(1) == v.GetDim(1));
        ok = ok && (b.GetDim(0) == q.GetDim(0) && b.GetDim(1) == v.GetDim(1));
        ok = ok && (alog.GetDim(0) == v.GetDim(1) && dtb.GetDim(0) == v.GetDim(1));
        ok = ok && (h0.GetDim(1) == v.GetDim(1) && h0.GetDim(2) == v.GetDim(2) && h0.GetDim(3) == q.GetDim(2));
        ok = ok && (idx.GetDim(0) == qsl.GetDim(0) - 1);
        if (!ok) {
            OP_LOGE(ctx_.nodeName, "input shape relation mismatch");
            return ge::GRAPH_FAILED;
        }
        if (qsl.GetDim(0) < 2) {
            OP_LOGE(ctx_.nodeName, "query_start_loc must have at least 2 elements");
            return ge::GRAPH_FAILED;
        }
        if (tiling.t == 0 || tiling.nk == 0 || tiling.nv == 0 || h0.GetDim(0) <= 0) {
            OP_LOGE(ctx_.nodeName, "T, nk, nv and state slots must be positive");
            return ge::GRAPH_FAILED;
        }
        if (tiling.dk != GRS_REQUIRED_DIM || tiling.dv != GRS_REQUIRED_DIM) {
            OP_LOGE(ctx_.nodeName, "only dk == dv == %u is supported", GRS_REQUIRED_DIM);
            return ge::GRAPH_FAILED;
        }
        if (tiling.nk > 256 || tiling.nv > 256 || tiling.nv % tiling.nk != 0) {
            OP_LOGE(ctx_.nodeName, "nv must be a multiple of nk and at most 256");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ProcessUb(GdnReplaySpecTilingData &tiling) const
    {
        uint32_t aDk = Align16(tiling.dk);
        uint32_t aDv = Align16(tiling.dv);
        uint32_t vStep = (tiling.dv >= GRS_VSTEP_PREFERRED) ? GRS_VSTEP_PREFERRED : Align8(tiling.dv);
        if (vStep == 0) {
            vStep = 8;
        }
        uint32_t stateSize = (ctx_.stateDtype == ge::DT_FLOAT) ? 4U : 2U;

        uint64_t queueBytes = 0;
        queueBytes += Align32(GRS_MAX_MTP * aDk * 2);
        queueBytes += Align32(GRS_MAX_MTP * aDk * 2);
        queueBytes += Align32(GRS_MAX_MTP * aDv * 2);
        queueBytes += Align32(GRS_MAX_MTP * tiling.nv * 2);
        queueBytes += Align32(GRS_MAX_MTP * tiling.nv * 2);
        queueBytes += Align32(Align8(tiling.nv) * 2 * 4);
        queueBytes += Align32(aDk * vStep * stateSize);
        queueBytes += Align32(vStep * 2);

        uint64_t tmpBytes = 0;
        tmpBytes += Align32(128 * 4);
        tmpBytes += Align32(GRS_MAX_MTP * aDk * 4);
        tmpBytes += Align32(GRS_MAX_MTP * aDk * 4);
        tmpBytes += Align32(GRS_MAX_MTP * aDv * 4);
        tmpBytes += Align32(aDk * vStep * 4);
        tmpBytes += Align32(GRS_MAX_MTP * tiling.nv * 4) * 6;
        tmpBytes += Align32(GRS_FP32_PER_VL * 4) * 7;
        tmpBytes += Align32(GRS_FP32_PER_VL * 4);
        tmpBytes += Align32(GRS_MAX_MTP * 4);

        uint64_t total = queueBytes + tmpBytes;
        OP_LOGD(ctx_.nodeName, "vStep=[%u], queueBytes=[%llu], tmpBytes=[%llu], ubSize=[%llu]", vStep,
                static_cast<unsigned long long>(queueBytes), static_cast<unsigned long long>(tmpBytes),
                static_cast<unsigned long long>(ctx_.ubSize));
        if (total > ctx_.ubSize) {
            OP_LOGE(ctx_.nodeName, "UB budget exceeded: need %llu bytes, available %llu",
                    static_cast<unsigned long long>(total), static_cast<unsigned long long>(ctx_.ubSize));
            return ge::GRAPH_FAILED;
        }
        tiling.vStep = vStep;
        tiling.ubRestBytes = static_cast<uint32_t>(tmpBytes);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus Process(GdnReplaySpecTilingData &tiling, uint32_t &blockDim, size_t &workspaceSize) const
    {
        if (ProcessShapes(tiling) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (ProcessUb(tiling) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        uint64_t taskUnits = static_cast<uint64_t>(tiling.b) * tiling.nv;
        uint64_t maxCore = (ctx_.aivNum > 0) ? ctx_.aivNum : 1;
        uint64_t selected = (taskUnits < maxCore) ? taskUnits : maxCore;
        tiling.vectorCoreNum = static_cast<uint32_t>(selected == 0 ? 1 : selected);
        blockDim = tiling.vectorCoreNum;
        workspaceSize = GRS_SYS_WORKSPACE_SIZE;
        return ge::GRAPH_SUCCESS;
    }

private:
    static uint32_t Align8(uint32_t x) { return (x + 7U) & ~7U; }
    static uint32_t Align16(uint32_t x) { return (x + 15U) & ~15U; }
    static uint32_t Align32(uint32_t x) { return (x + 31U) & ~31U; }

    GdnReplaySpecTilingContext ctx_;
};

} // namespace optiling

#endif // GDN_REPLAY_SPEC_TILING_PROCESSOR_H
