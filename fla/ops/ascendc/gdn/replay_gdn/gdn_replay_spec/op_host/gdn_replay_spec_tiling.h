/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec_tiling.h
 * \brief
 */
#ifndef GDN_REPLAY_SPEC_TILING_H
#define GDN_REPLAY_SPEC_TILING_H
#include <tiling/tiling_api.h>
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "err/ops_err.h"
#include "../op_kernel/gdn_replay_spec_tiling_data.h"
#include "gdn_replay_spec_tiling_processor.h"

namespace optiling {
using namespace GdnReplaySpec;

struct GdnReplaySpecCompileInfo {
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
};

struct GdnReplaySpecInfo {
public:
    int64_t usedCoreNum = 0;
    const char *opName = "GdnReplaySpec";
};

class GdnReplaySpecTiling : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit GdnReplaySpecTiling(gert::TilingContext *context)
        : Ops::Transformer::OpTiling::TilingBaseClass(context)
    {
        InitCompileInfo();
    };
    ~GdnReplaySpecTiling() override = default;

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

protected:
    void InitCompileInfo();
    void PrintTilingData();
    GdnReplaySpecTilingContext BuildProcessorContext() const;

    ge::graphStatus CheckContext();
    ge::graphStatus AnalyzeDtype();
    ge::graphStatus GetAttrs();
    ge::graphStatus AnalyzeFormat();
    bool CheckFormat(ge::Format format, const std::string &desc);

    GdnReplaySpecCompileInfo compileInfo_;
    GdnReplaySpecTilingData tilingData_;
    GdnReplaySpecInfo inputParams_;
};

} // namespace optiling
#endif // GDN_REPLAY_SPEC_TILING_H
