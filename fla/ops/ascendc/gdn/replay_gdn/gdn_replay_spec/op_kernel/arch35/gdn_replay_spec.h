/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_replay_spec.h
 * \brief Ascend 950 (arch35) kernel for GDN ReplaySSM verify-only decode.
 *
 * This kernel implements the ``has_history == false`` path: starting from the
 * read-only checkpoint ``h0`` it runs the recurrent delta-rule recurrence
 *
 *   H <- exp(g) * H
 *   d  = beta * (v - H k)
 *   H <- H + d k^T
 *   o  = H q
 *
 * which is mathematically equivalent to the chunked formula in the reference
 * Triton kernel.  Only the verify output ``o`` is produced; no cache is
 * written and no final state is emitted.
 */

#ifndef GDN_REPLAY_SPEC_KERNEL_H
#define GDN_REPLAY_SPEC_KERNEL_H

#include "kernel_operator.h"
#include "kernel_utils/vector/regbase.hpp"
#include "../gdn_replay_spec_tiling_data.h"

namespace GdnReplaySpec {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint64_t BUFFER_NUM = 1;
constexpr uint64_t MAX_MTP = 8;
constexpr uint32_t BF16_NUM_PER_BLOCK = 16;
constexpr uint32_t ATT_TMP_ELEMS = 128;
constexpr uint16_t V_LENGTH = VECTOR_REG_WIDTH / sizeof(float);

constexpr CastTrait castTraitB16ToB32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castTraitFp32ToB16ZeroRint = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};
constexpr CastTrait castTraitFp32ToB16OneRint = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

struct GdnReplaySpecInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR a;
    GM_ADDR b;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR initState;
    GM_ADDR queryStartLoc;
    GM_ADDR ssmStateIndices;
    GM_ADDR attnOut;
};

/**
 * In-place row-wise L2 normalisation for K == 128 (two FP32 vector registers).
 * Replaces the RMSE precision-sensitive part of the Triton kernel.
 */
__aicore__ inline void NormalizeK128VF(__ubuf__ float *x, __ubuf__ float *rstd, uint16_t rows)
{
    constexpr uint32_t K = 2 * V_LENGTH;
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg scalarMask = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> one;
        Duplicate(one, 1.0f, scalarMask);
        for (uint16_t r = 0; r < rows; ++r) {
            RegTensor<float> xa, xb, sa, sb;
            RegTensor<float> sum, rinv, brc, ya, yb;
            LoadAlign(xa, x + r * K);
            LoadAlign(xb, x + r * K + V_LENGTH);
            Mul(sa, xa, xa, all);
            Mul(sb, xb, xb, all);
            Add(sa, sa, sb, all);
            Reduce<AscendC::Reg::ReduceType::SUM>(sum, sa, all);
            Adds(sum, sum, 1.0e-6f, scalarMask);
            Sqrt(sum, sum, scalarMask);
            Div(rinv, one, sum, scalarMask);
            Duplicate(brc, rinv, all);
            Mul(ya, xa, brc, all);
            Mul(yb, xb, brc, all);
            StoreAlign(x + r * K, ya, all);
            StoreAlign(x + r * K + V_LENGTH, yb, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstd + r, rinv, scalarMask);
        }
    }
}

/**
 * One token of the delta-rule recurrence for a [rows, 128] state slice.
 * ``query`` is already scaled and normalised, ``key`` normalised.
 */
template <typename outType>
__simd_vf__ inline void ComputeRecurrentVF(
    __ubuf__ float *state, __ubuf__ float *key, __ubuf__ float *query, __ubuf__ float *value,
    __ubuf__ outType *attnOut, __ubuf__ float *attnTmp, uint16_t rows, uint16_t kLength, float gama,
    float beta)
{
    MaskReg fullFp32Mask = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> key0;
    RegTensor<float> key1;
    RegTensor<float> query0;
    RegTensor<float> query1;
    DataCopy(key0, key);
    DataCopy(key1, key + V_LENGTH);
    DataCopy(query0, query);
    DataCopy(query1, query + V_LENGTH);

    // gate + rank-one state update, and collect H * k for every value row.
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kLength;
        RegTensor<float> state0;
        RegTensor<float> state1;
        DataCopy(state0, state + rowOffset);
        DataCopy(state1, state + rowOffset + V_LENGTH);

        Muls(state0, state0, gama, fullFp32Mask);
        Muls(state1, state1, gama, fullFp32Mask);

        RegTensor<float> dot0;
        RegTensor<float> dot1;
        RegTensor<float> dotSum;
        Mul(dot0, state0, key0, fullFp32Mask);
        Mul(dot1, state1, key1, fullFp32Mask);
        Add(dot0, dot0, dot1, fullFp32Mask);
        ReduceSum(dotSum, dot0, fullFp32Mask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnTmp + row, dotSum, fullFp32Mask);

        DataCopy(state + rowOffset, state0, fullFp32Mask);
        DataCopy(state + rowOffset + V_LENGTH, state1, fullFp32Mask);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kLength;

        RegTensor<float> attn;
        RegTensor<float> delta;
        DataCopy<float, LoadDist::DIST_BRC_B32>(attn, value + row);
        RegTensor<float> dotSum;
        DataCopy<float, LoadDist::DIST_BRC_B32>(dotSum, attnTmp + row);
        Sub(attn, attn, dotSum, fullFp32Mask);
        Muls(delta, attn, beta, fullFp32Mask);

        RegTensor<float> state0;
        RegTensor<float> state1;
        DataCopy(state0, state + rowOffset);
        DataCopy(state1, state + rowOffset + V_LENGTH);
        RegTensor<float> update0;
        RegTensor<float> update1;
        Mul(update0, delta, key0, fullFp32Mask);
        Mul(update1, delta, key1, fullFp32Mask);
        Add(state0, state0, update0, fullFp32Mask);
        Add(state1, state1, update1, fullFp32Mask);
        DataCopy(state + rowOffset, state0, fullFp32Mask);
        DataCopy(state + rowOffset + V_LENGTH, state1, fullFp32Mask);

        RegTensor<float> out0;
        RegTensor<float> out1;
        RegTensor<float> outSum;
        Mul(out0, state0, query0, fullFp32Mask);
        Mul(out1, state1, query1, fullFp32Mask);
        Add(out0, out0, out1, fullFp32Mask);
        ReduceSum(outSum, out0, fullFp32Mask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(attnTmp + row, outSum, fullFp32Mask);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (std::is_same<outType, float32_t>()) {
        uint32_t remaining = rows;
        for (uint16_t offset = 0; offset < rows; offset += V_LENGTH) {
            MaskReg mask = UpdateMask<float>(remaining);
            RegTensor<float> output;
            DataCopy(output, attnTmp + offset);
            DataCopy(attnOut + offset, output, mask);
        }
    } else {
        RegTensor<float> output0;
        RegTensor<float> output1;
        RegTensor<outType> output;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(output0, output1, attnTmp);
        Cast<outType, float, castTraitFp32ToB16OneRint>(output, output1, fullFp32Mask);
        Cast<outType, float, castTraitFp32ToB16ZeroRint>(output, output0, fullFp32Mask);
        uint32_t remaining = rows;
        MaskReg outputMask = UpdateMask<outType>(remaining);
        StoreAlign(attnOut, output, outputMask);
    }
}

template <typename inType, typename outType, typename stateType>
class GRS {
public:
    __aicore__ inline GRS(const GdnReplaySpecTilingData *tilingData)
    {
        B_ = tilingData->b;
        T_ = tilingData->t;
        NK_ = tilingData->nk;
        realK_ = tilingData->dk;
        NV_ = tilingData->nv;
        realV_ = tilingData->dv;
        scale_ = tilingData->scale;
        useQkL2norm_ = (tilingData->useQkL2norm == 1);
        nullBlockId_ = static_cast<int32_t>(tilingData->nullBlockId);
        stateStride0_ = tilingData->stateStride0;
        stateStride1_ = tilingData->stateStride1;
        stateStride2_ = tilingData->stateStride2;
        vStep_ = tilingData->vStep;
        restUbSize_ = tilingData->ubRestBytes;
        alignK_ = Ceil(tilingData->dk, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        alignV_ = Ceil(tilingData->dv, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
    }

    __aicore__ inline void Init(const GdnReplaySpecInitParams &initParams, TPipe *pipe)
    {
        uint64_t blockDim = GetBlockNum();
        blockIdx = GetBlockIdx();
        blockNum_ = blockDim;
        if (blockIdx >= blockDim) {
            return;
        }
        pipe_ = pipe;
        SetGlobalTensors(initParams);
        InitLocalBuffers();
    }

    __aicore__ inline void SetGlobalTensors(const GdnReplaySpecInitParams &initParams)
    {
        queryGm_.SetGlobalBuffer((__gm__ inType *)initParams.query);
        keyGm_.SetGlobalBuffer((__gm__ inType *)initParams.key);
        valueGm_.SetGlobalBuffer((__gm__ inType *)initParams.value);
        aGm_.SetGlobalBuffer((__gm__ inType *)initParams.a);
        bGm_.SetGlobalBuffer((__gm__ inType *)initParams.b);
        aLogGm_.SetGlobalBuffer((__gm__ float *)initParams.aLog);
        dtBiasGm_.SetGlobalBuffer((__gm__ float *)initParams.dtBias);
        initStateGm_.SetGlobalBuffer((__gm__ stateType *)initParams.initState);
        queryStartLocGm_.SetGlobalBuffer((__gm__ int32_t *)initParams.queryStartLoc);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t *)initParams.ssmStateIndices);
        attnOutGm_.SetGlobalBuffer((__gm__ outType *)initParams.attnOut);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        // dt_bias and a_log are loaded into one FP32 tile; pad the first slice to
        // a 32-byte boundary so the second DataCopyPad destination stays aligned.
        biasStride_ = (NV_ + 7U) & ~7U;
        pipe_->InitBuffer(qInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(inType));
        pipe_->InitBuffer(kInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(inType));
        pipe_->InitBuffer(vInQueue_, BUFFER_NUM, MAX_MTP * alignV_ * sizeof(inType));
        pipe_->InitBuffer(aInQueue_, BUFFER_NUM, MAX_MTP * NV_ * sizeof(inType));
        pipe_->InitBuffer(bInQueue_, BUFFER_NUM, MAX_MTP * NV_ * sizeof(inType));
        pipe_->InitBuffer(biasInQueue_, BUFFER_NUM, 2 * biasStride_ * sizeof(float));
        pipe_->InitBuffer(stateInQueue_, BUFFER_NUM, alignK_ * vStep_ * sizeof(stateType));
        pipe_->InitBuffer(attnOutQueue_, BUFFER_NUM, vStep_ * sizeof(outType));
        pipe_->InitBuffer(tmpBuff, restUbSize_);

        uint32_t offset = 0;
        attnTmp_ = tmpBuff.GetWithOffset<float>(ATT_TMP_ELEMS, offset);
        offset = Align32(offset + ATT_TMP_ELEMS * sizeof(float));
        qInUb_ = tmpBuff.GetWithOffset<float>(MAX_MTP * alignK_, offset);
        offset = Align32(offset + MAX_MTP * alignK_ * sizeof(float));
        kInUb_ = tmpBuff.GetWithOffset<float>(MAX_MTP * alignK_, offset);
        offset = Align32(offset + MAX_MTP * alignK_ * sizeof(float));
        vInUb_ = tmpBuff.GetWithOffset<float>(MAX_MTP * alignV_, offset);
        offset = Align32(offset + MAX_MTP * alignV_ * sizeof(float));
        stateInUb_ = tmpBuff.GetWithOffset<float>(alignK_ * vStep_, offset);
        offset = Align32(offset + alignK_ * vStep_ * sizeof(float));
        aF_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        bF_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        gamaF_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        betaF_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        dtTile_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        aLogTile_ = tmpBuff.GetWithOffset<float>(MAX_MTP * NV_, offset);
        offset = Align32(offset + MAX_MTP * NV_ * sizeof(float));
        posT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        uT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        sT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        residT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        lnT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        spT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        oneT_ = tmpBuff.GetWithOffset<float>(V_LENGTH, offset);
        offset = Align32(offset + V_LENGTH * sizeof(float));
        rstdT_ = tmpBuff.GetWithOffset<float>(MAX_MTP, offset);
    }

    __aicore__ inline void Process()
    {
        PrepareBias();
        for (uint64_t batch_i = 0; batch_i < B_; batch_i++) {
            int32_t seq0 = queryStartLocGm_.GetValue(batch_i);
            int32_t seq1 = queryStartLocGm_.GetValue(batch_i + 1);
            int32_t seqLen = seq1 - seq0;
            if (seqLen <= 0) {
                continue;
            }
            if (seqLen > static_cast<int32_t>(MAX_MTP)) {
                return;
            }
            if (seq0 < 0 || seq1 > static_cast<int32_t>(T_)) {
                return;
            }
            bool hasTask = false;
            uint64_t baseTask = batch_i * NV_;
            for (uint64_t head = 0; head < NV_; ++head) {
                if ((baseTask + head) % blockNum_ == blockIdx) {
                    hasTask = true;
                    break;
                }
            }
            if (!hasTask) {
                continue;
            }

            int32_t stateIdx = ssmStateIndicesGm_.GetValue(batch_i);
            bool nullSlot = (stateIdx <= nullBlockId_);
            CopyInGamaBeta(seq0, seqLen);

            for (uint64_t head = 0; head < NV_; ++head) {
                if ((baseTask + head) % blockNum_ != blockIdx) {
                    continue;
                }
                ProcessHead(seq0, seq1, head, stateIdx, nullSlot);
            }
        }
    }

private:
    __aicore__ inline uint32_t Ceil(uint32_t a, uint32_t b) const
    {
        return (a + b - 1) / b;
    }

    __aicore__ inline uint32_t Align32(uint32_t x) const
    {
        return (x + 31U) & ~31U;
    }

    __aicore__ inline void SyncVToS()
    {
        eventIdVToS_ = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventIdVToS_);
        WaitFlag<HardEvent::V_S>(eventIdVToS_);
    }

    __aicore__ inline void SyncMte2ToS()
    {
        eventIdMte2ToS_ = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS_);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS_);
    }

    __aicore__ inline void SyncSToV()
    {
        eventIdSToV_ = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventIdSToV_);
        WaitFlag<HardEvent::S_V>(eventIdSToV_);
    }

    // dt_bias and -exp(a_log) are broadcast over the S dimension once.  The
    // resulting tiles are laid out exactly like the [S, HV] a/b tile, so the
    // gate and beta math below stays fully vectorised on aligned rows.
    __aicore__ inline void PrepareBias()
    {
        LocalTensor<float> biasLocal = biasInQueue_.AllocTensor<float>();
        DataCopyExtParams biasParams{1, static_cast<uint32_t>(NV_ * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> biasPad{true, 0, 0, 0};
        DataCopyPad(biasLocal, dtBiasGm_, biasParams, biasPad);
        DataCopyPad(biasLocal[biasStride_], aLogGm_, biasParams, biasPad);
        biasInQueue_.EnQue<float>(biasLocal);
        biasLocal = biasInQueue_.DeQue<float>();
        SyncMte2ToS();

        uint32_t total = MAX_MTP * NV_;
        for (uint32_t i = 0; i < total; ++i) {
            uint32_t h = i % NV_;
            dtTile_.SetValue(i, biasLocal.GetValue(h));
            aLogTile_.SetValue(i, biasLocal.GetValue(biasStride_ + h));
        }
        biasInQueue_.FreeTensor(biasLocal);
        SyncSToV();

        Exp(aLogTile_, aLogTile_, total);
        Muls(aLogTile_, aLogTile_, -1.0f, total);
        Duplicate(oneT_, 1.0f, V_LENGTH);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInGamaBeta(int32_t seq0, int32_t seqLen)
    {
        uint32_t n = static_cast<uint32_t>(seqLen) * NV_;

        LocalTensor<inType> aLocal = aInQueue_.AllocTensor<inType>();
        DataCopyExtParams abParams{1, static_cast<uint32_t>(n * sizeof(inType)), 0, 0, 0};
        DataCopyPadExtParams<inType> abPad{true, 0, 0, 0};
        DataCopyPad(aLocal, aGm_[static_cast<uint64_t>(seq0) * NV_], abParams, abPad);
        aInQueue_.EnQue<inType>(aLocal);

        LocalTensor<inType> bLocal = bInQueue_.AllocTensor<inType>();
        DataCopyPad(bLocal, bGm_[static_cast<uint64_t>(seq0) * NV_], abParams, abPad);
        bInQueue_.EnQue<inType>(bLocal);

        aLocal = aInQueue_.DeQue<inType>();
        bLocal = bInQueue_.DeQue<inType>();
        Cast(aF_, aLocal, AscendC::RoundMode::CAST_NONE, n);
        Cast(bF_, bLocal, AscendC::RoundMode::CAST_NONE, n);
        AscendC::PipeBarrier<PIPE_V>();
        aInQueue_.FreeTensor(aLocal);
        bInQueue_.FreeTensor(bLocal);

        for (uint32_t off = 0; off < n; off += V_LENGTH) {
            uint32_t cnt = (n - off > V_LENGTH) ? V_LENGTH : (n - off);
            Add(aF_[off], aF_[off], dtTile_[off], cnt);
            Maxs(posT_, aF_[off], 0.0f, cnt);
            Abs(uT_, aF_[off], cnt);
            Muls(uT_, uT_, -1.0f, cnt);
            Exp(uT_, uT_, cnt);
            Adds(sT_, uT_, 1.0f, cnt);
            Adds(lnT_, sT_, -1.0f, cnt);
            Sub(residT_, uT_, lnT_, cnt);
            Div(residT_, residT_, sT_, cnt);
            Ln(lnT_, sT_, cnt);
            Add(spT_, lnT_, residT_, cnt);
            Add(spT_, spT_, posT_, cnt);
            Mul(spT_, spT_, aLogTile_[off], cnt);
            Exp(gamaF_[off], spT_, cnt);
            Muls(uT_, bF_[off], -1.0f, cnt);
            Exp(uT_, uT_, cnt);
            Adds(uT_, uT_, 1.0f, cnt);
            Div(betaF_[off], oneT_, uT_, cnt);
        }
        AscendC::PipeBarrier<PIPE_V>();
        SyncVToS();
    }

    __aicore__ inline void CopyInQKV(uint64_t vOffset, uint64_t qkOffset, int32_t seqLen, bool useL2)
    {
        LocalTensor<inType> qLocal = qInQueue_.AllocTensor<inType>();
        LocalTensor<inType> kLocal = kInQueue_.AllocTensor<inType>();
        LocalTensor<inType> vLocal = vInQueue_.AllocTensor<inType>();
        DataCopyExtParams qkInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realK_ * sizeof(inType)),
                                     static_cast<uint32_t>((NK_ - 1) * realK_ * sizeof(inType)), 0, 0};
        DataCopyExtParams vInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realV_ * sizeof(inType)),
                                    static_cast<uint32_t>((NV_ - 1) * realV_ * sizeof(inType)), 0, 0};
        DataCopyPadExtParams<inType> qkPadParams{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
        DataCopyPadExtParams<inType> vPadParams{true, 0, static_cast<uint8_t>(alignV_ - realV_), 0};
        DataCopyPad(qLocal, queryGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(kLocal, keyGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(vLocal, valueGm_[vOffset], vInParams, vPadParams);
        qInQueue_.EnQue<inType>(qLocal);
        kInQueue_.EnQue<inType>(kLocal);
        vInQueue_.EnQue<inType>(vLocal);
        qLocal = qInQueue_.DeQue<inType>();
        kLocal = kInQueue_.DeQue<inType>();
        vLocal = vInQueue_.DeQue<inType>();
        Cast(qInUb_, qLocal, AscendC::RoundMode::CAST_NONE, alignK_ * seqLen);
        Cast(kInUb_, kLocal, AscendC::RoundMode::CAST_NONE, alignK_ * seqLen);
        Cast(vInUb_, vLocal, AscendC::RoundMode::CAST_NONE, alignV_ * seqLen);
        qInQueue_.FreeTensor(qLocal);
        kInQueue_.FreeTensor(kLocal);
        vInQueue_.FreeTensor(vLocal);
        AscendC::PipeBarrier<PIPE_V>();
        if (useL2) {
            __ubuf__ float *qAddr = reinterpret_cast<__ubuf__ float *>(qInUb_.GetPhyAddr());
            __ubuf__ float *kAddr = reinterpret_cast<__ubuf__ float *>(kInUb_.GetPhyAddr());
            __ubuf__ float *rstdAddr = reinterpret_cast<__ubuf__ float *>(rstdT_.GetPhyAddr());
            NormalizeK128VF(qAddr, rstdAddr, static_cast<uint16_t>(seqLen));
            NormalizeK128VF(kAddr, rstdAddr, static_cast<uint16_t>(seqLen));
            AscendC::PipeBarrier<PIPE_V>();
        }
        Muls(qInUb_, qInUb_, scale_, seqLen * alignK_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrefetchState(uint64_t stateOffset, uint32_t curSingleV)
    {
        LocalTensor<stateType> stateLocal = stateInQueue_.AllocTensor<stateType>();
        DataCopyExtParams stateInParams{static_cast<uint16_t>(curSingleV),
                                        static_cast<uint32_t>(realK_ * sizeof(stateType)), 0, 0, 0};
        DataCopyPadExtParams<stateType> padParams{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
        DataCopyPad(stateLocal, initStateGm_[stateOffset], stateInParams, padParams);
        stateInQueue_.EnQue<stateType>(stateLocal);
    }

    __aicore__ inline void LoadPrefetchedState(uint32_t curSingleV)
    {
        LocalTensor<stateType> stateLocal = stateInQueue_.DeQue<stateType>();
        if constexpr (std::is_same<stateType, float32_t>()) {
            DataCopy(stateInUb_, stateLocal, alignK_ * curSingleV);
        } else {
            Cast(stateInUb_, stateLocal, AscendC::RoundMode::CAST_NONE, alignK_ * curSingleV);
        }
        stateInQueue_.FreeTensor(stateLocal);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compute(uint32_t curSingleV, uint64_t curQKOffset, uint64_t curVOffset, bool nullSlot)
    {
        if (nullSlot) {
            Duplicate(stateInUb_, 0.0f, alignK_ * curSingleV);
            AscendC::PipeBarrier<PIPE_V>();
        }
        LocalTensor<outType> attnOutLocal = attnOutQueue_.AllocTensor<outType>();
        __ubuf__ float *stateAddr = reinterpret_cast<__ubuf__ float *>(stateInUb_.GetPhyAddr());
        __ubuf__ float *keyAddr = reinterpret_cast<__ubuf__ float *>(kInUb_[curQKOffset].GetPhyAddr());
        __ubuf__ float *queryAddr = reinterpret_cast<__ubuf__ float *>(qInUb_[curQKOffset].GetPhyAddr());
        __ubuf__ float *valueAddr = reinterpret_cast<__ubuf__ float *>(vInUb_[curVOffset].GetPhyAddr());
        __ubuf__ outType *attnOutAddr = reinterpret_cast<__ubuf__ outType *>(attnOutLocal.GetPhyAddr());
        __ubuf__ float *attnTmpAddr = reinterpret_cast<__ubuf__ float *>(attnTmp_.GetPhyAddr());
        ComputeRecurrentVF<outType>(stateAddr, keyAddr, queryAddr, valueAddr, attnOutAddr, attnTmpAddr,
                                    static_cast<uint16_t>(curSingleV), static_cast<uint16_t>(alignK_), gate_,
                                    betaVal_);
        attnOutQueue_.EnQue<outType>(attnOutLocal);
    }

    __aicore__ inline void CopyOutAttn(uint64_t attnOffset, uint32_t curSingleV)
    {
        LocalTensor<outType> attnLocal = attnOutQueue_.DeQue<outType>();
        DataCopyParams attnOutParams{1, static_cast<uint16_t>(curSingleV * sizeof(outType)), 0, 0};
        DataCopyPad(attnOutGm_[attnOffset], attnLocal, attnOutParams);
        attnOutQueue_.FreeTensor(attnLocal);
    }

    __aicore__ inline void ProcessHead(int32_t seq0, int32_t seq1, uint64_t head, int32_t stateIdx,
                                       bool nullSlot)
    {
        uint64_t vOffset = (static_cast<uint64_t>(seq0) * NV_ + head) * realV_;
        uint64_t qkOffset = (static_cast<uint64_t>(seq0) * NK_ + head / (NV_ / NK_)) * realK_;
        CopyInQKV(vOffset, qkOffset, seq1 - seq0, useQkL2norm_);
        if (realV_ == 0) {
            return;
        }
        uint64_t nextStateOffset = static_cast<uint64_t>(stateStride0_) * stateIdx +
                                   static_cast<uint64_t>(stateStride1_) * head;
        uint32_t nextSingleV = (realV_ > vStep_) ? vStep_ : realV_;
        PrefetchState(nextStateOffset, nextSingleV);

        for (uint64_t v_i = 0; v_i < realV_; v_i += vStep_) {
            uint32_t curSingleV = (v_i + vStep_ > realV_) ? (realV_ - v_i) : vStep_;
            LoadPrefetchedState(curSingleV);
            uint64_t nextVOffset = v_i + vStep_;
            if (nextVOffset < realV_) {
                uint32_t nextV = (nextVOffset + vStep_ > realV_) ? (realV_ - nextVOffset) : vStep_;
                uint64_t off = static_cast<uint64_t>(stateStride0_) * stateIdx +
                               static_cast<uint64_t>(stateStride1_) * head + stateStride2_ * nextVOffset;
                PrefetchState(off, nextV);
            }
            for (int32_t seq_i = seq0; seq_i < seq1; ++seq_i) {
                uint32_t gbOffset = static_cast<uint32_t>(seq_i - seq0) * NV_ + head;
                gate_ = gamaF_.GetValue(gbOffset);
                betaVal_ = betaF_.GetValue(gbOffset);
                if (nullSlot) {
                    gate_ = 1.0f;
                    betaVal_ = 0.0f;
                }
                uint64_t curQKOffset = static_cast<uint64_t>(seq_i - seq0) * alignK_;
                uint64_t curVOffset = static_cast<uint64_t>(seq_i - seq0) * alignV_ + v_i;
                uint64_t attnOffset = (static_cast<uint64_t>(seq_i) * NV_ + head) * realV_ + v_i;
                Compute(curSingleV, curQKOffset, curVOffset, nullSlot);
                CopyOutAttn(attnOffset, curSingleV);
            }
        }
    }

private:
    GlobalTensor<inType> queryGm_;
    GlobalTensor<inType> keyGm_;
    GlobalTensor<inType> valueGm_;
    GlobalTensor<inType> aGm_;
    GlobalTensor<inType> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<int32_t> queryStartLocGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<outType> attnOutGm_;
    TPipe *pipe_;
    TQue<QuePosition::VECIN, 1> qInQueue_;
    TQue<QuePosition::VECIN, 1> kInQueue_;
    TQue<QuePosition::VECIN, 1> vInQueue_;
    TQue<QuePosition::VECIN, 1> aInQueue_;
    TQue<QuePosition::VECIN, 1> bInQueue_;
    TQue<QuePosition::VECIN, 1> biasInQueue_;
    TQue<QuePosition::VECIN, 1> stateInQueue_;
    TQue<QuePosition::VECOUT, 1> attnOutQueue_;
    TBuf<TPosition::VECCALC> tmpBuff;
    LocalTensor<float> attnTmp_;
    LocalTensor<float> qInUb_;
    LocalTensor<float> kInUb_;
    LocalTensor<float> vInUb_;
    LocalTensor<float> stateInUb_;
    LocalTensor<float> aF_;
    LocalTensor<float> bF_;
    LocalTensor<float> gamaF_;
    LocalTensor<float> betaF_;
    LocalTensor<float> dtTile_;
    LocalTensor<float> aLogTile_;
    LocalTensor<float> posT_;
    LocalTensor<float> uT_;
    LocalTensor<float> sT_;
    LocalTensor<float> residT_;
    LocalTensor<float> lnT_;
    LocalTensor<float> spT_;
    LocalTensor<float> oneT_;
    LocalTensor<float> rstdT_;
    uint32_t B_;
    uint32_t T_;
    uint32_t NK_;
    uint32_t alignK_;
    uint32_t realK_;
    uint32_t NV_;
    uint32_t alignV_;
    uint32_t realV_;
    uint32_t vStep_;
    uint32_t biasStride_;
    uint32_t restUbSize_;
    uint32_t blockNum_;
    uint64_t blockIdx;
    int32_t nullBlockId_;
    uint32_t stateStride0_;
    uint32_t stateStride1_;
    uint32_t stateStride2_;
    bool useQkL2norm_;
    float gate_;
    float betaVal_;
    float scale_;
    TEventID eventIdVToS_;
    TEventID eventIdMte2ToS_;
    TEventID eventIdSToV_;
};
} // namespace GdnReplaySpec
#endif
