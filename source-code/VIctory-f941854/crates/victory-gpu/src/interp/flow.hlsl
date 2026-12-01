// Frame interpolation at present time (`crate::interp`): colour-only motion
// estimation and the frame in between, as compute passes on our own queue.
//
// One file, one pass per `PASS` value (given as a define when it is
// compiled), all with the root signature `RS`. Compiled by FXC (cs_5_1) at
// run time, as the host's other shaders are.
//
// PASS 0-7 are a port of AMD FidelityFX Optical Flow 1.1 (FidelityFX SDK,
// GPUOpen-LibrariesAndSDKs/FidelityFX-SDK at 7539ae8b,
// Kits/FidelityFX/framegeneration/fsr3/include/gpu/opticalflow/*.h): the luma,
// the luma pyramid (the SDK's SPD pass as one 2x2 average per level), the
// scene change detector (histogram and divergence) and the coarse-to-fine
// 8x8 block search with its filter and its scale to the next level. Changes
// for FXC and SM 5.1: no wave operations (the sums and minimums over the
// group go through group-shared memory), luma and flow in R32_UINT textures
// read and written as UAVs (vectors packed as two 16-bit halves), no early
// returns before group barriers (a scene change stores the zero vector at the
// end instead), barriers in every step of the detector's reductions.
//
// The search's decisions after the block match, the luma clamp and PASS 8
// (the synthesis) are ported from afmf-linux (serialexperimentslainnnn/
// afmf-linux at bc56e5bd, shaders/fidelityfx/opticalflow/
// ffx_opticalflow_compute_optical_flow_v5.h's "afmf-linux:" edits and
// shaders/afmf_interpolate.comp).
//
// ---------------------------------------------------------------------------
// FidelityFX SDK:
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// ---------------------------------------------------------------------------
// afmf-linux:
//
// MIT License
//
// Copyright (c) 2026 Lain <lain@digitalexperiments.dev>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// ---------------------------------------------------------------------------

#define RS "RootConstants(num32BitConstants=8, b0), " \
           "DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=8)), " \
           "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, " \
           "addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"

cbuffer Constants : register(b0)
{
    int2 size;        // level-0 luma size (flow passes) or the output size (synthesis)
    uint level;       // pyramid level of this dispatch
    uint levelCount;  // levels searched
    uint frameIndex;  // frames since the flow's history began
    uint param0;      // search: static block SAD (0: off); synthesis: bits 0-1 the fallback (0 repeat, 1 blend, 2 current), bit 2 occlusion handling
    float param1;     // synthesis: motion beyond which the flow is not believed, in pixels
    float param2;     // synthesis: overlay threshold (0: off)
};

// The detector's words in one buffer (`SCD_WORDS` long, zeroed at a reset).
#define SCD_HIST 0          // 9 histograms of 256 bins
#define SCD_PREV 2304       // the previous frame's filtered histograms (float bits)
#define SCD_TEMP 4608       // 3 partial results
#define SCD_OUT 4611        // 0 scene change value, 1 history bits, 2 groups completed
#define SCD_WORDS 4616

uint PackFlow(int2 v) { return (uint(v.x) & 0xffffu) | (uint(v.y) << 16); }
int2 UnpackFlow(uint p) { return int2(int(p << 16) >> 16, int(p) >> 16); }

// ---------------------------------------------------------------------------
#if PASS == 0
// The detector's state cleared (the SDK clears it at a reset).
RWByteAddressBuffer scd : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    if (i < SCD_WORDS)
        scd.Store(i * 4, 0);
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 1
// ffx_opticalflow_prepare_luma.h (SDR path, transfer function 0, with
// afmf-linux's clamp before the byte is stored) and the luma pyramid of
// ffx_opticalflow_compute_luminance_pyramid.h (the SDK's SPD reduction: each
// level the 2x2 mean of the one below), in one dispatch: a group makes a
// 64x64 tile of level 0 and its six levels above through group-shared
// memory. `size` is the flow's; with param0 = 2 (half-resolution flow,
// afmf-linux's performance mode) each luma pixel is the mean of the frame's
// 2x2 under it. Pixels past the edge repeat the edge.
Texture2D<float4> colour : register(t0);
SamplerState linearClampLuma : register(s0);
RWTexture2D<uint> luma0 : register(u0);
RWTexture2D<uint> luma1 : register(u1);
RWTexture2D<uint> luma2 : register(u2);
RWTexture2D<uint> luma3 : register(u3);
RWTexture2D<uint> luma4 : register(u4);
RWTexture2D<uint> luma5 : register(u5);
RWTexture2D<uint> luma6 : register(u6);
groupshared uint lum0[64][64];
groupshared uint lum1[32][32];
groupshared uint tile[16][16];

uint LumaAt(int2 pos, uint2 colourSize)
{
    pos = min(pos, size - 1);
    float3 c = param0 >= 2
        ? colour.SampleLevel(linearClampLuma, (float2(pos) * 2.0 + 1.0) / float2(colourSize), 0).rgb
        : colour.Load(int3(pos, 0)).rgb;
    float fY = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    return uint(saturate(fY) * 255.0);
}

void Put(RWTexture2D<uint> t, uint k, int2 p, uint v)
{
    int2 s = max(size >> k, int2(1, 1));
    if (p.x < s.x && p.y < s.y)
        t[p] = v;
}

[RootSignature(RS)]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint cw, ch;
    colour.GetDimensions(cw, ch);
    int2 t = int2(lid.xy);
    int2 base = int2(group.xy) * 64;
    // Level 0 a pixel per thread and row (neighbouring threads, neighbouring
    // pixels: the reads and writes coalesce; a 4x4 block per thread, as
    // before, cost 2.3 ms of the 3.0 at 720p on the 890M), kept in
    // group-shared memory for the levels above.
    [unroll] for (int j = 0; j < 16; j++)
    {
        int2 q = t + int2(16 * (j & 3), 16 * (j >> 2));
        int2 pos = base + q;
        uint v = LumaAt(pos, uint2(cw, ch));
        Put(luma0, 0, pos, v);
        lum0[q.y][q.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (int k = 0; k < 4; k++)
    {
        int2 q = t + int2(16 * (k & 1), 16 * (k >> 1));
        int2 s = 2 * q;
        uint v = (lum0[s.y][s.x] + lum0[s.y][s.x + 1] + lum0[s.y + 1][s.x] + lum0[s.y + 1][s.x + 1]) / 4;
        Put(luma1, 1, (base >> 1) + q, v);
        lum1[q.y][q.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    int2 s2 = 2 * t;
    uint v2 = (lum1[s2.y][s2.x] + lum1[s2.y][s2.x + 1] + lum1[s2.y + 1][s2.x] + lum1[s2.y + 1][s2.x + 1]) / 4;
    Put(luma2, 2, (base >> 2) + t, v2);
    tile[t.y][t.x] = v2;
    GroupMemoryBarrierWithGroupSync();
    if (t.x < 8 && t.y < 8)
    {
        uint v = (tile[2 * t.y][2 * t.x] + tile[2 * t.y][2 * t.x + 1] + tile[2 * t.y + 1][2 * t.x] + tile[2 * t.y + 1][2 * t.x + 1]) / 4;
        Put(luma3, 3, (base >> 3) + t, v);
        tile[t.y][t.x + 8] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t.x < 4 && t.y < 4)
    {
        uint v = (tile[2 * t.y][8 + 2 * t.x] + tile[2 * t.y][8 + 2 * t.x + 1] + tile[2 * t.y + 1][8 + 2 * t.x] + tile[2 * t.y + 1][8 + 2 * t.x + 1]) / 4;
        Put(luma4, 4, (base >> 4) + t, v);
        tile[8 + t.y][t.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t.x < 2 && t.y < 2)
    {
        uint v = (tile[8 + 2 * t.y][2 * t.x] + tile[8 + 2 * t.y][2 * t.x + 1] + tile[8 + 2 * t.y + 1][2 * t.x] + tile[8 + 2 * t.y + 1][2 * t.x + 1]) / 4;
        Put(luma5, 5, (base >> 5) + t, v);
        tile[8 + t.y][8 + t.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t.x == 0 && t.y == 0)
    {
        uint v = (tile[8][8] + tile[8][9] + tile[9][8] + tile[9][9]) / 4;
        Put(luma6, 6, base >> 6, v);
    }
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 3
// ffx_opticalflow_generate_scd_histogram.h: nine histograms of the level-0
// luma, one per third of the picture each way.
RWTexture2D<uint> luma : register(u0);
RWByteAddressBuffer scd : register(u1);
#define LBASE 10
groupshared uint scdBuffer[256 * LBASE];
[RootSignature(RS)]
[numthreads(32, 8, 1)]
void main(uint3 iGlobalId : SV_DispatchThreadID, uint iLocalIndex : SV_GroupIndex)
{
    const uint HistogramsPerDim = 3;
    uint divX = uint(size.x) / HistogramsPerDim;
    uint divY = uint(size.y) / HistogramsPerDim;
    uint nx = iGlobalId.z % HistogramsPerDim;
    uint ny = iGlobalId.z / HistogramsPerDim;
    uint startX = divX * nx;
    uint startY = divY * ny;
    uint stopX = startX + divX;
    uint stopY = startY + divY;
    const uint bufferOffset = iLocalIndex * LBASE;
    for (int i = 0; i < LBASE; i++)
        scdBuffer[bufferOffset + i] = 0;
    GroupMemoryBarrierWithGroupSync();
    int2 coord = int2(startX + 4 * iGlobalId.x, startY + iGlobalId.y);
    if (uint(coord.x) < stopX)
    {
        for (; uint(coord.y) < stopY; coord.y += 128)
        {
            uint4 color = uint4(min(luma[coord + int2(0, 0)], 255u), min(luma[coord + int2(1, 0)], 255u),
                                min(luma[coord + int2(2, 0)], 255u), min(luma[coord + int2(3, 0)], 255u));
            color *= LBASE;
            uint scramblingOffset = iLocalIndex % LBASE;
            InterlockedAdd(scdBuffer[color.x + scramblingOffset], 1);
            InterlockedAdd(scdBuffer[color.y + scramblingOffset], 1);
            InterlockedAdd(scdBuffer[color.z + scramblingOffset], 1);
            InterlockedAdd(scdBuffer[color.w + scramblingOffset], 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint value = 0;
    for (int j = 0; j < LBASE; j++)
        value += scdBuffer[bufferOffset + j];
    uint histogramStart = 256 * iGlobalId.z;
    scd.InterlockedAdd((SCD_HIST + histogramStart + iLocalIndex) * 4, value);
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 4
// ffx_opticalflow_compute_scd_divergence.h: the histograms' divergence from
// the previous frame's, three shifts each; the last group to finish sets the
// verdict. Barriers in every reduction step (afmf-linux's fix: the SDK left
// the last six without, which holds only for one wave of 32 or more).
globallycoherent RWByteAddressBuffer scd : register(u0);
groupshared float sourceHistogram[256];
groupshared float filteredHistogram[256];
groupshared float tempBuffer[256];
groupshared float2 tempBuffer2[256];
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 iGroupId : SV_GroupID, uint iLocalIndex : SV_GroupIndex)
{
    const float Factor = 1000000.0;
    const uint WhereToStop = 3 * 9 - 1;
    const float HistogramCount = 3 * 3;
    const float Kernel[6] = { 0.0088122291, 0.027143577, 0.065114059, 0.12164907, 0.17699835, 0.20056541 };
    uint gx = iGroupId.x * 256 + iLocalIndex;
    uint gy = iGroupId.y;

    sourceHistogram[iLocalIndex] = float(scd.Load((SCD_HIST + gx) * 4));
    GroupMemoryBarrierWithGroupSync();

    const int indexToRead = int(iLocalIndex) - 5;
    float val = 0.0;
    val += Kernel[0] * sourceHistogram[clamp(indexToRead + 0, 0, 255)];
    val += Kernel[1] * sourceHistogram[clamp(indexToRead + 1, 0, 255)];
    val += Kernel[2] * sourceHistogram[clamp(indexToRead + 2, 0, 255)];
    val += Kernel[3] * sourceHistogram[clamp(indexToRead + 3, 0, 255)];
    val += Kernel[4] * sourceHistogram[clamp(indexToRead + 4, 0, 255)];
    val += Kernel[5] * sourceHistogram[clamp(indexToRead + 5, 0, 255)];
    val += Kernel[4] * sourceHistogram[clamp(indexToRead + 6, 0, 255)];
    val += Kernel[3] * sourceHistogram[clamp(indexToRead + 7, 0, 255)];
    val += Kernel[2] * sourceHistogram[clamp(indexToRead + 8, 0, 255)];
    val += Kernel[1] * sourceHistogram[clamp(indexToRead + 9, 0, 255)];
    val += Kernel[0] * sourceHistogram[clamp(indexToRead + 10, 0, 255)];
    val += 1.0;

    if (gy == 0)
    {
        if (iLocalIndex == 0)
            filteredHistogram[255] = 1.0;
        else
            filteredHistogram[iLocalIndex - 1] = val;
    }
    else if (gy == 1)
    {
        filteredHistogram[iLocalIndex] = val;
    }
    else
    {
        if (iLocalIndex == 255)
            filteredHistogram[0] = 1.0;
        else
            filteredHistogram[iLocalIndex + 1] = val;
    }
    GroupMemoryBarrierWithGroupSync();

    tempBuffer[iLocalIndex] = filteredHistogram[iLocalIndex];
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = 128; s > 0; s >>= 1)
    {
        if (iLocalIndex < s)
            tempBuffer[iLocalIndex] += tempBuffer[iLocalIndex + s];
        GroupMemoryBarrierWithGroupSync();
    }

    filteredHistogram[iLocalIndex] /= tempBuffer[0];
    float currentFilteredHistogramsValue = filteredHistogram[iLocalIndex];
    float previousHistogramsValue = asfloat(scd.Load((SCD_PREV + gx) * 4));

    tempBuffer2[iLocalIndex] = float2(
        currentFilteredHistogramsValue * log(currentFilteredHistogramsValue / previousHistogramsValue),
        previousHistogramsValue * log(previousHistogramsValue / currentFilteredHistogramsValue));
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint t = 128; t > 1; t >>= 1)
    {
        if (iLocalIndex < t)
            tempBuffer2[iLocalIndex] += tempBuffer2[iLocalIndex + t];
        GroupMemoryBarrierWithGroupSync();
    }

    if (iLocalIndex == 0)
    {
        float2 sum = tempBuffer2[0] + tempBuffer2[1];
        float resFloat = 1 - exp(-(abs(sum.x) + abs(sum.y)));
        // (A first frame divides by an empty previous histogram: the
        // verdict is ignored for the first frames anyway.)
        uint resUInt = (resFloat >= 0.0 && resFloat <= 1.0) ? uint((resFloat / HistogramCount) * Factor) : uint(Factor);
        scd.InterlockedAdd((SCD_TEMP + gy) * 4, resUInt);
        uint oldFinishedGroupCount;
        scd.InterlockedAdd((SCD_OUT + 2) * 4, 1, oldFinishedGroupCount);
        if (oldFinishedGroupCount == WhereToStop)
        {
            uint res0 = scd.Load((SCD_TEMP + 0) * 4);
            uint res1 = scd.Load((SCD_TEMP + 1) * 4);
            uint res2 = scd.Load((SCD_TEMP + 2) * 4);
            float sceneChangeValue = float(min(res0, min(res1, res2))) / Factor;
            uint history = scd.Load((SCD_OUT + 1) * 4) << 1;
            if (sceneChangeValue > 0.45f)
                history |= 1;
            scd.Store((SCD_OUT + 0) * 4, asuint(sceneChangeValue));
            scd.Store((SCD_OUT + 1) * 4, history);
            scd.Store((SCD_OUT + 2) * 4, 0);
            scd.Store((SCD_TEMP + 0) * 4, 0);
            scd.Store((SCD_TEMP + 1) * 4, 0);
            scd.Store((SCD_TEMP + 2) * 4, 0);
        }
    }
    if (gy == 1)
    {
        scd.Store((SCD_PREV + gx) * 4, asuint(currentFilteredHistogramsValue));
        scd.Store((SCD_HIST + gx) * 4, 0);
    }
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 5 || PASS == 7
// ffx_opticalflow_common.h and the callbacks' luma loads (msad4 variant:
// luma at least 1, as msad4 skips reference bytes of 0).
RWTexture2D<uint> lumaFirst : register(u0);   // the new frame
RWTexture2D<uint> lumaSecond : register(u1);  // the frame before it

uint GetPackedLuma(int width, int x, uint luma0, uint luma1, uint luma2, uint luma3)
{
    uint packedLuma = luma0 | (luma1 << 8) | (luma2 << 16) | (luma3 << 24);
    if (x < 0)
    {
        uint outOfScreenFiller = packedLuma & 0xffu;
        if (x <= -1)
            packedLuma = (packedLuma << 8) | outOfScreenFiller;
        if (x <= -2)
            packedLuma = (packedLuma << 8) | outOfScreenFiller;
        if (x <= -3)
            packedLuma = (packedLuma << 8) | outOfScreenFiller;
    }
    else if (x > width - 4)
    {
        uint outOfScreenFiller = packedLuma & 0xff000000u;
        if (x >= width - 3)
            packedLuma = (packedLuma >> 8) | outOfScreenFiller;
        if (x >= width - 2)
            packedLuma = (packedLuma >> 8) | outOfScreenFiller;
        if (x >= width - 1)
            packedLuma = (packedLuma >> 8) | outOfScreenFiller;
    }
    return packedLuma;
}

uint Sad(uint a, uint b)
{
    return msad4(a, uint2(b, 0), uint4(0, 0, 0, 0)).x;
}

uint LoadLuma(RWTexture2D<uint> t, int2 p) { return clamp(t[p], 1u, 255u); }

uint LoadFirstImagePackedLuma(int2 iPxPos)
{
    const int w = max(size.x >> level, 1);
    const int h = max(size.y >> level, 1);
    int2 a = int2(clamp(iPxPos.x, 0, max(w - 4, 0)), clamp(iPxPos.y, 0, h - 1));
    return GetPackedLuma(w, iPxPos.x, LoadLuma(lumaFirst, a), LoadLuma(lumaFirst, a + int2(1, 0)),
                         LoadLuma(lumaFirst, a + int2(2, 0)), LoadLuma(lumaFirst, a + int2(3, 0)));
}

uint LoadSecondImagePackedLuma(int2 iPxPos)
{
    const int w = max(size.x >> level, 1);
    const int h = max(size.y >> level, 1);
    int2 a = int2(clamp(iPxPos.x, 0, max(w - 4, 0)), clamp(iPxPos.y, 0, h - 1));
    return GetPackedLuma(w, iPxPos.x, LoadLuma(lumaSecond, a), LoadLuma(lumaSecond, a + int2(1, 0)),
                         LoadLuma(lumaSecond, a + int2(2, 0)), LoadLuma(lumaSecond, a + int2(3, 0)));
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 5
// ffx_opticalflow_compute_optical_flow_v5.h: four 8x8 blocks per group of 64,
// each searched +-8 pixels around the vector the coarser level predicted
// (prev = cur + v), the best of 256 candidates by SAD.
RWTexture2D<uint> flow : register(u2);
RWByteAddressBuffer scd : register(u3);

bool IsSceneChanged()
{
    // The SDK: a change for the first frames, and for four after a cut.
    uint history = scd.Load((SCD_OUT + 1) * 4);
    return frameIndex <= 5 || (history & 0xfu) != 0;
}

#define CompareSize (4 * 2)
#define SearchRadiusX (8)
#define SearchRadiusY (8)
#define SearchBufferSizeX ((CompareSize + SearchRadiusX * 2) / 4)
#define SearchBufferSizeY (CompareSize + SearchRadiusY * 2)
#define ThreadCount 64

groupshared uint pixels[CompareSize][CompareSize / 4];
groupshared uint searchBuffer[SearchBufferSizeY * SearchBufferSizeX];
groupshared uint sadMapBuffer[4][SearchRadiusY * 2][(SearchRadiusX * 2) / 4 + 1];
groupshared uint sReduce[ThreadCount];
groupshared uint sBlockSad[4];
groupshared uint sSceneChanged;

uint EncodeSearchCoord(int2 coord)
{
    // FFX_OPTICALFLOW_FIX_TOP_LEFT_BIAS: ties go to the candidate nearest the centre.
    uint2 absCoord = uint2(abs(coord - 8));
    return (absCoord.y << 12) | (absCoord.x << 8) | (uint(coord.y) << 4) | uint(coord.x);
}

int2 DecodeSearchCoord(uint bits)
{
    return int2(int(bits & 0xfu) - SearchRadiusX, int((bits >> 4) & 0xfu) - SearchRadiusY);
}

uint BlockOfLane(uint lane) { return ((lane >> 1) & 1u) | (((lane >> 5) & 1u) << 1); }

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint iLocalIndex : SV_GroupIndex)
{
    int2 iGroupId = int2(groupId.xy);
    int2 iSearchId = int2(iLocalIndex & 3u, (iLocalIndex >> 2) & 15u);
    uint iLaneToBlockId = BlockOfLane(iLocalIndex);
    int2 iPxPos = (iGroupId << 4) + iSearchId * int2(4, 1);

    const bool usePrediction = level != levelCount - 1;
    if (iLocalIndex == 0)
        sSceneChanged = IsSceneChanged() ? 1u : 0u;

    uint packedLuma = LoadFirstImagePackedLuma(iPxPos);
    uint restLaneSad = Sad(packedLuma, LoadSecondImagePackedLuma(iPxPos));

    int2 ofGroupOffset = iGroupId << 1;
    int2 pixelGroupOffset = iGroupId << 4;

    // afmf-linux: each block's SAD at the predicted vector and at rest, from
    // the 16 lanes that hold its pixels (both sums travel in one word).
    {
        int2 laneBlock = int2(iLaneToBlockId & 1u, iLaneToBlockId >> 1);
        int2 laneVector = usePrediction ? UnpackFlow(flow[ofGroupOffset + laneBlock]) : int2(0, 0);
        uint predictedLaneSad = (laneVector.x != 0 || laneVector.y != 0)
            ? Sad(packedLuma, LoadSecondImagePackedLuma(iPxPos + laneVector))
            : restLaneSad;
        sReduce[iLocalIndex] = predictedLaneSad | (restLaneSad << 16);
        GroupMemoryBarrierWithGroupSync();
        if (iLocalIndex < 4)
        {
            uint sum = 0;
            for (uint lane = 0; lane < ThreadCount; lane++)
            {
                if (BlockOfLane(lane) == iLocalIndex)
                    sum += sReduce[lane];
            }
            sBlockSad[iLocalIndex] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // Read from group-shared memory after a barrier, so the same for the
    // whole group: the branches below keep every barrier group-uniform.
    const bool sceneChanged = sSceneChanged != 0;

    [unroll] for (int block = 0; block < 4; block++)
    {
        int2 blockId = int2(block & 1, block >> 1);
        int2 currentVector = usePrediction ? UnpackFlow(flow[ofGroupOffset + blockId]) : int2(0, 0);

        // afmf-linux: a block skips its search when it matches where the
        // coarser level put it, and clearly better than at rest (keeps that
        // vector), or when it matches at rest (did not move). The SDK, on a
        // scene change, stores the zero vector without searching.
        uint predictedSad = sBlockSad[block] & 0xffffu;
        uint restSad = sBlockSad[block] >> 16;
        bool decided = true;
        int2 decidedVector = int2(0, 0);
        if (sceneChanged)
            decidedVector = int2(0, 0);
        else if (param0 != 0 && predictedSad <= param0 && predictedSad * 2 <= restSad)
            decidedVector = currentVector;
        else if (param0 != 0 && restSad <= param0)
            decidedVector = int2(0, 0);
        else
            decided = false;
        if (decided)
        {
            if (iLocalIndex == 0)
                flow[ofGroupOffset + blockId] = PackFlow(decidedVector);
            continue;
        }

        if (iLaneToBlockId == uint(block))
            pixels[iSearchId.y & 0x7][iSearchId.x & 0x1] = packedLuma;

        // LoadSearchBuffer
        int2 base = pixelGroupOffset + blockId * 8 + currentVector - int2(SearchRadiusX, SearchRadiusY);
        for (uint id = iLocalIndex; id < SearchBufferSizeX * SearchBufferSizeY; id += ThreadCount)
        {
            int idx = int(id % SearchBufferSizeX);
            int idy = int(id / SearchBufferSizeX);
            searchBuffer[id] = LoadSecondImagePackedLuma(int2(base.x + idx * 4, base.y + idy));
        }
        GroupMemoryBarrierWithGroupSync();

        // CalculateQSads2 (msad4)
        uint4 sad = uint4(0, 0, 0, 0);
        int at = iSearchId.y * SearchBufferSizeX + iSearchId.x;
        [unroll] for (int dy = 0; dy < CompareSize; dy++)
        {
            sad = msad4(pixels[dy][0], uint2(searchBuffer[at], searchBuffer[at + 1]), sad);
            sad = msad4(pixels[dy][1], uint2(searchBuffer[at + 1], searchBuffer[at + 2]), sad);
            at += SearchBufferSizeX;
        }

        // PrepareSadMap
        sadMapBuffer[0][iSearchId.y][iSearchId.x] = (sad.x << 16) | EncodeSearchCoord(int2(iSearchId.x * 4 + 0, iSearchId.y));
        sadMapBuffer[1][iSearchId.y][iSearchId.x] = (sad.y << 16) | EncodeSearchCoord(int2(iSearchId.x * 4 + 1, iSearchId.y));
        sadMapBuffer[2][iSearchId.y][iSearchId.x] = (sad.z << 16) | EncodeSearchCoord(int2(iSearchId.x * 4 + 2, iSearchId.y));
        sadMapBuffer[3][iSearchId.y][iSearchId.x] = (sad.w << 16) | EncodeSearchCoord(int2(iSearchId.x * 4 + 3, iSearchId.y));
        GroupMemoryBarrierWithGroupSync();

        // SadMapMinReduction256, through group-shared memory
        uint m = min(min(sadMapBuffer[0][iSearchId.y][iSearchId.x], sadMapBuffer[1][iSearchId.y][iSearchId.x]),
                     min(sadMapBuffer[2][iSearchId.y][iSearchId.x], sadMapBuffer[3][iSearchId.y][iSearchId.x]));
        sReduce[iLocalIndex] = m;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint s = 32; s > 0; s >>= 1)
        {
            if (iLocalIndex < s)
                sReduce[iLocalIndex] = min(sReduce[iLocalIndex], sReduce[iLocalIndex + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        uint minSad = sReduce[0];

        int2 newVector = currentVector + DecodeSearchCoord(minSad);

        // afmf-linux: the winner has to be clearly better than staying put
        // (at every level; the SDK tested level 0 alone, and only for as good).
        if ((minSad >> 16) * 2 > restSad)
            newVector = int2(0, 0);

        if (iLocalIndex == 0)
            flow[ofGroupOffset + blockId] = PackFlow(newVector);
        // Nothing of this block's is read once the next has passed its first
        // barrier; the flow store is to another block.
    }
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 6
// ffx_opticalflow_filter_optical_flow_v5.h: the vector of the 3x3
// neighbourhood nearest all the others (a vector median).
RWTexture2D<uint> flowIn : register(u0);
RWTexture2D<uint> flowOut : register(u1);
[RootSignature(RS)]
[numthreads(16, 4, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    int2 iGlobalId = int2(id);
    uint w, h;
    flowIn.GetDimensions(w, h);
    if (uint(iGlobalId.x) >= w || uint(iGlobalId.y) >= h)
        return;
    int2 tmpMV[9];
    int idx = 0;
    [unroll] for (int xx = -1; xx < 2; xx++)
    {
        [unroll] for (int yy = -1; yy < 2; yy++)
        {
            int2 p = iGlobalId + int2(xx, yy);
            // (Outside the flow the SDK's texture reads give the zero vector.)
            bool inside = p.x >= 0 && p.y >= 0 && uint(p.x) < w && uint(p.y) < h;
            tmpMV[idx] = inside ? UnpackFlow(flowIn[p]) : int2(0, 0);
            idx++;
        }
    }
    uint ret = 0xFFFFFFFF;
    [unroll] for (int i = 0; i < 9; ++i)
    {
        uint tmp = 0;
        [unroll] for (int j = 0; j < 9; ++j)
        {
            int2 delta = tmpMV[i] - tmpMV[j];
            tmp = uint(delta.x * delta.x) + (uint(delta.y * delta.y) + tmp);
        }
        ret = min((tmp << 4) | uint(i), ret);
    }
    flowOut[iGlobalId] = PackFlow(tmpMV[ret & 0xF]);
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 7
// ffx_opticalflow_scale_optical_flow_advanced_v5.h: each block of the next
// finer level takes, of the four nearest coarse vectors (doubled), the one
// that matches its 4x4 pixels at this level best.
RWTexture2D<uint> flowCoarse : register(u2);
RWTexture2D<uint> flowFine : register(u3);
RWByteAddressBuffer scdScale : register(u4);

bool IsSceneChanged()
{
    uint history = scdScale.Load((SCD_OUT + 1) * 4);
    return frameIndex <= 5 || (history & 0xfu) != 0;
}

groupshared int2 nearestVectors[4][4][4];
groupshared uint localRegion[4][4][4];
groupshared uint sads[4][4][4];
[RootSignature(RS)]
[numthreads(4, 4, 4)]
void main(uint3 id : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID)
{
    int3 iGlobalId = int3(id);
    int3 iLocalId = int3(lid);
    const bool sceneChanged = IsSceneChanged();

    uint cw, ch;
    flowCoarse.GetDimensions(cw, ch);
    int xOffset = int(lid.z & 1u) - 1 + int(id.x & 1u);
    int yOffset = int(lid.z >> 1) - 1 + int(id.y & 1u);
    int2 srcOFPos = int2(int(id.x >> 1) + xOffset, int(id.y >> 1) + yOffset);
    bool inside = srcOFPos.x >= 0 && srcOFPos.y >= 0 && uint(srcOFPos.x) < cw && uint(srcOFPos.y) < ch;
    int2 nearestVector = inside ? UnpackFlow(flowCoarse[srcOFPos]) : int2(0, 0);
    nearestVectors[iLocalId.z][iLocalId.y][iLocalId.x] = nearestVector * 2;

    const int maxY = 4;
    // (4 rows, one per z lane: WG_DEPTH is 4.)
    {
        int n = iLocalId.z;
        int2 lumaPos = int2(iGlobalId.x * 4, iGlobalId.y * maxY + n);
        localRegion[n][iLocalId.y][iLocalId.x] = LoadFirstImagePackedLuma(lumaPos);
    }
    GroupMemoryBarrierWithGroupSync();

    uint sad = 0;
    for (int m = 0; m < maxY; m++)
    {
        int2 lumaPos = int2(iGlobalId.x * 4, iGlobalId.y * maxY + m) + nearestVector;
        sad += Sad(localRegion[m][iLocalId.y][iLocalId.x], LoadSecondImagePackedLuma(lumaPos));
    }
    sads[iLocalId.z][iLocalId.y][iLocalId.x] = sad;
    GroupMemoryBarrierWithGroupSync();

    if (iLocalId.z == 0)
    {
        uint bestSad = 0xffffffff;
        uint bestId = 0;
        for (int k = 0; k < 4; k++)
        {
            if (sads[k][iLocalId.y][iLocalId.x] < bestSad)
            {
                bestSad = sads[k][iLocalId.y][iLocalId.x];
                bestId = k;
            }
        }
        int2 outputVector = sceneChanged ? int2(0, 0) : nearestVectors[bestId][iLocalId.y][iLocalId.x];
        flowFine[iGlobalId.xy] = PackFlow(outputVector);
    }
}
#endif

// ---------------------------------------------------------------------------
#if PASS == 8
// afmf-linux's shaders/afmf_interpolate.comp: both frames warped halfway
// along the motion and averaged; where the two warps disagree, the current
// frame's own pixel; on a scene cut or motion beyond what is believed, a
// fallback (param0: 0 the previous frame, 1 a blend of both, 2 the current
// frame); a pixel the same in both frames on a moving block (an overlay drawn
// into the scene) kept as it is.
//
// Ours on top of it: the vector is looked up where the content that lands on
// the pixel sits in the current frame (once more along the vector the pixel
// itself has, so a silhouette's edge takes its own block's motion rather
// than its neighbour's), and of it and the four block vectors around that
// place the one whose two warps agree best is taken (at an edge between two
// motions one of them matches; the smooth one wins ties); and where the warps
// still disagree (covered or uncovered content), the side that saw it alone
// rather than the current pixel unmoved (bit 2 of param0). `level` is the
// flow's scale: 1, or 2 for half-resolution flow (16-pixel blocks).
Texture2D<float4> prevColour : register(t0);
Texture2D<float4> curColour : register(t1);
SamplerState linearClamp : register(s0);
RWTexture2D<uint> flow : register(u0);
RWByteAddressBuffer scd : register(u1);
RWTexture2D<float4> outColour : register(u2);

float FlowScale() { return float(max(level, 1u)); }

float2 BlockVector(int2 b, int2 last)
{
    return float2(UnpackFlow(flow[clamp(b, int2(0, 0), last)])) * FlowScale();
}

// The smooth field at `y`, and the cell's four block vectors.
float2 FlowAt(float2 y, out float2 corners[4])
{
    uint fw, fh;
    flow.GetDimensions(fw, fh);
    int2 last = int2(fw, fh) - 1;
    float2 b = y / (8.0 * FlowScale()) - 0.5;
    int2 b0 = int2(floor(b));
    float2 f = saturate(b - float2(b0));
    corners[0] = BlockVector(b0, last);
    corners[1] = BlockVector(b0 + int2(1, 0), last);
    corners[2] = BlockVector(b0 + int2(0, 1), last);
    corners[3] = BlockVector(b0 + int2(1, 1), last);
    return lerp(lerp(corners[0], corners[1], f.x), lerp(corners[2], corners[3], f.x), f.y);
}

// How much the two warps along `v` disagree (afmf-linux's measure: the
// largest channel's difference against the local level).
float Disagreement(float2 y, float2 v, float2 invSize, out float4 fromCur, out float4 fromPrev)
{
    fromCur = curColour.SampleLevel(linearClamp, (y - 0.5 * v) * invSize, 0);
    fromPrev = prevColour.SampleLevel(linearClamp, (y + 0.5 * v) * invSize, 0);
    float3 diff = abs(fromCur.rgb - fromPrev.rgb);
    float lvl = 0.5 * (dot(fromCur.rgb, (1.0 / 3.0).xxx) + dot(fromPrev.rgb, (1.0 / 3.0).xxx));
    return max(diff.r, max(diff.g, diff.b)) / (lvl + 0.05);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    int2 pix = int2(id);
    if (pix.x >= size.x || pix.y >= size.y)
        return;
    float2 invSize = 1.0 / float2(size);
    float2 y = float2(pix) + 0.5;

    bool sceneChanged = (scd.Load((SCD_OUT + 1) * 4) & 1u) != 0u;
    float2 corners[4];
    float2 v = FlowAt(y, corners);
    v = FlowAt(y - 0.5 * v, corners);

    float4 fromCur, fromPrev;
    float best = Disagreement(y, v, invSize, fromCur, fromPrev);
    [unroll] for (int i = 0; i < 4; i++)
    {
        float4 c, p;
        // (A small handicap: the smooth vector where both match.)
        float d = Disagreement(y, corners[i], invSize, c, p) + 0.02;
        if (d < best)
        {
            best = d;
            v = corners[i];
            fromCur = c;
            fromPrev = p;
        }
    }
    bool trusted = !sceneChanged && dot(v, v) <= param1 * param1;
    uint fallbackMode = param0 & 3u;
    bool occlusion = (param0 & 4u) != 0u;

    if (trusted && param2 > 0.0 && dot(v, v) > 0.0)
    {
        float4 atCur = curColour.Load(int3(pix, 0));
        float4 atPrev = prevColour.Load(int3(pix, 0));
        float3 diff = abs(atCur.rgb - atPrev.rgb);
        if (max(diff.r, max(diff.g, diff.b)) <= param2)
        {
            outColour[pix] = atCur;
            return;
        }
    }
    float4 colour;
    if (trusted)
    {
        // How little the warps are believed (0 where they agree, nearly
        // everywhere).
        float doubt = smoothstep(0.15, 0.6, best);
        colour = 0.5 * (fromCur + fromPrev);
        if (doubt > 0.0)
        {
            float4 alone;
            if (occlusion)
            {
                // Ours: where the warps disagree, content is covered or
                // uncovered between the frames (or the vector is wrong), and
                // their mean draws both sides: a doubled edge, a smear. One
                // side alone is taken, the one that saw it: the current
                // frame's if its block there moves as `v` does (the content
                // is in it, as uncovered background or the object itself),
                // the previous frame's if not (there the current frame shows
                // what covered it). The current pixel unmoved (afmf-linux's,
                // `VICTORY_INTERP_OCCLUSION=0`) puts the content at the end
                // of its motion while its neighbours are midway: the doubled
                // edges of fast turns.
                uint fw, fh;
                flow.GetDimensions(fw, fh);
                int2 cell = int2(floor((y - 0.5 * v) / (8.0 * FlowScale())));
                float2 own = BlockVector(cell, int2(fw, fh) - 1);
                float2 dv = own - v;
                bool curSaw = dot(dv, dv) <= max(4.0, 0.0625 * dot(v, v));
                alone = curSaw ? fromCur : fromPrev;
            }
            else
            {
                alone = curColour.Load(int3(pix, 0));
            }
            colour = lerp(colour, alone, doubt);
        }
    }
    else if (fallbackMode == 1)
    {
        colour = 0.5 * (curColour.SampleLevel(linearClamp, y * invSize, 0) + prevColour.SampleLevel(linearClamp, y * invSize, 0));
    }
    else if (fallbackMode == 2)
    {
        colour = curColour.Load(int3(pix, 0));
    }
    else
    {
        colour = prevColour.Load(int3(pix, 0));
    }
    outColour[pix] = colour;
}
#endif
