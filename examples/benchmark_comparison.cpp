#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <iomanip>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <map>

// ============================================================================
// 外部函数声明 (kernel-only，不包括排序)
// ============================================================================

extern "C" void extractScores(
    cudaStream_t stream,
    int batch_size, int num_boxes,
    const float* d_input,
    int* d_indices, float* d_scores, int* d_classes);

extern "C" void nonBlockNmsKernelOnly(
    cudaStream_t stream,
    int batch_size, int num_boxes,
    float score_threshold, float iou_threshold,
    int max_output_boxes,
    const float* d_input,
    int* d_output_count, float* d_output_boxes,
    int* d_output_classes, float* d_output_scores,
    const int* d_sorted_indices, const float* d_sorted_scores, const int* d_sorted_classes);

extern "C" void blockNmsKernelOnly(
    cudaStream_t stream,
    int batch_size, int num_boxes,
    float score_threshold, float iou_threshold,
    int max_output_boxes,
    int block_size, int overlap_extension,
    const float* d_input,
    int* d_output_count, float* d_output_boxes,
    int* d_output_classes, float* d_output_scores,
    const int* d_sorted_indices, const float* d_sorted_scores, const int* d_sorted_classes);

// ============================================================================
// 数据结构
// ============================================================================

struct Detection {
    int class_id;
    float score;
    float x, y, w, h;
};

bool compareDetection(const Detection& a, const Detection& b) {
    if (a.class_id != b.class_id) return a.class_id < b.class_id;
    if (std::abs(a.score - b.score) > 0.001f) return a.score > b.score;
    if (std::abs(a.x - b.x) > 0.001f) return a.x < b.x;
    if (std::abs(a.y - b.y) > 0.001f) return a.y < b.y;
    return false;
}

struct RunResult {
    float time_ms;
    int detections;
    std::vector<Detection> dets;
};

// ============================================================================
// 工具函数
// ============================================================================

// 读取 GPU 检测输出并排序
std::vector<Detection> readDetections(int count, int max_output_boxes,
    float* d_scores, float* d_boxes, int* d_classes)
{
    std::vector<Detection> out;
    if (count <= 0) return out;
    int n = std::min(count, max_output_boxes);

    std::vector<float> hs(n), hb(n * 4);
    std::vector<int>   hc(n);
    cudaMemcpy(hs.data(), d_scores, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), d_boxes, n * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), d_classes, n * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++) {
        Detection d;
        d.class_id = hc[i];
        d.score    = hs[i];
        d.x = hb[i * 4 + 0]; d.y = hb[i * 4 + 1];
        d.w = hb[i * 4 + 2]; d.h = hb[i * 4 + 3];
        out.push_back(d);
    }
    std::sort(out.begin(), out.end(), compareDetection);
    return out;
}

// 比较两个排序后的检测结果
int countMismatches(const std::vector<Detection>& a, const std::vector<Detection>& b) {
    if (a.size() != b.size())
        return std::abs((int)(a.size() - b.size())) + 1000;

    int m = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].class_id != b[i].class_id) m++;
        if (std::abs(a[i].score - b[i].score) > 0.001f) m++;
        if (std::abs(a[i].x - b[i].x) > 0.001f) m++;
        if (std::abs(a[i].y - b[i].y) > 0.001f) m++;
    }
    return m;
}

// 计时 kernel (不分块)
float timeNonBlockMs(cudaStream_t stream,
    int batch_size, int num_boxes,
    float score_thr, float iou_thr, int max_out,
    const float* d_input,
    int* d_counts, float* d_boxes, int* d_classes, float* d_scores,
    const int* d_sorted_idx, const float* d_sorted_sc, const int* d_sorted_cls)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(start, stream);
    nonBlockNmsKernelOnly(stream, batch_size, num_boxes, score_thr, iou_thr, max_out,
           d_input, d_counts, d_boxes, d_classes, d_scores,
           d_sorted_idx, d_sorted_sc, d_sorted_cls);
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms;
}

// 计时 kernel (分块)
float timeBlockMs(cudaStream_t stream, int block_sz, int overlap_sz,
    int batch_size, int num_boxes,
    float score_thr, float iou_thr, int max_out,
    const float* d_input,
    int* d_counts, float* d_boxes, int* d_classes, float* d_scores,
    const int* d_sorted_idx, const float* d_sorted_sc, const int* d_sorted_cls)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(start, stream);
    blockNmsKernelOnly(stream, batch_size, num_boxes, score_thr, iou_thr, max_out,
           block_sz, overlap_sz,
           d_input, d_counts, d_boxes, d_classes, d_scores,
           d_sorted_idx, d_sorted_sc, d_sorted_cls);
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms;
}

// ============================================================================
// 构建块内排序的索引 (每块独立按分数降序)
// ============================================================================
void buildBlockSorted(
    int num_boxes, int block_size,
    const int* h_indices, const float* h_sc, const int* h_cls,
    int* blk_idx, float* blk_sc, int* blk_cls)
{
    int num_blocks = (num_boxes + block_size - 1) / block_size;
    for (int blk = 0; blk < num_blocks; blk++) {
        int start = blk * block_size;
        int end   = std::min(start + block_size, num_boxes);
        int count = end - start;

        std::vector<int> order(count);
        for (int i = 0; i < count; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int i, int j) {
            return h_sc[start + i] > h_sc[start + j];
        });

        for (int i = 0; i < count; i++) {
            int src = start + order[i];
            blk_idx[start + i] = h_indices[src];
            blk_sc[start + i]  = h_sc[src];
            blk_cls[start + i] = h_cls[src];
        }
    }
}

// ============================================================================
// 主 benchmark 函数
// ============================================================================

int main() {
    const int WARMUP = 2;
    const int ITERS  = 5;
    const int batch_size = 1;
    const int max_output_boxes = 11000;
    const float score_threshold = 0.1f;   // 所有框参与比较
    const float iou_threshold = 0.5f;

    std::vector<int> box_counts = {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000};

    // 分块参数配置
    struct BlockConfig { int block_size; int overlap; const char* label; };
    std::vector<BlockConfig> configs = {
        {50,  25,  "block=50, overlap=25" },
        {100, 50,  "block=100, overlap=50"},
        {100, 100, "block=100, overlap=100"},
        {100, 200, "block=100, overlap=200"},
        {200, 100, "block=200, overlap=100"},
    };

    std::cout << "\n"
              << "================================================================================" << std::endl
              << "  NMS Benchmark: Block vs Non-Block Speed Comparison" << std::endl
              << "  Non-block: global sort + full O(N^2) scan" << std::endl
              << "  Block:     block-local sort + limited-range scan per block" << std::endl
              << "================================================================================" << std::endl
              << std::endl
              << "Params: batch=" << batch_size << ", score_thr=" << score_threshold
              << ", iou_thr=" << iou_threshold << ", max_output=" << max_output_boxes << std::endl
              << "Setup:  Non-block uses global sort; Block uses per-block local sort" << std::endl
              << "Timing: " << WARMUP << " warmup + " << ITERS << " timed runs (median)" << std::endl
              << "  Note: block NMS result equality depends on overlap parameter!" << std::endl
              << std::string(80, '-') << std::endl
              << std::endl;

    // =========================================================================
    // 主循环：每个 box count
    // =========================================================================

    // 非分块 baseline (每个 N 只跑一次，使用全局排序)
    std::vector<RunResult> baseline_results;

    for (int num_boxes : box_counts) {
        std::cout << "=== " << num_boxes << " boxes ===" << std::endl;

        // ---- 生成固定数据 (网格排列，不重叠) ----
        const size_t input_sz = batch_size * 84 * num_boxes;
        float* h_input = new float[input_sz];
        {
            int cols = (int)std::ceil(std::sqrt((float)num_boxes));
            float cell_w = 1.0f / cols;
            for (int idx = 0; idx < num_boxes; idx++) {
                int base = idx * 84;
                int row = idx / cols;
                int col = idx % cols;
                float cx = (col + 0.5f) * cell_w;
                float cy = (row + 0.5f) * cell_w;
                float hw = cell_w * 0.45f;
                h_input[base + 0] = cx;
                h_input[base + 1] = cy;
                h_input[base + 2] = hw * 2;
                h_input[base + 3] = hw * 2;
                h_input[base + 4 + 0] = 10.0f;
                for (int c = 1; c < 80; c++)
                    h_input[base + 4 + c] = -10.0f;
            }
        }

        // ---- GPU 内存分配 ----
        float *d_input, *d_boxes, *d_scores;
        int *d_classes, *d_counts;
        int *d_sorted_idx;
        float *d_sorted_sc;
        int *d_sorted_cls;

        cudaMalloc(&d_input,      input_sz * sizeof(float));
        cudaMalloc(&d_boxes,      batch_size * max_output_boxes * 4 * sizeof(float));
        cudaMalloc(&d_scores,     batch_size * max_output_boxes * sizeof(float));
        cudaMalloc(&d_classes,    batch_size * max_output_boxes * sizeof(int));
        cudaMalloc(&d_counts,     batch_size * sizeof(int));
        cudaMalloc(&d_sorted_idx, batch_size * num_boxes * sizeof(int));
        cudaMalloc(&d_sorted_sc,  batch_size * num_boxes * sizeof(float));
        cudaMalloc(&d_sorted_cls, batch_size * num_boxes * sizeof(int));

        cudaMemcpy(d_input, h_input, input_sz * sizeof(float), cudaMemcpyHostToDevice);

        cudaStream_t stream;
        cudaStreamCreate(&stream);

        // ---- Step 1: GPU 提取分数 ----
        extractScores(stream, batch_size, num_boxes, d_input,
                      d_sorted_idx, d_sorted_sc, d_sorted_cls);

        int* h_indices = new int[num_boxes];
        float* h_sc = new float[num_boxes];
        int* h_cls = new int[num_boxes];

        cudaMemcpy(h_indices, d_sorted_idx, num_boxes * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc, d_sorted_sc, num_boxes * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_cls, d_sorted_cls, num_boxes * sizeof(int), cudaMemcpyDeviceToHost);

        // ---- Step 2a: 全局排序 (给 non-block NMS 使用) ----
        int* global_idx = new int[num_boxes];
        float* global_sc = new float[num_boxes];
        int* global_cls = new int[num_boxes];

        {
            std::vector<int> order(num_boxes);
            for (int i = 0; i < num_boxes; i++) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int i, int j) {
                return h_sc[i] > h_sc[j];
            });
            for (int i = 0; i < num_boxes; i++) {
                int src = order[i];
                global_idx[i] = h_indices[src];
                global_sc[i]  = h_sc[src];
                global_cls[i] = h_cls[src];
            }
        }

        // 上传全局排序到 GPU
        cudaMemcpy(d_sorted_idx, global_idx, num_boxes * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sorted_sc,  global_sc,  num_boxes * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sorted_cls, global_cls, num_boxes * sizeof(int), cudaMemcpyHostToDevice);

        // ---- Baseline: Non-block NMS (全局排序) ----
        std::cout << "  Baseline (non-block, global sort): " << std::flush;

        for (int i = 0; i < WARMUP; i++) {
            cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
            cudaStreamSynchronize(stream);
            nonBlockNmsKernelOnly(stream, batch_size, num_boxes,
                                  score_threshold, iou_threshold, max_output_boxes,
                                  d_input, d_counts, d_boxes, d_classes, d_scores,
                                  d_sorted_idx, d_sorted_sc, d_sorted_cls);
        }

        std::vector<float> times;
        for (int i = 0; i < ITERS; i++) {
            float t = timeNonBlockMs(stream,
                                   batch_size, num_boxes,
                                   score_threshold, iou_threshold, max_output_boxes,
                                   d_input, d_counts, d_boxes, d_classes, d_scores,
                                   d_sorted_idx, d_sorted_sc, d_sorted_cls);
            times.push_back(t);
        }
        std::sort(times.begin(), times.end());
        float median_t = times[ITERS / 2];

        int ref_count = 0;
        cudaMemcpy(&ref_count, d_counts, sizeof(int), cudaMemcpyDeviceToHost);
        auto ref_dets = readDetections(ref_count, max_output_boxes, d_scores, d_boxes, d_classes);

        RunResult ref;
        ref.time_ms = median_t;
        ref.detections = ref_count;
        ref.dets = ref_dets;
        baseline_results.push_back(ref);

        std::cout << std::fixed << std::setprecision(3) << median_t
                  << " ms, " << ref_count << " kept" << std::endl;

        // ---- Block NMS: 测试多个配置 (块内排序) ----
        std::cout << "  Block variants (block-local sort):" << std::endl;

        std::cout << "    " << std::left << std::setw(30) << "config"
                  << std::setw(12) << "time(ms)" << std::setw(10) << "speedup"
                  << std::setw(12) << "detections" << "result match" << std::endl;
        std::cout << "    " << std::string(80, '-') << std::endl;

        for (auto& cfg : configs) {
            if (cfg.block_size > num_boxes) continue;

            // Step 2b: 块内排序 (每块独立排序，不跨块)
            int* blk_idx = new int[num_boxes];
            float* blk_sc = new float[num_boxes];
            int* blk_cls = new int[num_boxes];
            buildBlockSorted(num_boxes, cfg.block_size, h_indices, h_sc, h_cls,
                           blk_idx, blk_sc, blk_cls);

            cudaMemcpy(d_sorted_idx, blk_idx, num_boxes * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(d_sorted_sc,  blk_sc,  num_boxes * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_sorted_cls, blk_cls, num_boxes * sizeof(int), cudaMemcpyHostToDevice);

            delete[] blk_idx;
            delete[] blk_sc;
            delete[] blk_cls;

            // warmup
            for (int i = 0; i < WARMUP; i++) {
                cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
                cudaStreamSynchronize(stream);
                blockNmsKernelOnly(stream, batch_size, num_boxes,
                                   score_threshold, iou_threshold, max_output_boxes,
                                   cfg.block_size, cfg.overlap,
                                   d_input, d_counts, d_boxes, d_classes, d_scores,
                                   d_sorted_idx, d_sorted_sc, d_sorted_cls);
            }

            // timed
            std::vector<float> bt;
            for (int i = 0; i < ITERS; i++) {
                float t = timeBlockMs(stream, cfg.block_size, cfg.overlap,
                    batch_size, num_boxes,
                    score_threshold, iou_threshold, max_output_boxes,
                    d_input, d_counts, d_boxes, d_classes, d_scores,
                    d_sorted_idx, d_sorted_sc, d_sorted_cls);
                bt.push_back(t);
            }
            std::sort(bt.begin(), bt.end());
            float bt_median = bt[ITERS / 2];

            int bcount = 0;
            cudaMemcpy(&bcount, d_counts, sizeof(int), cudaMemcpyDeviceToHost);
            auto bdets = readDetections(bcount, max_output_boxes, d_scores, d_boxes, d_classes);
            int mismatches = countMismatches(ref_dets, bdets);
            float speedup = (bt_median > 0.001f) ? median_t / bt_median : 0.0f;

            std::cout << "    " << std::left << std::setw(30) << cfg.label
                      << std::fixed << std::setprecision(3) << std::setw(12) << bt_median
                      << std::setprecision(2) << std::setw(10) << speedup << "x"
                      << std::setw(12) << bcount;

            if (mismatches == 0 && bcount == ref_count)
                std::cout << "IDENTICAL" << std::endl;
            else
                std::cout << mismatches << " diffs" << std::endl;
        }

        std::cout << std::endl;

        // ---- 清理 ----
        delete[] h_input;
        delete[] h_indices;
        delete[] h_sc;
        delete[] h_cls;
        delete[] global_idx;
        delete[] global_sc;
        delete[] global_cls;

        cudaFree(d_input);
        cudaFree(d_boxes);
        cudaFree(d_scores);
        cudaFree(d_classes);
        cudaFree(d_counts);
        cudaFree(d_sorted_idx);
        cudaFree(d_sorted_sc);
        cudaFree(d_sorted_cls);
        cudaStreamDestroy(stream);

        cudaDeviceSynchronize();
    }

    // =========================================================================
    // SUMMARY TABLE (块内排序 vs 全局排序)
    // =========================================================================
    std::cout << "\n\n"
              << "================================================================================\n"
              << "  SUMMARY: Non-block (global sort) vs Block (block-local sort, blk=100,ovlp=50)\n"
              << "================================================================================\n\n";

    printf(" %7s | %12s | %12s | %8s | %8s | %8s | %8s\n",
           "boxes", "non-block ms", "block ms", "speedup",
           "nb kept", "bl kept", "match");

    std::cout << std::string(85, '-') << std::endl;
    double avg_speedup = 0;
    int consistent = 0;

    const int SUM_BLOCK = 100;
    const int SUM_OVERLAP = 50;

    for (size_t bi = 0; bi < box_counts.size(); bi++) {
        int num_boxes = box_counts[bi];
        auto& ref = baseline_results[bi];

        const size_t input_sz = batch_size * 84 * num_boxes;
        float* h_input = new float[input_sz];
        {
            int cols = (int)std::ceil(std::sqrt((float)num_boxes));
            float cell_w = 1.0f / cols;
            for (int idx = 0; idx < num_boxes; idx++) {
                int base = idx * 84;
                int row = idx / cols;
                int col = idx % cols;
                float cx = (col + 0.5f) * cell_w;
                float cy = (row + 0.5f) * cell_w;
                float hw = cell_w * 0.45f;
                h_input[base + 0] = cx;
                h_input[base + 1] = cy;
                h_input[base + 2] = hw * 2;
                h_input[base + 3] = hw * 2;
                h_input[base + 4 + 0] = 10.0f;
                for (int c = 1; c < 80; c++)
                    h_input[base + 4 + c] = -10.0f;
            }
        }

        float *d_in, *d_bx, *d_sc;
        int *d_cl, *d_cnt, *d_si;
        float *d_ss;
        int *d_scl;
        cudaMalloc(&d_in,  input_sz * sizeof(float));
        cudaMalloc(&d_bx,  batch_size * max_output_boxes * 4 * sizeof(float));
        cudaMalloc(&d_sc,  batch_size * max_output_boxes * sizeof(float));
        cudaMalloc(&d_cl,  batch_size * max_output_boxes * sizeof(int));
        cudaMalloc(&d_cnt, batch_size * sizeof(int));
        cudaMalloc(&d_si,  batch_size * num_boxes * sizeof(int));
        cudaMalloc(&d_ss,  batch_size * num_boxes * sizeof(float));
        cudaMalloc(&d_scl, batch_size * num_boxes * sizeof(int));
        cudaMemcpy(d_in, h_input, input_sz * sizeof(float), cudaMemcpyHostToDevice);

        cudaStream_t s;
        cudaStreamCreate(&s);

        extractScores(s, batch_size, num_boxes, d_in, d_si, d_ss, d_scl);

        int* hi = new int[num_boxes];
        float* hs = new float[num_boxes];
        int* hc = new int[num_boxes];
        cudaMemcpy(hi, d_si, num_boxes * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hs, d_ss, num_boxes * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hc, d_scl, num_boxes * sizeof(int), cudaMemcpyDeviceToHost);

        // 块内排序 (非全局排序)
        int* blk_idx = new int[num_boxes];
        float* blk_sc = new float[num_boxes];
        int* blk_cls = new int[num_boxes];
        buildBlockSorted(num_boxes, SUM_BLOCK, hi, hs, hc, blk_idx, blk_sc, blk_cls);

        cudaMemcpy(d_si, blk_idx, num_boxes * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss, blk_sc,  num_boxes * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scl, blk_cls, num_boxes * sizeof(int), cudaMemcpyHostToDevice);

        delete[] h_input; delete[] hi; delete[] hs; delete[] hc;
        delete[] blk_idx; delete[] blk_sc; delete[] blk_cls;

        // warmup
        for (int i = 0; i < WARMUP; i++) {
            cudaMemsetAsync(d_cnt, 0, batch_size * sizeof(int), s);
            cudaStreamSynchronize(s);
            blockNmsKernelOnly(s, batch_size, num_boxes,
                               score_threshold, iou_threshold, max_output_boxes,
                               SUM_BLOCK, SUM_OVERLAP,
                               d_in, d_cnt, d_bx, d_cl, d_sc,
                               d_si, d_ss, d_scl);
        }

        std::vector<float> btt;
        for (int i = 0; i < ITERS; i++) {
            float bt = timeBlockMs(s, SUM_BLOCK, SUM_OVERLAP,
                batch_size, num_boxes,
                score_threshold, iou_threshold, max_output_boxes,
                d_in, d_cnt, d_bx, d_cl, d_sc,
                d_si, d_ss, d_scl);
            btt.push_back(bt);
        }
        std::sort(btt.begin(), btt.end());
        float block_t = btt[ITERS / 2];

        int bc = 0;
        cudaMemcpy(&bc, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
        auto bd = readDetections(bc, max_output_boxes, d_sc, d_bx, d_cl);
        int mm = countMismatches(ref.dets, bd);
        float sp = (block_t > 0.001f) ? ref.time_ms / block_t : 0.0f;
        avg_speedup += sp;
        if (mm == 0 && bc == ref.detections) consistent++;

        printf(" %7d | %12.3f | %12.3f | %7.2fx | %8d | %8d | %8s\n",
               num_boxes, ref.time_ms, block_t, sp,
               ref.detections, bc, mm == 0 ? "OK" : "!=");

        cudaFree(d_in); cudaFree(d_bx); cudaFree(d_sc);
        cudaFree(d_cl); cudaFree(d_cnt);
        cudaFree(d_si); cudaFree(d_ss); cudaFree(d_scl);
        cudaStreamDestroy(s);
    }

    avg_speedup /= box_counts.size();
    std::cout << std::string(85, '-') << std::endl;
    printf(" Average speedup: %.2fx   |  Consistency: %d/%d\n",
           avg_speedup, consistent, (int)box_counts.size());
    std::cout << std::string(85, '=') << std::endl;

    // =========================================================================
    // 结论
    // =========================================================================
    std::cout << "\nCONCLUSION:\n";
    std::cout << "  - Non-block: global sort + full O(N^2) comparison (guarantees correct)\n";
    std::cout << "  - Block:     block-local sort + limited-range scan (approximation)\n";
    std::cout << "  - Block method avoids global sort and limits comparison scope\n";
    std::cout << "  - Speed advantage increases with N as non-block pays O(N^2) cost\n";
    std::cout << std::endl;

    return 0;
}