#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstring>

// ============================================================================
// 共享的工具函数
// ============================================================================

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float calculateIoU(
    float x1, float y1, float w1, float h1,
    float x2, float y2, float w2, float h2) {
    
    float left1 = x1 - w1 / 2.0f;
    float right1 = x1 + w1 / 2.0f;
    float top1 = y1 - h1 / 2.0f;
    float bottom1 = y1 + h1 / 2.0f;
    
    float left2 = x2 - w2 / 2.0f;
    float right2 = x2 + w2 / 2.0f;
    float top2 = y2 - h2 / 2.0f;
    float bottom2 = y2 + h2 / 2.0f;
    
    float inter_left = max(left1, left2);
    float inter_right = min(right1, right2);
    float inter_top = max(top1, top2);
    float inter_bottom = min(bottom1, bottom2);
    
    float inter_width = max(0.0f, inter_right - inter_left);
    float inter_height = max(0.0f, inter_bottom - inter_top);
    float intersection = inter_width * inter_height;
    
    float area1 = w1 * h1;
    float area2 = w2 * h2;
    float union_area = area1 + area2 - intersection;
    
    if (union_area < 1e-8f) return 0.0f;
    return intersection / union_area;
}

// ============================================================================
// KERNEL 1: 不分块 NMS — 完全 O(N²)，每个框与所有前面的框比较
// ============================================================================

__global__ void nonBlockNmsKernel(
    const int batch_size,
    const int num_boxes,
    const float score_threshold,
    const float iou_threshold,
    const int max_output_boxes,
    const float* input_data,
    int* output_count,
    float* output_boxes,
    int* output_classes,
    float* output_scores,
    const int* sorted_indices,
    const float* sorted_scores,
    const int* sorted_classes
) {
    int b = blockIdx.x;
    int idx = threadIdx.x + blockIdx.y * blockDim.x;
    
    if (b >= batch_size || idx >= num_boxes) return;
    
    int box_idx = sorted_indices[b * num_boxes + idx];
    float box_score = sorted_scores[b * num_boxes + idx];
    int box_class = sorted_classes[b * num_boxes + idx];
    
    if (box_score < score_threshold) return;
    
    // 非分块：与所有前面的高分框逐一比较（完整 O(N²) 扫描）
    bool suppressed = false;
    for (int j = 0; j < idx; j++) {
        int prev_box_idx = sorted_indices[b * num_boxes + j];
        float prev_score = sorted_scores[b * num_boxes + j];
        int prev_class = sorted_classes[b * num_boxes + j];
        
        if (prev_class != box_class) continue;
        if (prev_score < score_threshold) continue;
        
        int off_curr = b * 84 * num_boxes + box_idx * 84;
        int off_prev = b * 84 * num_boxes + prev_box_idx * 84;
        
        float x1 = input_data[off_curr];
        float y1 = input_data[off_curr + 1];
        float w1 = input_data[off_curr + 2];
        float h1 = input_data[off_curr + 3];
        
        float x2 = input_data[off_prev];
        float y2 = input_data[off_prev + 1];
        float w2 = input_data[off_prev + 2];
        float h2 = input_data[off_prev + 3];
        
        float iou = calculateIoU(x1, y1, w1, h1, x2, y2, w2, h2);
        
        if (iou > iou_threshold) {
            suppressed = true;
            break;
        }
    }
    
    if (suppressed) return;
    
    int pos = atomicAdd(&output_count[b], 1);
    if (pos < max_output_boxes) {
        int off = b * 84 * num_boxes + box_idx * 84;
        
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 0] = input_data[off];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 1] = input_data[off + 1];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 2] = input_data[off + 2];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 3] = input_data[off + 3];
        
        output_classes[b * max_output_boxes + pos] = box_class;
        output_scores[b * max_output_boxes + pos] = box_score;
    }
}

// ============================================================================
// KERNEL 2: 分块 NMS — 只与同块及重叠区域内的前面的框比较
// ============================================================================

__global__ void blockNmsKernel(
    const int batch_size,
    const int num_boxes,
    const float score_threshold,
    const float iou_threshold,
    const int max_output_boxes,
    const int block_size,
    const int overlap_extension,
    const float* input_data,
    int* output_count,
    float* output_boxes,
    int* output_classes,
    float* output_scores,
    const int* sorted_indices,
    const float* sorted_scores,
    const int* sorted_classes
) {
    int b = blockIdx.x;
    int idx = threadIdx.x + blockIdx.y * blockDim.x;
    
    if (b >= batch_size || idx >= num_boxes) return;
    
    int box_idx = sorted_indices[b * num_boxes + idx];
    float box_score = sorted_scores[b * num_boxes + idx];
    int box_class = sorted_classes[b * num_boxes + idx];
    
    if (box_score < score_threshold) return;
    
    // 分块：只搜索当前块 + 前向 overlap 范围内的框
    int current_block = idx / block_size;
    int search_start = max(0, current_block * block_size - overlap_extension);
    
    bool suppressed = false;
    for (int j = search_start; j < idx; j++) {
        int prev_box_idx = sorted_indices[b * num_boxes + j];
        float prev_score = sorted_scores[b * num_boxes + j];
        int prev_class = sorted_classes[b * num_boxes + j];
        
        if (prev_class != box_class) continue;
        if (prev_score < score_threshold) continue;
        
        int off_curr = b * 84 * num_boxes + box_idx * 84;
        int off_prev = b * 84 * num_boxes + prev_box_idx * 84;
        
        float x1 = input_data[off_curr];
        float y1 = input_data[off_curr + 1];
        float w1 = input_data[off_curr + 2];
        float h1 = input_data[off_curr + 3];
        
        float x2 = input_data[off_prev];
        float y2 = input_data[off_prev + 1];
        float w2 = input_data[off_prev + 2];
        float h2 = input_data[off_prev + 3];
        
        float iou = calculateIoU(x1, y1, w1, h1, x2, y2, w2, h2);
        
        if (iou > iou_threshold) {
            suppressed = true;
            break;
        }
    }
    
    if (suppressed) return;
    
    int pos = atomicAdd(&output_count[b], 1);
    if (pos < max_output_boxes) {
        int off = b * 84 * num_boxes + box_idx * 84;
        
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 0] = input_data[off];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 1] = input_data[off + 1];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 2] = input_data[off + 2];
        output_boxes[b * max_output_boxes * 4 + pos * 4 + 3] = input_data[off + 3];
        
        output_classes[b * max_output_boxes + pos] = box_class;
        output_scores[b * max_output_boxes + pos] = box_score;
    }
}

// ============================================================================
// 评分提取 Kernel（CPU 版本，在 benchmark 侧完成排序）
// 这里只提供 GPU kernel，实际的排序在 CPU 侧进行
// ============================================================================

__global__ void extractScoresKernel(
    const int batch_size,
    const int num_boxes,
    const float* input_data,
    int* sorted_indices,
    float* sorted_scores,
    int* sorted_classes
) {
    int b = blockIdx.x;
    int idx = threadIdx.x + blockIdx.y * blockDim.x;
    
    if (b >= batch_size || idx >= num_boxes) return;
    
    int offset = b * 84 * num_boxes + idx * 84;
    
    float max_score = 0.0f;
    int max_class = 0;
    
    for (int c = 0; c < 80; c++) {
        float class_conf = sigmoid(input_data[offset + 4 + c]);
        if (class_conf > max_score) {
            max_score = class_conf;
            max_class = c;
        }
    }
    
    sorted_indices[b * num_boxes + idx] = idx;
    sorted_scores[b * num_boxes + idx] = max_score;
    sorted_classes[b * num_boxes + idx] = max_class;
}

// ============================================================================
// 对外 C 接口 (Kernel-only, 不做排序)
// ============================================================================

// 评分提取
extern "C" void extractScores(
    cudaStream_t stream,
    const int batch_size,
    const int num_boxes,
    const float* d_input,
    int* d_indices,
    float* d_scores,
    int* d_classes
) {
    int threads = 256;
    int blocks = (num_boxes + threads - 1) / threads;
    extractScoresKernel<<<dim3(batch_size, blocks), threads, 0, stream>>>(
        batch_size, num_boxes, d_input, d_indices, d_scores, d_classes);
}

// 不分块 NMS kernel-only
extern "C" void nonBlockNmsKernelOnly(
    cudaStream_t stream,
    const int batch_size,
    const int num_boxes,
    const float score_threshold,
    const float iou_threshold,
    const int max_output_boxes,
    const float* d_input,
    int* d_output_count,
    float* d_output_boxes,
    int* d_output_classes,
    float* d_output_scores,
    const int* d_sorted_indices,
    const float* d_sorted_scores,
    const int* d_sorted_classes
) {
    int threads = 256;
    int blocks = (num_boxes + threads - 1) / threads;
    
    nonBlockNmsKernel<<<dim3(batch_size, blocks), threads, 0, stream>>>(
        batch_size, num_boxes, score_threshold, iou_threshold,
        max_output_boxes, d_input,
        d_output_count, d_output_boxes, d_output_classes, d_output_scores,
        d_sorted_indices, d_sorted_scores, d_sorted_classes);
}

// 分块 NMS kernel-only
extern "C" void blockNmsKernelOnly(
    cudaStream_t stream,
    const int batch_size,
    const int num_boxes,
    const float score_threshold,
    const float iou_threshold,
    const int max_output_boxes,
    const int block_size,
    const int overlap_extension,
    const float* d_input,
    int* d_output_count,
    float* d_output_boxes,
    int* d_output_classes,
    float* d_output_scores,
    const int* d_sorted_indices,
    const float* d_sorted_scores,
    const int* d_sorted_classes
) {
    int threads = 256;
    int blocks = (num_boxes + threads - 1) / threads;
    
    blockNmsKernel<<<dim3(batch_size, blocks), threads, 0, stream>>>(
        batch_size, num_boxes, score_threshold, iou_threshold,
        max_output_boxes, block_size, overlap_extension, d_input,
        d_output_count, d_output_boxes, d_output_classes, d_output_scores,
        d_sorted_indices, d_sorted_scores, d_sorted_classes);
}