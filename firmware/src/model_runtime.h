#pragma once

#include <Arduino.h>
#include <memory>
#include <esp_partition.h>
#include <esp_spi_flash.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

#include "model_format.h"

class ShrikeRuntime {
public:
    bool begin(bool cache_vocab = true);
    uint32_t prompt_count() const;
    uint16_t prompt_token(uint32_t index) const;
    uint32_t reusable_prefix(const uint16_t *tokens, uint32_t count) const;
    uint32_t vocab_cache_bytes() const { return vocab_ ? sizeof(VocabCache) : 0; }
    uint32_t skipped_blocks() const { return skipped_blocks_; }
    // Set predict=false for prompt positions whose logits will be discarded.
    uint16_t infer_token(uint16_t token, uint32_t position, bool predict = true);
    bool parallel() const { return worker_ != nullptr; }
    size_t token_piece(uint16_t token, char *output, size_t capacity) const;
    const ModelHeader *header() const { return header_; }

private:
    const TensorDesc &tensor(uint32_t id) const;
    void embedding(uint32_t id, uint16_t row, float *output) const;
    void linear(uint32_t id, const float *input, float *output);
    float prepare_input(const float *input, uint32_t cols);
    uint16_t project(uint32_t id, float scale, float *output);
    struct Best {
        float logit;
        uint16_t token;
        uint16_t skipped;
    };
    Best project_rows(uint32_t first, uint32_t end) const;
    Best vocab_rows(uint32_t first, uint32_t end) const;
    void cache_vocabulary();
    static void worker_loop(void *arg);
    void prepare_rope(uint32_t position);
    void rms_norm(const float *input, float *output, uint32_t dim, uint32_t weight_id) const;
    void apply_rope(float *vector, uint32_t heads) const;
    void store_kv(uint32_t layer, uint32_t position);
    void attention(uint32_t layer, uint32_t position);

    const uint8_t *mapped_ = nullptr;
    const ModelHeader *header_ = nullptr;
    const TensorDesc *descriptors_ = nullptr;
    spi_flash_mmap_handle_t mmap_handle_ = 0;

    // The two FP16 scales per word are expanded once. Each row also has
    // a conservative norm for one aligned block of 64 signed weights.
    struct VocabCache {
        float scales[12288][2];
        uint8_t norm[12288];
    };
    std::unique_ptr<VocabCache> vocab_;
    uint32_t block_start_ = 0;
    int32_t block_bias_ = 0;
    int32_t block_norm_ = 0;
    uint32_t skipped_blocks_ = 0;

    // Only positions whose K/V entries are valid can be reused.
    uint16_t cached_tokens_[128] = {};
    uint32_t cached_count_ = 0;

    // One producer (the Arduino loop) publishes an immutable job until both
    // disjoint row ranges finish. A null output requests a vocabulary argmax.
    TaskHandle_t worker_ = nullptr;
    SemaphoreHandle_t done_ = nullptr;
    const TensorDesc *matrix_ = nullptr;
    float *output_ = nullptr;
    float scale_ = 0;
    Best worker_best_ = {};
    int16_t quantized_[384] = {};
    int32_t bias_[3] = {};
    float rope_freq_[16] = {};
    float rope_cos_[16] = {};
    float rope_sin_[16] = {};
    float x_[192] = {};
    float normed_[384] = {};
    float contextual_[576] = {};
    float table_[576] = {};
    float ple_[576] = {};
    float q_[192] = {};
    float k_[64] = {};
    float v_[64] = {};
    float attention_[192] = {};
    float gate_[384] = {};
    float up_[384] = {};
    float projection_[192] = {};
    float scores_[128] = {};

    int8_t k_cache_[6][2][128][32] = {};
    int8_t v_cache_[6][2][128][32] = {};
    uint16_t k_scale_[6][2][128] = {};
    uint16_t v_scale_[6][2][128] = {};
};
