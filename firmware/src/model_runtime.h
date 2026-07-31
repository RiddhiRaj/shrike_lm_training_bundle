#pragma once

#include <Arduino.h>
#include <esp_partition.h>
#include <esp_spi_flash.h>

#include "model_format.h"

class ShrikeRuntime {
public:
    bool begin();
    uint32_t prompt_count() const;
    uint16_t prompt_token(uint32_t index) const;
    uint16_t infer_token(uint16_t token, uint32_t position);
    size_t token_piece(uint16_t token, char *output, size_t capacity) const;
    const ModelHeader *header() const { return header_; }

private:
    const TensorDesc &tensor(uint32_t id) const;
    void embedding(uint32_t id, uint16_t row, float *output) const;
    void linear(uint32_t id, const float *input, float *output);
    void rms_norm(const float *input, float *output, uint32_t dim, uint32_t weight_id) const;
    void apply_rope(float *vector, uint32_t heads, uint32_t position) const;
    void store_kv(uint32_t layer, uint32_t position);
    void attention(uint32_t layer, uint32_t position);
    uint16_t output_argmax(const float *input);

    const uint8_t *mapped_ = nullptr;
    const ModelHeader *header_ = nullptr;
    const TensorDesc *descriptors_ = nullptr;
    spi_flash_mmap_handle_t mmap_handle_ = 0;

    int8_t quantized_[384] = {};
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
