#include "model_runtime.h"
#include "q4.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

namespace {

constexpr float NORM_EPS = 1.0e-6f;
constexpr float ROPE_THETA = 10000.0f;

uint16_t float_to_half(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    uint32_t mantissa = bits & 0x007fffffu;
    int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    if (exponent <= 0) {
        if (exponent < -10) return sign;
        mantissa = (mantissa | 0x00800000u) >> (1 - exponent);
        if (mantissa & 0x00001000u) mantissa += 0x00002000u;
        return sign | static_cast<uint16_t>(mantissa >> 13);
    }
    if (exponent >= 31) return sign | 0x7c00u;
    if (mantissa & 0x00001000u) {
        mantissa += 0x00002000u;
        if (mantissa & 0x00800000u) {
            mantissa = 0;
            if (++exponent >= 31) return sign | 0x7c00u;
        }
    }
    return sign | static_cast<uint16_t>(exponent << 10) |
           static_cast<uint16_t>(mantissa >> 13);
}

float half_to_float(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x03ffu;
            exponent = static_cast<uint32_t>(127 - 15 - shift);
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t read_aligned_u32(const void *address) {
    return *reinterpret_cast<const volatile uint32_t *>(address);
}

uint8_t read_mapped_u8(const void *address) {
    const uintptr_t value = reinterpret_cast<uintptr_t>(address);
    const uintptr_t aligned = value & ~uintptr_t(3);
    return static_cast<uint8_t>(read_aligned_u32(reinterpret_cast<const void *>(aligned)) >>
        ((value & 3u) * 8u));
}

inline uint16_t read_mapped_u16(const void *address) {
    const uintptr_t value = reinterpret_cast<uintptr_t>(address);
    const uint32_t word = read_aligned_u32(reinterpret_cast<const void *>(value & ~uintptr_t(3)));
    return static_cast<uint16_t>(word >> ((value & 2u) * 8u));
}

float read_mapped_f32(const void *address) {
    const uint32_t bits = read_aligned_u32(address);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t crc32(const uint8_t *data, size_t length) {
    uint32_t table[256];
    for (uint32_t n = 0; n < 256; ++n) {
        uint32_t entry = n;
        for (int bit = 0; bit < 8; ++bit) {
            entry = (entry >> 1) ^ (0xedb88320u & (0u - (entry & 1u)));
        }
        table[n] = entry;
    }
    uint32_t crc = 0xffffffffu;
    while (length >= 4) {
        crc ^= read_aligned_u32(data);
        for (int i = 0; i < 4; ++i) crc = (crc >> 8) ^ table[crc & 255u];
        data += 4;
        length -= 4;
    }
    for (size_t i = 0; i < length; ++i) {
        crc = (crc >> 8) ^ table[(crc ^ read_mapped_u8(data + i)) & 255u];
    }
    return ~crc;
}

template <typename T>
float quantize_vector(const float *input, uint32_t count, T *output) {
    float maximum = 1.0e-8f;
    for (uint32_t i = 0; i < count; ++i) maximum = std::max(maximum, fabsf(input[i]));
    const float scale = half_to_float(float_to_half(maximum / 127.0f));
    if (scale == 0.0f) {
        memset(output, 0, sizeof(T) * count);
        return 0.0f;
    }
    for (uint32_t i = 0; i < count; ++i) {
        int value = static_cast<int>(lrintf(input[i] / scale));
        value = std::max(-127, std::min(127, value));
        output[i] = static_cast<T>(value);
    }
    return scale;
}

// Validate the fixed matrix layout before using word loads or fixed buffers.
bool valid_layout(const ModelHeader &h, const TensorDesc *descs) {
    const auto fits = [&](uint32_t start, uint32_t bytes) {
        return (start % 4 == 0) && start <= h.file_bytes && bytes <= h.file_bytes - start;
    };
    if (!h.prompt_count || h.prompt_count >= h.max_seq_len ||
        !fits(h.prompt_offset, 2 * h.prompt_count) ||
        !fits(h.vocab_index_offset, 4 * (h.vocab_size + 1)) ||
        !fits(h.vocab_data_offset, h.vocab_data_bytes)) return false;
    struct Shape { uint32_t rows, cols; };
    static constexpr Shape initial[] = {{12288,192}, {12288,576}, {576,192}, {1,96}};
    static constexpr Shape block[] = {
        {1,192}, {192,192}, {64,192}, {64,192}, {192,192}, {1,192},
        {384,192}, {384,192}, {192,384}, {96,192}, {192,96}, {1,192}
    };
    for (uint32_t i = 0; i < h.tensor_count; ++i) {
        const Shape shape = i < T_BLOCKS ? initial[i] :
            i == out_norm_tensor(h.n_layers) ? Shape{1, 192} : block[(i - T_BLOCKS) % B_TENSOR_COUNT];
        const TensorDesc &d = descs[i];
        if (d.id != i || d.rows != shape.rows || d.cols != shape.cols ||
            !fits(d.data_offset, d.data_bytes)) return false;
        if (shape.rows == 1) {
            if (d.dtype != SHRIKE_DTYPE_F32 || d.data_bytes != 4 * d.cols) return false;
        } else if (d.dtype != SHRIKE_DTYPE_Q4 || d.groups != (d.cols + 127) / 128 ||
                   d.data_bytes != d.rows * d.cols / 2 || d.scale_bytes != d.rows * d.groups * 2 ||
                   !fits(d.scale_offset, d.scale_bytes)) return false;
    }
    return true;
}

}  // namespace

bool ShrikeRuntime::begin(bool cache_vocab) {
    const esp_partition_t *partition = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA,
        static_cast<esp_partition_subtype_t>(0x40),
        "model"
    );
    if (!partition) {
        Serial.println("ERROR: model partition not found");
        return false;
    }

    ModelHeader probe = {};
    if (esp_partition_read(partition, 0, &probe, sizeof(probe)) != ESP_OK) {
        Serial.println("ERROR: cannot read model header");
        return false;
    }
    if (memcmp(probe.magic, SHRIKE_MODEL_MAGIC, sizeof(probe.magic)) != 0 ||
        probe.version != SHRIKE_MODEL_VERSION ||
        probe.header_bytes != SHRIKE_HEADER_BYTES ||
        probe.file_bytes < SHRIKE_HEADER_BYTES + 77 * sizeof(TensorDesc) ||
        probe.file_bytes > partition->size) {
        Serial.println("ERROR: invalid or missing SHRKLM1 model.bin");
        return false;
    }

    const void *mapped = nullptr;
    if (esp_partition_mmap(
            partition,
            0,
            probe.file_bytes,
            SPI_FLASH_MMAP_INST,
            &mapped,
            &mmap_handle_) != ESP_OK) {
        Serial.println("ERROR: model flash mmap failed");
        return false;
    }
    mapped_ = static_cast<const uint8_t *>(mapped);
    header_ = reinterpret_cast<const ModelHeader *>(mapped_);
    descriptors_ = reinterpret_cast<const TensorDesc *>(mapped_ + header_->header_bytes);

    const bool shape_ok = header_->vocab_size == 12288 && header_->d_model == 192 &&
        header_->n_layers == 6 && header_->n_q_heads == 6 &&
        header_->n_kv_heads == 2 && header_->head_dim == 32 &&
        header_->ffn_hidden == 384 && header_->ple_dim == 96 &&
        header_->max_seq_len == 128 && header_->group_size == 128 &&
        header_->tensor_count == 77;
    if (!shape_ok || !valid_layout(*header_, descriptors_)) {
        Serial.println("ERROR: unsupported model architecture");
        return false;
    }

    Serial.printf("Checking model CRC32 over %u bytes...\n", header_->file_bytes - header_->header_bytes);
    const uint32_t actual_crc = crc32(
        mapped_ + header_->header_bytes,
        header_->file_bytes - header_->header_bytes
    );
    if (actual_crc != header_->payload_crc32) {
        Serial.printf("ERROR: model CRC mismatch: %08x != %08x\n", actual_crc, header_->payload_crc32);
        return false;
    }
    Serial.printf("Model CRC32 OK: %08x\n", actual_crc);
    for (uint32_t i = 0; i < 16; ++i) {
        rope_freq_[i] = powf(ROPE_THETA, -2.0f * static_cast<float>(i) / 32.0f);
    }
#if !CONFIG_FREERTOS_UNICORE && !defined(SHRIKE_SINGLE_CORE)
    done_ = xSemaphoreCreateBinary();
    if (done_ && xTaskCreatePinnedToCore(worker_loop, "shrike-matvec", 4096, this, 1,
                                         &worker_, 1 - xPortGetCoreID()) != pdPASS) {
        vSemaphoreDelete(done_);
        done_ = nullptr;
        worker_ = nullptr;
    }
#endif
    if (cache_vocab) cache_vocabulary();
    return true;
}

void ShrikeRuntime::cache_vocabulary() {
    vocab_.reset(new (std::nothrow) VocabCache);
    if (!vocab_) return;  // Low memory: keep the full projection path.
    const TensorDesc &d = tensor(T_TOK_EMB);
    const auto *weights = reinterpret_cast<const uint32_t *>(mapped_ + d.data_offset);
    const auto *scales = reinterpret_cast<const uint32_t *>(mapped_ + d.scale_offset);
    // Every row spans 96 bytes. Pick a complete 32-byte cache line inside
    // its first group, even if the exported matrix begins mid-line.
    block_start_ = 64 - 2 * (reinterpret_cast<uintptr_t>(weights) & 31u);
    for (uint32_t row = 0; row < d.rows; ++row) {
        const uint32_t pair = read_aligned_u32(scales + row);
        for (uint32_t g = 0; g < 2; ++g) {
            const uint16_t bits = static_cast<uint16_t>(pair >> (16 * g));
            if (bits >= 0x7c00u) {  // The bound requires finite nonnegative scales.
                vocab_.reset();
                return;
            }
            vocab_->scales[row][g] = half_to_float(bits);
        }
        vocab_->norm[row] = shrike::norm_q4_64(weights + row * 24 + block_start_ / 8);
    }
}

uint32_t ShrikeRuntime::reusable_prefix(const uint16_t *tokens, uint32_t count) const {
    // Always run the final token to get a fresh prediction for this request.
    uint32_t n = 0;
    while (n < cached_count_ && n + 1 < count && cached_tokens_[n] == tokens[n]) ++n;
    return n;
}

uint32_t ShrikeRuntime::prompt_count() const {
    return header_ ? header_->prompt_count : 0;
}

uint16_t ShrikeRuntime::prompt_token(uint32_t index) const {
    if (!header_ || index >= header_->prompt_count) return 0;
    const uint16_t *tokens = reinterpret_cast<const uint16_t *>(mapped_ + header_->prompt_offset);
    return read_mapped_u16(tokens + index);
}

const TensorDesc &ShrikeRuntime::tensor(uint32_t id) const {
    return descriptors_[id];
}

void ShrikeRuntime::embedding(uint32_t id, uint16_t row, float *output) const {
    const TensorDesc &desc = tensor(id);
    const uint32_t packed_row_bytes = (desc.cols + 1) / 2;
    const uint8_t *packed = mapped_ + desc.data_offset + row * packed_row_bytes;
    const uint16_t *scales = reinterpret_cast<const uint16_t *>(mapped_ + desc.scale_offset) +
        row * desc.groups;
    for (uint32_t base = 0; base < desc.cols; base += 128) {
        const float scale = half_to_float(read_mapped_u16(scales + base / 128));
        const uint32_t end = std::min(base + 128, desc.cols);
        for (uint32_t col = base; col < end; col += 8) {
            const uint32_t w = read_aligned_u32(packed + col / 2) ^ 0x88888888u;
            for (uint32_t i = 0; i < 8; ++i) {
                const int value = static_cast<int>((w >> (i * 4)) & 15u) - 8;
                output[col + i] = static_cast<float>(value) * scale;
            }
        }
    }
}

float ShrikeRuntime::prepare_input(const float *input, uint32_t cols) {
    const float scale = quantize_vector(input, cols, quantized_);
    for (uint32_t i = 0; i < cols; i += 128) {
        bias_[i / 128] = shrike::q4_bias(quantized_ + i, std::min<uint32_t>(128, cols - i));
    }
    return scale;
}

void ShrikeRuntime::linear(uint32_t id, const float *input, float *output) {
    project(id, prepare_input(input, tensor(id).cols), output);
}

void ShrikeRuntime::worker_loop(void *arg) {
    auto &runtime = *static_cast<ShrikeRuntime *>(arg);
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const uint32_t rows = runtime.matrix_->rows;
        runtime.worker_best_ = runtime.project_rows(rows / 2, rows);
        xSemaphoreGive(runtime.done_);
    }
}

uint16_t ShrikeRuntime::project(uint32_t id, float scale, float *output) {
    matrix_ = &tensor(id);
    scale_ = scale;
    output_ = output;
    const uint32_t rows = matrix_->rows;
    if (!output && vocab_) {
        block_bias_ = shrike::q4_bias(quantized_ + block_start_, 64);
        block_norm_ = shrike::norm_input_64(quantized_ + block_start_);
    }
    if (!worker_) {
        const Best result = project_rows(0, rows);
        if (!output) skipped_blocks_ += result.skipped;
        return result.token;
    }

    xTaskNotifyGive(worker_);
    Best best = project_rows(0, rows / 2);
    xSemaphoreTake(done_, portMAX_DELAY);
    if (!output) skipped_blocks_ += best.skipped + worker_best_.skipped;
    // Strict comparison preserves the original lowest-token-ID tie break.
    return worker_best_.logit > best.logit ? worker_best_.token : best.token;
}

ShrikeRuntime::Best IRAM_ATTR ShrikeRuntime::project_rows(uint32_t first, uint32_t end) const {
    if (!output_ && vocab_) return vocab_rows(first, end);
    const uint32_t cols = matrix_->cols;
    const uint32_t groups = matrix_->groups;
    const auto *weights = reinterpret_cast<const uint32_t *>(mapped_ + matrix_->data_offset)
        + first * (cols / 8);
    const auto *scales = reinterpret_cast<const uint16_t *>(mapped_ + matrix_->scale_offset)
        + first * groups;
    const float scale = scale_;
    float *const output = output_;
    Best best = {-std::numeric_limits<float>::infinity(), 0, 0};
    for (uint32_t row = first; row < end; ++row) {
        float result = 0.0f;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t base = g * 128;
            const uint32_t count = std::min<uint32_t>(128, cols - base);
            const int32_t dot = shrike::dot_q4(weights + base / 8, quantized_ + base, count, bias_[g]);
            result += static_cast<float>(dot) * scale * half_to_float(read_mapped_u16(scales + g));
        }
        if (output) output[row] = result;
        else if (result > best.logit) best = {result, static_cast<uint16_t>(row), 0};
        weights += cols / 8;
        scales += groups;
    }
    return best;
}

ShrikeRuntime::Best IRAM_ATTR ShrikeRuntime::vocab_rows(uint32_t first, uint32_t end) const {
    const auto *w = reinterpret_cast<const uint32_t *>(mapped_ + matrix_->data_offset) + first * 24;
    const uint32_t k = block_start_;
    const int32_t partial_bias = bias_[0] - block_bias_;
    const float scale = scale_;
    const VocabCache &cache = *vocab_;
    Best best = {-std::numeric_limits<float>::infinity(), 0, 0};
    for (uint32_t row = first; row < end; ++row, w += 24) {
        // Score all but one aligned block of the first 128 weights.
        int32_t partial = shrike::dot_q4(w, quantized_, k, partial_bias);
        partial += shrike::dot_q4(w + k / 8 + 8, quantized_ + k + 64, 64 - k, 0);
        const int32_t tail = shrike::dot_q4(w + 16, quantized_ + 128, 64, bias_[1]);
        const float right = static_cast<float>(tail) * scale * cache.scales[row][1];

        // Cauchy-Schwarz: the missing integer dot is <= ||x|| * ||w||.
        // Both norms round UP. Allow for float rounding in both products and
        // the addition. Close calls and ties always get the complete score.
        const int32_t upper_dot = partial + block_norm_ * cache.norm[row];
        const float upper_left = static_cast<float>(upper_dot) * scale * cache.scales[row][0];
        const float guard = 16 * std::numeric_limits<float>::epsilon() * (fabsf(upper_left) + fabsf(right));
        if (upper_left + right + guard < best.logit) {
            ++best.skipped;
            continue;
        }
        const int32_t dot = partial + shrike::dot_q4(w + k / 8, quantized_ + k, 64, block_bias_);
        const float score = static_cast<float>(dot) * scale * cache.scales[row][0] + right;
        if (score > best.logit) {
            best.logit = score;
            best.token = static_cast<uint16_t>(row);
        }
    }
    return best;
}

void ShrikeRuntime::rms_norm(
    const float *input,
    float *output,
    uint32_t dim,
    uint32_t weight_id
) const {
    const TensorDesc &desc = tensor(weight_id);
    const float *weight = reinterpret_cast<const float *>(mapped_ + desc.data_offset);
    float squares = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) squares += input[i] * input[i];
    const float inverse_rms = 1.0f / sqrtf(squares / static_cast<float>(dim) + NORM_EPS);
    for (uint32_t i = 0; i < dim; ++i) {
        output[i] = input[i] * inverse_rms * read_mapped_f32(weight + i);
    }
}

void ShrikeRuntime::prepare_rope(uint32_t position) {
    for (uint32_t i = 0; i < 16; ++i) {
        const float angle = static_cast<float>(position) * rope_freq_[i];
        rope_cos_[i] = cosf(angle);
        rope_sin_[i] = sinf(angle);
    }
}

void ShrikeRuntime::apply_rope(float *vector, uint32_t heads) const {
    for (uint32_t head = 0; head < heads; ++head) {
        float *values = vector + head * 32;
        for (uint32_t i = 0; i < 16; ++i) {
            const float first = values[i];
            const float second = values[i + 16];
            values[i] = first * rope_cos_[i] - second * rope_sin_[i];
            values[i + 16] = second * rope_cos_[i] + first * rope_sin_[i];
        }
    }
}

void ShrikeRuntime::store_kv(uint32_t layer, uint32_t position) {
    for (uint32_t head = 0; head < header_->n_kv_heads; ++head) {
        float scale = quantize_vector(
            k_ + head * header_->head_dim,
            header_->head_dim,
            k_cache_[layer][head][position]
        );
        k_scale_[layer][head][position] = float_to_half(scale);
        scale = quantize_vector(
            v_ + head * header_->head_dim,
            header_->head_dim,
            v_cache_[layer][head][position]
        );
        v_scale_[layer][head][position] = float_to_half(scale);
    }
}

void ShrikeRuntime::attention(uint32_t layer, uint32_t position) {
    const float inverse_sqrt_dim = 1.0f / sqrtf(static_cast<float>(header_->head_dim));
    const uint32_t repeats = header_->n_q_heads / header_->n_kv_heads;
    memset(attention_, 0, sizeof(attention_));

    for (uint32_t q_head = 0; q_head < header_->n_q_heads; ++q_head) {
        const uint32_t kv_head = q_head / repeats;
        const float *query = q_ + q_head * header_->head_dim;
        float maximum = -std::numeric_limits<float>::infinity();
        for (uint32_t token = 0; token <= position; ++token) {
            const float scale = half_to_float(k_scale_[layer][kv_head][token]);
            float dot = 0.0f;
            for (uint32_t dim = 0; dim < header_->head_dim; ++dim) {
                dot += query[dim] * static_cast<float>(k_cache_[layer][kv_head][token][dim]) * scale;
            }
            scores_[token] = dot * inverse_sqrt_dim;
            maximum = std::max(maximum, scores_[token]);
        }
        float denominator = 0.0f;
        for (uint32_t token = 0; token <= position; ++token) {
            scores_[token] = expf(scores_[token] - maximum);
            denominator += scores_[token];
        }
        float *head_output = attention_ + q_head * header_->head_dim;
        for (uint32_t token = 0; token <= position; ++token) {
            const float probability = scores_[token] / denominator;
            const float scale = half_to_float(v_scale_[layer][kv_head][token]);
            for (uint32_t dim = 0; dim < header_->head_dim; ++dim) {
                head_output[dim] += probability *
                    static_cast<float>(v_cache_[layer][kv_head][token][dim]) * scale;
            }
        }
    }
}

uint16_t ShrikeRuntime::infer_token(uint16_t token, uint32_t position, bool predict) {
    if (!header_ || token >= header_->vocab_size || position >= header_->max_seq_len) return 0;
    // Overwriting a position invalidates all later cache entries. A caller
    // that jumps over a position cannot establish a reusable prefix.
    cached_tokens_[position] = token;
    cached_count_ = position <= cached_count_ ? position + 1 : 0;
    prepare_rope(position);
    embedding(T_TOK_EMB, token, x_);
    embedding(T_PLE_TABLE, token, table_);
    linear(T_PLE_MODEL_PROJ, x_, contextual_);

    const float model_scale = 1.0f / sqrtf(static_cast<float>(header_->d_model));
    const float table_scale = sqrtf(static_cast<float>(header_->ple_dim));
    const float mix_scale = 1.0f / sqrtf(2.0f);
    for (uint32_t layer = 0; layer < header_->n_layers; ++layer) {
        float *context = contextual_ + layer * header_->ple_dim;
        for (uint32_t i = 0; i < header_->ple_dim; ++i) context[i] *= model_scale;
        rms_norm(context, normed_, header_->ple_dim, T_PLE_PROJ_NORM);
        for (uint32_t i = 0; i < header_->ple_dim; ++i) {
            const uint32_t index = layer * header_->ple_dim + i;
            ple_[index] = (normed_[i] + table_[index] * table_scale) * mix_scale;
        }
    }

    for (uint32_t layer = 0; layer < header_->n_layers; ++layer) {
        const uint32_t base = T_BLOCKS + layer * B_TENSOR_COUNT;
        rms_norm(x_, normed_, header_->d_model, base + B_ATTN_NORM);
        const bool cache_only = !predict && layer + 1 == header_->n_layers;
        const float attn_scale = prepare_input(normed_, header_->d_model);
        if (!cache_only) project(base + B_Q_PROJ, attn_scale, q_);
        project(base + B_K_PROJ, attn_scale, k_);
        project(base + B_V_PROJ, attn_scale, v_);
        apply_rope(k_, header_->n_kv_heads);
        store_kv(layer, position);
        // Future positions need only K and V from the last layer. All earlier
        // layers must still run in full to produce the input to this layer.
        if (cache_only) return 0;
        apply_rope(q_, header_->n_q_heads);
        attention(layer, position);
        linear(base + B_O_PROJ, attention_, projection_);
        for (uint32_t i = 0; i < header_->d_model; ++i) x_[i] += projection_[i];

        rms_norm(x_, normed_, header_->d_model, base + B_FFN_NORM);
        const float ffn_scale = prepare_input(normed_, header_->d_model);
        project(base + B_FFN_GATE, ffn_scale, gate_);
        project(base + B_FFN_UP, ffn_scale, up_);
        for (uint32_t i = 0; i < header_->ffn_hidden; ++i) {
            gate_[i] = (gate_[i] / (1.0f + expf(-gate_[i]))) * up_[i];
        }
        linear(base + B_FFN_DOWN, gate_, projection_);
        for (uint32_t i = 0; i < header_->d_model; ++i) x_[i] += projection_[i];

        linear(base + B_PLE_GATE, x_, gate_);
        for (uint32_t i = 0; i < header_->ple_dim; ++i) {
            const float value = gate_[i];
            const float cube = value * value * value;
            const float gelu = 0.5f * value *
                (1.0f + tanhf(0.7978845608f * (value + 0.044715f * cube)));
            gate_[i] = gelu * ple_[layer * header_->ple_dim + i];
        }
        linear(base + B_PLE_PROJ, gate_, projection_);
        rms_norm(projection_, normed_, header_->d_model, base + B_PLE_NORM);
        for (uint32_t i = 0; i < header_->d_model; ++i) x_[i] += normed_[i];
    }

    rms_norm(x_, normed_, header_->d_model, out_norm_tensor(header_->n_layers));
    return project(T_TOK_EMB, prepare_input(normed_, header_->d_model), nullptr);
}

size_t ShrikeRuntime::token_piece(uint16_t token, char *output, size_t capacity) const {
    if (!header_ || token >= header_->vocab_size || !output || capacity == 0) return 0;
    const uint32_t *offsets = reinterpret_cast<const uint32_t *>(mapped_ + header_->vocab_index_offset);
    const uint32_t start = read_aligned_u32(offsets + token);
    const uint32_t end = read_aligned_u32(offsets + token + 1);
    if (end < start || end > header_->vocab_data_bytes) return 0;
    const size_t length = std::min<size_t>(end - start, capacity - 1);
    const uint8_t *source = mapped_ + header_->vocab_data_offset + start;
    for (size_t i = 0; i < length; ++i) {
        output[i] = static_cast<char>(read_mapped_u8(source + i));
    }
    output[length] = '\0';
    return length;
}
