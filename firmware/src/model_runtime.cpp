#include "model_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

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

uint16_t read_mapped_u16(const void *address) {
    const uint8_t *bytes = static_cast<const uint8_t *>(address);
    return static_cast<uint16_t>(read_mapped_u8(bytes)) |
        (static_cast<uint16_t>(read_mapped_u8(bytes + 1)) << 8);
}

float read_mapped_f32(const void *address) {
    const uint32_t bits = read_aligned_u32(address);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

int8_t unpack_q4(const uint8_t *packed, uint32_t index) {
    const uint8_t byte = read_mapped_u8(packed + (index >> 1));
    const uint8_t nibble = (index & 1u) ? (byte >> 4) : (byte & 0x0fu);
    return static_cast<int8_t>(nibble >= 8 ? nibble - 16 : nibble);
}

uint32_t crc32(const uint8_t *data, size_t length) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < length; ++i) {
        crc ^= read_mapped_u8(data + i);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

float quantize_vector(const float *input, uint32_t count, int8_t *output) {
    float maximum = 1.0e-8f;
    for (uint32_t i = 0; i < count; ++i) maximum = std::max(maximum, fabsf(input[i]));
    const float scale = half_to_float(float_to_half(maximum / 127.0f));
    for (uint32_t i = 0; i < count; ++i) {
        int value = static_cast<int>(lrintf(input[i] / scale));
        value = std::max(-127, std::min(127, value));
        output[i] = static_cast<int8_t>(value);
    }
    return scale;
}

}  // namespace

bool ShrikeRuntime::begin() {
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
    if (!shape_ok) {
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
    return true;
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
    for (uint32_t col = 0; col < desc.cols; ++col) {
        const uint32_t group = col / header_->group_size;
        output[col] = static_cast<float>(unpack_q4(packed, col)) *
            half_to_float(read_mapped_u16(scales + group));
    }
}

void ShrikeRuntime::linear(uint32_t id, const float *input, float *output) {
    const TensorDesc &desc = tensor(id);
    const float activation_scale = quantize_vector(input, desc.cols, quantized_);
    const uint32_t group_size = header_->group_size;
    const uint32_t packed_row_bytes = (desc.cols + 1) / 2;
    const uint8_t *all_weights = mapped_ + desc.data_offset;
    const uint16_t *all_scales = reinterpret_cast<const uint16_t *>(mapped_ + desc.scale_offset);

    for (uint32_t row = 0; row < desc.rows; ++row) {
        const uint8_t *weights = all_weights + row * packed_row_bytes;
        const uint16_t *scales = all_scales + row * desc.groups;
        float result = 0.0f;
        for (uint32_t group = 0; group < desc.groups; ++group) {
            const uint32_t base = group * group_size;
            const uint32_t end = std::min(base + group_size, desc.cols);
            int32_t accumulator = 0;
            for (uint32_t col = base; col < end; ++col) {
                accumulator += static_cast<int32_t>(unpack_q4(weights, col)) * quantized_[col];
            }
            result += static_cast<float>(accumulator) * activation_scale *
                half_to_float(read_mapped_u16(scales + group));
        }
        output[row] = result;
    }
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

void ShrikeRuntime::apply_rope(float *vector, uint32_t heads, uint32_t position) const {
    const uint32_t half = header_->head_dim / 2;
    for (uint32_t head = 0; head < heads; ++head) {
        float *values = vector + head * header_->head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const float frequency = powf(ROPE_THETA, -2.0f * static_cast<float>(i) /
                static_cast<float>(header_->head_dim));
            const float angle = static_cast<float>(position) * frequency;
            const float cosine = cosf(angle);
            const float sine = sinf(angle);
            const float first = values[i];
            const float second = values[i + half];
            values[i] = first * cosine - second * sine;
            values[i + half] = second * cosine + first * sine;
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

uint16_t ShrikeRuntime::output_argmax(const float *input) {
    const TensorDesc &desc = tensor(T_TOK_EMB);
    const float activation_scale = quantize_vector(input, desc.cols, quantized_);
    const uint32_t group_size = header_->group_size;
    const uint32_t packed_row_bytes = (desc.cols + 1) / 2;
    const uint8_t *all_weights = mapped_ + desc.data_offset;
    const uint16_t *all_scales = reinterpret_cast<const uint16_t *>(mapped_ + desc.scale_offset);
    float best_logit = -std::numeric_limits<float>::infinity();
    uint16_t best_token = 0;
    for (uint32_t row = 0; row < desc.rows; ++row) {
        const uint8_t *weights = all_weights + row * packed_row_bytes;
        const uint16_t *scales = all_scales + row * desc.groups;
        float logit = 0.0f;
        for (uint32_t group = 0; group < desc.groups; ++group) {
            const uint32_t base = group * group_size;
            const uint32_t end = std::min(base + group_size, desc.cols);
            int32_t accumulator = 0;
            for (uint32_t col = base; col < end; ++col) {
                accumulator += static_cast<int32_t>(unpack_q4(weights, col)) * quantized_[col];
            }
            logit += static_cast<float>(accumulator) * activation_scale *
                half_to_float(read_mapped_u16(scales + group));
        }
        if (logit > best_logit) {
            best_logit = logit;
            best_token = static_cast<uint16_t>(row);
        }
    }
    Serial.printf("top token=%u logit=%.6f\n", best_token, best_logit);
    return best_token;
}

uint16_t ShrikeRuntime::infer_token(uint16_t token, uint32_t position) {
    if (!header_ || token >= header_->vocab_size || position >= header_->max_seq_len) return 0;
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
        linear(base + B_Q_PROJ, normed_, q_);
        linear(base + B_K_PROJ, normed_, k_);
        linear(base + B_V_PROJ, normed_, v_);
        apply_rope(q_, header_->n_q_heads, position);
        apply_rope(k_, header_->n_kv_heads, position);
        store_kv(layer, position);
        attention(layer, position);
        linear(base + B_O_PROJ, attention_, projection_);
        for (uint32_t i = 0; i < header_->d_model; ++i) x_[i] += projection_[i];

        rms_norm(x_, normed_, header_->d_model, base + B_FFN_NORM);
        linear(base + B_FFN_GATE, normed_, gate_);
        linear(base + B_FFN_UP, normed_, up_);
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
    return output_argmax(normed_);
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

