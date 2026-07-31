#pragma once

#include <stdint.h>

static constexpr char SHRIKE_MODEL_MAGIC[8] = {'S', 'H', 'R', 'K', 'L', 'M', '1', '\0'};
static constexpr uint32_t SHRIKE_MODEL_VERSION = 1;
static constexpr uint32_t SHRIKE_HEADER_BYTES = 128;
static constexpr uint32_t SHRIKE_DTYPE_Q4 = 1;
static constexpr uint32_t SHRIKE_DTYPE_F32 = 2;

struct ModelHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t file_bytes;
    uint32_t payload_crc32;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_hidden;
    uint32_t ple_dim;
    uint32_t max_seq_len;
    uint32_t group_size;
    uint32_t tensor_count;
    uint32_t prompt_count;
    uint32_t prompt_offset;
    uint32_t vocab_index_offset;
    uint32_t vocab_data_offset;
    uint32_t vocab_data_bytes;
    uint32_t reserved[10];
};

struct TensorDesc {
    uint32_t id;
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t groups;
    uint32_t data_offset;
    uint32_t data_bytes;
    uint32_t scale_offset;
    uint32_t scale_bytes;
};

static_assert(sizeof(ModelHeader) == 128, "Model header layout drift");
static_assert(sizeof(TensorDesc) == 36, "Tensor descriptor layout drift");

enum TensorId : uint32_t {
    T_TOK_EMB = 0,
    T_PLE_TABLE = 1,
    T_PLE_MODEL_PROJ = 2,
    T_PLE_PROJ_NORM = 3,
    T_BLOCKS = 4,
};

enum BlockTensorOffset : uint32_t {
    B_ATTN_NORM = 0,
    B_Q_PROJ = 1,
    B_K_PROJ = 2,
    B_V_PROJ = 3,
    B_O_PROJ = 4,
    B_FFN_NORM = 5,
    B_FFN_GATE = 6,
    B_FFN_UP = 7,
    B_FFN_DOWN = 8,
    B_PLE_GATE = 9,
    B_PLE_PROJ = 10,
    B_PLE_NORM = 11,
    B_TENSOR_COUNT = 12,
};

static inline uint32_t block_tensor(uint32_t layer, BlockTensorOffset offset) {
    return T_BLOCKS + layer * B_TENSOR_COUNT + static_cast<uint32_t>(offset);
}

static inline uint32_t out_norm_tensor(uint32_t n_layers) {
    return T_BLOCKS + n_layers * B_TENSOR_COUNT;
}
