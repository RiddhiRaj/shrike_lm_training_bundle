// Run the firmware's actual inference code with an in-memory partition.
// The host stand-ins model only the ESP APIs used by model_runtime.cpp.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <semaphore>
#include <thread>
#include <vector>

#define IRAM_ATTR
constexpr int ESP_OK = 0, ESP_PARTITION_TYPE_DATA = 0, SPI_FLASH_MMAP_INST = 0;
using esp_partition_subtype_t = unsigned;
using spi_flash_mmap_handle_t = unsigned;
struct esp_partition_t { size_t size; } partition;
std::vector<uint32_t> image;
const esp_partition_t *esp_partition_find_first(int, unsigned, const char *) { return &partition; }
int esp_partition_read(const esp_partition_t *, size_t offset, void *data, size_t size) {
    assert(offset + size <= partition.size);
    memcpy(data, reinterpret_cast<const uint8_t *>(image.data()) + offset, size);
    return ESP_OK;
}
int esp_partition_mmap(const esp_partition_t *, size_t offset, size_t size, int,
                       const void **ptr, unsigned *) {
    assert(offset == 0 && size <= partition.size);
    *ptr = image.data();
    return ESP_OK;
}
struct {
    void println(const char *message) { puts(message); }
    template<typename... Args> void printf(const char *fmt, Args... args) { std::printf(fmt, args...); }
} Serial;

constexpr int pdTRUE = 1, pdPASS = 1, portMAX_DELAY = -1;
using TaskHandle_t = std::binary_semaphore *;
using SemaphoreHandle_t = std::binary_semaphore *;
std::binary_semaphore start_job(0), done(0);
std::thread worker;
bool enable_worker = false, stopping = false;
struct Stop {};
int xPortGetCoreID() { return 1; }
SemaphoreHandle_t xSemaphoreCreateBinary() { return &done; }
void vSemaphoreDelete(SemaphoreHandle_t) {}
void xSemaphoreGive(SemaphoreHandle_t s) { s->release(); }
void xSemaphoreTake(SemaphoreHandle_t s, int) { s->acquire(); }
void xTaskNotifyGive(TaskHandle_t task) { task->release(); }
void ulTaskNotifyTake(int, int) {
    start_job.acquire();
    if (stopping) throw Stop{};
}
int xTaskCreatePinnedToCore(void (*fn)(void *), const char *, int, void *ctx, int,
                            TaskHandle_t *task, int) {
    if (!enable_worker) return 0;
    *task = &start_job;
    worker = std::thread([=] {
        try { fn(ctx); } catch (const Stop &) {}
    });
    return pdPASS;
}

#include "model_runtime.cpp"

std::vector<uint16_t> generate(ShrikeRuntime &model, bool skip_logits) {
    uint16_t token = 0;
    const uint32_t n = model.prompt_count();
    for (uint32_t i = 0; i < n; ++i) {
        token = model.infer_token(model.prompt_token(i), i, !skip_logits || i + 1 == n);
    }
    std::vector<uint16_t> result{token};
    for (uint32_t i = n; token != 2 && i < n + 23; ++i) {
        token = model.infer_token(token, i);
        result.push_back(token);
    }
    return result;
}

void compare_positions(ShrikeRuntime &full, ShrikeRuntime &fast) {
    uint16_t tokens[128];
    const uint32_t prompt = full.prompt_count();
    for (uint32_t i = 0; i < 128; ++i) {
        tokens[i] = i < prompt ? full.prompt_token(i) : (i * 7919u + 13u) % 12288u;
    }
    const uint32_t before = fast.skipped_blocks();
    for (uint32_t i = 0; i < 128; ++i) {
        assert(full.infer_token(tokens[i], i) == fast.infer_token(tokens[i], i));
    }
    const uint32_t skipped = fast.skipped_blocks() - before;
    std::printf("128 predictions agree with the full scan, %u of %u blocks skipped\n",
                skipped, 128u * 12288u);
    assert(skipped > 0);

    // Extend, shorten and branch within the cached sequence. No stale suffix
    // may survive a divergent token, even if the following tokens match.
    assert(fast.reusable_prefix(tokens, 128) == 127);
    assert(fast.reusable_prefix(tokens, 5) == 4);
    assert(fast.reusable_prefix(tokens, 1) == 0);
    tokens[3] ^= 1;
    assert(fast.reusable_prefix(tokens, 12) == 3);
    for (uint32_t i = 0; i < 12; ++i) {
        const auto expected = full.infer_token(tokens[i], i);
        if (i < 3) continue;
        const auto actual = fast.infer_token(tokens[i], i, i == 11);
        if (i == 3) assert(fast.reusable_prefix(tokens, 12) == 4);
        if (i == 11) assert(actual == expected);
    }
    assert(fast.reusable_prefix(tokens, 13) == 12);
    assert(full.infer_token(tokens[12], 12) == fast.infer_token(tokens[12], 12));
    tokens[0] ^= 1;
    assert(fast.reusable_prefix(tokens, 13) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    assert(file && file.tellg() > 0);
    partition.size = file.tellg();
    image.resize((partition.size + 3) / 4);
    file.seekg(0).read(reinterpret_cast<char *>(image.data()), partition.size);
    assert(file);

    ShrikeRuntime serial, parallel;
    assert(serial.begin(false) && !serial.parallel());
    assert(serial.vocab_cache_bytes() == 0);
    const auto expected = generate(serial, false);
    assert(generate(serial, true) == expected);
    enable_worker = true;
    assert(parallel.begin() && parallel.parallel());
    assert(parallel.vocab_cache_bytes() == 110592);
    assert(generate(parallel, true) == expected);
    assert(generate(parallel, false) == expected);
    compare_positions(serial, parallel);
    stopping = true;
    start_job.release();
    worker.join();

    std::printf("%s: full, cache-only and parallel predictions agree (%zu tokens)\n",
                argv[1], expected.size());
}
