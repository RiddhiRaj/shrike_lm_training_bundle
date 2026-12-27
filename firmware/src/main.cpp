#include <Arduino.h>
#include <esp_heap_caps.h>
#include <stdlib.h>

#include "model_runtime.h"
#include "oled_display.h"

namespace {

constexpr int MCU_LED = 21;
constexpr uint32_t MAX_NEW_TOKENS = 24;
constexpr size_t SERIAL_LINE_BYTES = 1024;
ShrikeRuntime runtime;
char serial_line[SERIAL_LINE_BYTES] = {};
size_t serial_line_length = 0;

void print_heap(const char *stage) {
    Serial.printf(
        "%s: free internal=%u, largest internal=%u, free PSRAM=%u\n",
        stage,
        heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
        heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM)
    );
}

void fatal(const char *message) {
    Serial.printf("FATAL: %s\n", message);
    oled_status("Shrike LM error", message);
    while (true) {
        digitalWrite(MCU_LED, !digitalRead(MCU_LED));
        delay(250);
    }
}

float token_rate(uint32_t tokens, uint32_t elapsed_us) {
    return elapsed_us ? 1000000.0f * tokens / elapsed_us : 0.0f;
}

void run_generation(const uint16_t *tokens, uint32_t count, const char *title,
                    bool stream = false, uint32_t limit = MAX_NEW_TOKENS) {
    const uint32_t context = runtime.header()->max_seq_len;
    if (!count || count >= context || !limit || limit >= context) {
        Serial.println("SHRIKE_ERROR Prompt and output limits must be between 1 and 127 tokens.");
        return;
    }
    limit = min(limit, context - count);
    if (!stream) oled_status("Shrike LM INT4", "Prefilling prompt...");
    digitalWrite(MCU_LED, HIGH);
    const uint32_t started = micros();
    const uint32_t reused = runtime.reusable_prefix(tokens, count);
    uint16_t next = 0;
    for (uint32_t pos = reused; pos < count; ++pos) {
        next = runtime.infer_token(tokens[pos], pos, pos + 1 == count);
        if (stream && (pos + 1) % 8 == 0 && pos + 1 < count) {
            Serial.printf("SHRIKE_PREFILL %u %u\n", pos + 1, count);
        }
    }
    const uint32_t prefill_us = micros() - started;
    if (!stream) {
        oled_begin_text(title);
        Serial.println("\n--- SHRike greedy generation ---");
    }

    // The final prompt forward pass already produced the first prediction.
    uint32_t emitted = 0, steps = 0;
    const uint32_t decode_started = micros();
    while (next != 2 && emitted < limit) {
        if (stream) {
            Serial.printf("SHRIKE_TOKEN %u\n", next);
        } else {
            char piece[64] = {};
            const size_t length = runtime.token_piece(next, piece, sizeof(piece));
            Serial.write(reinterpret_cast<const uint8_t *>(piece), length);
            oled_append_text(piece, length);
        }
        if (++emitted == limit) break;
        next = runtime.infer_token(next, count + steps);
        ++steps;
    }
    const uint32_t decode_us = micros() - decode_started;
    digitalWrite(MCU_LED, LOW);
    if (!stream) Serial.println("\n--- generation complete ---");
    Serial.printf(
        "SHRIKE_DONE {\"prompt_tokens\":%u,\"reused_tokens\":%u,\"generated_tokens\":%u,\"prefill_us\":%u,"
        "\"decode_steps\":%u,\"decode_us\":%u,\"decode_tps\":%.3f,\"eos\":%s}\n",
        count, reused, emitted, prefill_us, steps, decode_us, token_rate(steps, decode_us),
        next == 2 ? "true" : "false"
    );
}

void run_default_generation() {
    static uint16_t prompt[128] = {};
    const uint32_t count = min(runtime.prompt_count(), static_cast<uint32_t>(128));
    for (uint32_t index = 0; index < count; ++index) {
        prompt[index] = runtime.prompt_token(index);
    }
    run_generation(prompt, count, "Shrike prompt");
}

void run_benchmark() {
    const ModelHeader *header = runtime.header();
    if (!runtime.prompt_count()) return;
    // Run all positions and make a full prediction each time, even on a warm cache.
    const uint32_t before = runtime.skipped_blocks();
    const uint32_t started = micros();
    for (uint32_t position = 0; position < runtime.prompt_count(); ++position) {
        runtime.infer_token(runtime.prompt_token(position), position);
    }
    const uint32_t elapsed = micros() - started;
    Serial.printf(
        "SHRIKE_BENCHMARK {\"model_bytes\":%u,\"prompt_tokens\":%u,"
        "\"total_ms\":%u,\"mean_token_ms\":%.3f,\"tokens_per_second\":%.3f,"
        "\"cores\":%u,\"vocab_cache_bytes\":%u,\"skipped_blocks\":%u,\"free_internal_bytes\":%u,"
        "\"largest_internal_block_bytes\":%u,\"psram_bytes\":%u}\n",
        header->file_bytes,
        runtime.prompt_count(),
        elapsed / 1000,
        static_cast<double>(elapsed) / (1000.0 * runtime.prompt_count()),
        token_rate(runtime.prompt_count(), elapsed),
        runtime.parallel() ? 2u : 1u,
        runtime.vocab_cache_bytes(),
        runtime.skipped_blocks() - before,
        heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
        heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM)
    );
}

void handle_serial_line(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if (!*line) return;
    if (line[0] == '?' && !line[1]) {
        Serial.printf("SHRIKE_READY 1 %08x\n", runtime.header()->payload_crc32);
        return;
    }
    if ((line[0] == 'r' || line[0] == 'R') && !line[1]) {
        run_default_generation();
        return;
    }
    if ((line[0] == 'b' || line[0] == 'B') && !line[1]) {
        run_benchmark();
        return;
    }
    const bool stream = line[0] == 's';
    if ((!stream && line[0] != 'p' && line[0] != 'P') || (line[1] != ' ' && line[1] != '\t')) {
        Serial.println("Commands: ? | r | b | p <token IDs> | s <limit> <token IDs>");
        return;
    }

    uint16_t values[128] = {};
    uint32_t count = 0;
    char *cursor = line + 2;
    while (*cursor) {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == ',') ++cursor;
        if (!*cursor) break;
        char *end = nullptr;
        const unsigned long value = strtoul(cursor, &end, 10);
        if (*cursor < '0' || *cursor > '9' || (*end && *end != ',' && *end != ' ' && *end != '\t') ||
            value >= runtime.header()->vocab_size || count >= 128) {
            Serial.println("SHRIKE_ERROR Invalid prompt token list or token outside vocabulary.");
            return;
        }
        values[count++] = static_cast<uint16_t>(value);
        cursor = end;
    }
    if (stream) {
        if (count < 2 || values[1] != 1) {
            Serial.println("SHRIKE_ERROR Expected s <limit> <BOS and prompt token IDs>.");
            return;
        }
        run_generation(values + 1, count - 1, "USB prompt", true, values[0]);
    } else {
        run_generation(values, count, "Host prompt");
    }
}

}  // namespace

void setup() {
    pinMode(MCU_LED, OUTPUT);
    digitalWrite(MCU_LED, LOW);
    Serial.setRxBufferSize(SERIAL_LINE_BYTES);
    Serial.begin(115200);
    const uint32_t serial_deadline = millis() + 3000;
    while (!Serial && millis() < serial_deadline) delay(10);
    delay(250);

    Serial.println("\nShrike-Fi LM boot");
    Serial.printf("CPU=%u MHz flash=%u bytes PSRAM=%s (%u bytes)\n",
        getCpuFrequencyMhz(),
        ESP.getFlashChipSize(),
        psramFound() ? "yes" : "no",
        ESP.getPsramSize());
    print_heap("Boot");

    const bool has_oled = oled_begin();
    if (!has_oled) {
        Serial.println("OLED not detected on SDA=IO7 SCL=IO6; serial output remains active.");
    }
    print_heap("After OLED init");

    if (!runtime.begin()) fatal("model.bin invalid");
    print_heap("After model mmap");
    Serial.println("Shrike LM ready. Send r for the default prompt or ? for USB control.");
    if (has_oled && !Serial.available()) run_default_generation();
}

void loop() {
    static bool discard_line = false;
    while (Serial.available()) {
        const int value = Serial.read();
        if (value == '\r') continue;
        if (value == '\n') {
            serial_line[serial_line_length] = '\0';
            if (discard_line) Serial.println("SHRIKE_ERROR Serial command too long.");
            else if (serial_line_length) handle_serial_line(serial_line);
            discard_line = false;
            serial_line_length = 0;
        } else if (serial_line_length + 1 < SERIAL_LINE_BYTES) {
            serial_line[serial_line_length++] = static_cast<char>(value);
        } else {
            discard_line = true;
        }
    }
    delay(1);
}
