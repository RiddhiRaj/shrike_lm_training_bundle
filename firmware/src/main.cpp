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

void run_generation(const uint16_t *prompt_tokens, uint32_t prompt_count, const char *title) {
    const ModelHeader *header = runtime.header();
    if (!prompt_tokens || prompt_count == 0 || prompt_count >= header->max_seq_len) {
        Serial.println("Prompt must contain 1..context-1 token IDs.");
        return;
    }
    Serial.printf(
        "Model: vocab=%u d=%u layers=%u Q/KV=%u/%u context=%u file=%u bytes\n",
        header->vocab_size,
        header->d_model,
        header->n_layers,
        header->n_q_heads,
        header->n_kv_heads,
        header->max_seq_len,
        header->file_bytes
    );
    Serial.printf("Prompt token IDs (%u):", prompt_count);
    for (uint32_t i = 0; i < prompt_count; ++i) {
        Serial.printf(" %u", prompt_tokens[i]);
    }
    Serial.println();

    oled_status("Shrike LM INT4", "Prefilling prompt...");
    print_heap("Before generation");
    uint16_t next_token = 0;
    for (uint32_t position = 0; position < prompt_count; ++position) {
        const uint32_t started = millis();
        digitalWrite(MCU_LED, HIGH);
        next_token = runtime.infer_token(prompt_tokens[position], position);
        digitalWrite(MCU_LED, LOW);
        Serial.printf(
            "prefill %u/%u: input=%u next=%u time=%u ms\n",
            position + 1,
            prompt_count,
            prompt_tokens[position],
            next_token,
            millis() - started
        );
    }

    oled_begin_text(title);
    Serial.println("\n--- SHRike greedy generation ---");
    for (uint32_t generated = 0; generated < MAX_NEW_TOKENS; ++generated) {
        if (next_token == 2) {
            Serial.println("\n<EOS>");
            break;
        }
        char piece[64] = {};
        const size_t piece_length = runtime.token_piece(next_token, piece, sizeof(piece));
        if (piece_length) {
            Serial.write(reinterpret_cast<const uint8_t *>(piece), piece_length);
            oled_append_text(piece, piece_length);
        }
        const uint32_t next_position = prompt_count + generated;
        if (generated + 1 >= MAX_NEW_TOKENS || next_position >= header->max_seq_len) break;
        const uint32_t started = millis();
        digitalWrite(MCU_LED, HIGH);
        const uint16_t input_token = next_token;
        next_token = runtime.infer_token(input_token, next_position);
        digitalWrite(MCU_LED, LOW);
        Serial.printf(
            "\n[token %u input=%u next=%u time=%u ms] ",
            generated + 1,
            input_token,
            next_token,
            millis() - started
        );
    }
    Serial.println("\n--- generation complete ---");
    print_heap("After generation");
    Serial.println("Send 'r' for the default prompt or paste 'p <token IDs>' for a new prompt.");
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
    const uint32_t started = millis();
    for (uint32_t position = 0; position < runtime.prompt_count(); ++position) {
        runtime.infer_token(runtime.prompt_token(position), position);
    }
    const uint32_t elapsed = millis() - started;
    Serial.printf(
        "SHRIKE_BENCHMARK {\"model_bytes\":%u,\"prompt_tokens\":%u,"
        "\"total_ms\":%u,\"mean_token_ms\":%.3f,\"free_internal_bytes\":%u,"
        "\"largest_internal_block_bytes\":%u,\"psram_bytes\":%u}\n",
        header->file_bytes,
        runtime.prompt_count(),
        elapsed,
        static_cast<double>(elapsed) / runtime.prompt_count(),
        heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
        heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM)
    );
}

void handle_serial_line(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if ((line[0] == 'r' || line[0] == 'R') && line[1] == '\0') {
        run_default_generation();
        return;
    }
    if ((line[0] == 'b' || line[0] == 'B') && line[1] == '\0') {
        run_benchmark();
        return;
    }
    if ((line[0] != 'p' && line[0] != 'P') || (line[1] != ' ' && line[1] != '\t')) {
        Serial.println("Commands: r | b | p <BOS and prompt token IDs>");
        return;
    }

    uint16_t tokens[128] = {};
    uint32_t count = 0;
    char *cursor = line + 2;
    while (*cursor) {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == ',') ++cursor;
        if (!*cursor) break;
        char *end = nullptr;
        const unsigned long value = strtoul(cursor, &end, 10);
        if (end == cursor || value >= runtime.header()->vocab_size || count >= 128) {
            Serial.println("Invalid prompt token list or token outside vocabulary.");
            return;
        }
        tokens[count++] = static_cast<uint16_t>(value);
        cursor = end;
    }
    run_generation(tokens, count, "Host prompt");
}

}  // namespace

void setup() {
    pinMode(MCU_LED, OUTPUT);
    digitalWrite(MCU_LED, LOW);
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

    if (!oled_begin()) {
        Serial.println("OLED not detected on SDA=IO7 SCL=IO6; serial output remains active.");
    }
    print_heap("After OLED init");

    if (!runtime.begin()) fatal("model.bin invalid");
    print_heap("After model mmap");
    run_default_generation();
}

void loop() {
    while (Serial.available()) {
        const int value = Serial.read();
        if (value == '\r') continue;
        if (value == '\n') {
            serial_line[serial_line_length] = '\0';
            if (serial_line_length) handle_serial_line(serial_line);
            serial_line_length = 0;
        } else if (serial_line_length + 1 < SERIAL_LINE_BYTES) {
            serial_line[serial_line_length++] = static_cast<char>(value);
        } else {
            serial_line_length = 0;
            Serial.println("Serial command too long.");
        }
    }
    delay(20);
}
