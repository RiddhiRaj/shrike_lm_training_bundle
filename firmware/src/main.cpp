#include <Arduino.h>
#include <esp_heap_caps.h>

#include "model_runtime.h"
#include "oled_display.h"

namespace {

constexpr int MCU_LED = 21;
constexpr uint32_t MAX_NEW_TOKENS = 24;
ShrikeRuntime runtime;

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

void run_generation() {
    const ModelHeader *header = runtime.header();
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
    Serial.printf("Prompt token IDs (%u):", runtime.prompt_count());
    for (uint32_t i = 0; i < runtime.prompt_count(); ++i) {
        Serial.printf(" %u", runtime.prompt_token(i));
    }
    Serial.println();

    oled_status("Shrike LM INT4", "Prefilling prompt...");
    print_heap("Before generation");
    uint16_t next_token = 0;
    for (uint32_t position = 0; position < runtime.prompt_count(); ++position) {
        const uint32_t started = millis();
        digitalWrite(MCU_LED, HIGH);
        next_token = runtime.infer_token(runtime.prompt_token(position), position);
        digitalWrite(MCU_LED, LOW);
        Serial.printf(
            "prefill %u/%u: input=%u next=%u time=%u ms\n",
            position + 1,
            runtime.prompt_count(),
            runtime.prompt_token(position),
            next_token,
            millis() - started
        );
    }

    oled_begin_text("Once upon... robot");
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
        const uint32_t next_position = runtime.prompt_count() + generated;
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
    Serial.println("Send 'r' over serial to generate again.");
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

    if (oled_begin_auto()) {
        Serial.printf("OLED detected: address=0x%02x SDA=%d SCL=%d\n",
            oled_address(), oled_sda_pin(), oled_scl_pin());
    } else {
        Serial.println("OLED not detected on safe candidate GPIO pairs; serial output remains active.");
    }
    print_heap("After OLED init");

    if (!runtime.begin()) fatal("model.bin invalid");
    print_heap("After model mmap");
    run_generation();
}

void loop() {
    if (Serial.available()) {
        const int value = Serial.read();
        if (value == 'r' || value == 'R') ESP.restart();
    }
    delay(20);
}

