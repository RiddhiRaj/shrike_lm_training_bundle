#include "oled_display.h"

#include <U8g2lib.h>
#include <Wire.h>

namespace {

constexpr uint8_t OLED_SDA = 7;
constexpr uint8_t OLED_SCL = 6;
constexpr uint8_t OLED_ADDRESS = 0x3c;

U8G2_SSD1306_128X64_NONAME_F_SW_I2C display(
    U8G2_R0, OLED_SCL, OLED_SDA, U8X8_PIN_NONE);
bool display_ready = false;
char lines[8][22] = {};
int cursor_row = 0;
int cursor_col = 0;

void redraw() {
    if (!display_ready) return;
    display.clearBuffer();
    display.setFont(u8g2_font_5x7_tr);
    for (int row = 0; row < 8; ++row) {
        display.drawStr(0, 7 + row * 8, lines[row]);
    }
    display.sendBuffer();
}

void clear_lines() {
    memset(lines, 0, sizeof(lines));
    cursor_row = 0;
    cursor_col = 0;
}

void newline() {
    cursor_col = 0;
    if (cursor_row < 7) {
        ++cursor_row;
        return;
    }
    for (int row = 0; row < 7; ++row) {
        memcpy(lines[row], lines[row + 1], sizeof(lines[row]));
    }
    memset(lines[7], 0, sizeof(lines[7]));
}

}  // namespace

bool oled_begin() {
    pinMode(OLED_SDA, INPUT_PULLUP);
    pinMode(OLED_SCL, INPUT_PULLUP);
    if (!Wire.begin(OLED_SDA, OLED_SCL, 50000)) {
        Serial.println("OLED: failed to start I2C on SDA=IO7 SCL=IO6");
        return false;
    }
    delay(50);
    Wire.beginTransmission(OLED_ADDRESS);
    const bool detected = Wire.endTransmission() == 0;
    Wire.end();
    if (!detected) return false;

    display.setI2CAddress(OLED_ADDRESS << 1);
    display.begin();
    display_ready = true;
    Serial.println("OLED ready: address=0x3c SDA=IO7 SCL=IO6");
    oled_status("Shrike LM", "OLED on IO6/IO7");
    return true;
}

void oled_status(const char *line1, const char *line2) {
    if (!display_ready) return;
    clear_lines();
    snprintf(lines[2], sizeof(lines[2]), "%s", line1 ? line1 : "");
    snprintf(lines[4], sizeof(lines[4]), "%s", line2 ? line2 : "");
    redraw();
}

void oled_begin_text(const char *title) {
    if (!display_ready) return;
    clear_lines();
    snprintf(lines[0], sizeof(lines[0]), "%s", title ? title : "Shrike LM");
    cursor_row = 2;
    redraw();
}

void oled_append_text(const char *text, size_t length) {
    if (!display_ready || !text) return;
    for (size_t i = 0; i < length; ++i) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (ch == '\n') {
            newline();
            continue;
        }
        if (ch < 32 || ch > 126) continue;
        if (cursor_col >= 21) newline();
        lines[cursor_row][cursor_col++] = static_cast<char>(ch);
        lines[cursor_row][cursor_col] = '\0';
    }
    redraw();
}
