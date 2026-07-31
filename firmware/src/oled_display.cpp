#include "oled_display.h"
#include "fpga_bridge.h"

#include <U8g2lib.h>
#include <Wire.h>

namespace {

class U8G2_SSD1306_FPGA_I2C : public U8G2 {
public:
    explicit U8G2_SSD1306_FPGA_I2C(const u8g2_cb_t *rotation) : U8G2() {
        u8g2_Setup_ssd1306_i2c_128x64_noname_f(
            &u8g2, rotation, fpga_u8x8_byte, u8x8_gpio_and_delay_arduino);
    }
};

struct PinPair {
    int sda;
    int scl;
};

// Avoid Shrike-Fi FPGA GPIO 8-13, native USB GPIO 19/20, LED GPIO21,
// and boot strap GPIO0. Common adjacent header pairs are tried both ways.
constexpr PinPair CANDIDATES[] = {
    {17, 18}, {18, 17}, {1, 2},   {2, 1},   {4, 5},   {5, 4},
    {6, 7},   {7, 6},   {14, 15}, {15, 14}, {38, 39}, {39, 38},
    {40, 41}, {41, 40}, {41, 42}, {42, 41}, {47, 48}, {48, 47},
};

U8G2 *display = nullptr;
int found_sda = -1;
int found_scl = -1;
uint8_t found_address = 0;
char lines[8][22] = {};
int cursor_row = 0;
int cursor_col = 0;

bool probe(int sda, int scl, uint8_t address) {
    Wire.end();
    if (!Wire.begin(sda, scl, 100000)) {
        return false;
    }
    Wire.beginTransmission(address);
    return Wire.endTransmission() == 0;
}

uint8_t scan_user_oled() {
    constexpr int sda = 7;
    constexpr int scl = 6;
    Wire.end();
    pinMode(sda, INPUT_PULLUP);
    pinMode(scl, INPUT_PULLUP);
    delay(300);
    Serial.printf(
        "OLED wiring test: SDA=IO7 level=%d SCL=IO6 level=%d\n",
        digitalRead(sda), digitalRead(scl));
    if (!Wire.begin(sda, scl, 50000)) {
        Serial.println("OLED wiring test: Wire.begin(IO7, IO6) failed");
        return 0;
    }
    delay(50);
    uint8_t detected = 0;
    for (uint8_t address = 1; address < 0x7f; ++address) {
        Wire.beginTransmission(address);
        const uint8_t result = Wire.endTransmission();
        if (result != 0) continue;
        Serial.printf("ESP IO7/IO6 I2C ACK: 0x%02x\n", address);
        if (detected == 0) detected = address;
    }
    Wire.end();
    return detected;
}

void redraw() {
    if (!display) return;
    display->clearBuffer();
    display->setFont(u8g2_font_5x7_tr);
    for (int row = 0; row < 8; ++row) {
        display->drawStr(0, 7 + row * 8, lines[row]);
    }
    display->sendBuffer();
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

bool oled_begin_auto() {
    const uint8_t wired_address = scan_user_oled();
    if (wired_address != 0) {
        found_sda = 7;
        found_scl = 6;
        found_address = wired_address;
        display = new U8G2_SSD1306_128X64_NONAME_F_SW_I2C(
            U8G2_R0,
            static_cast<uint8_t>(found_scl),
            static_cast<uint8_t>(found_sda),
            U8X8_PIN_NONE
        );
        display->setI2CAddress(found_address << 1);
        display->begin();
        oled_status("Shrike LM", "OLED on IO6/IO7");
        return true;
    }

    for (const PinPair pair : CANDIDATES) {
        if (pair.sda == 7 && pair.scl == 6) continue;
        for (const uint8_t address : {uint8_t(0x3C), uint8_t(0x3D)}) {
            if (!probe(pair.sda, pair.scl, address)) continue;
            found_sda = pair.sda;
            found_scl = pair.scl;
            found_address = address;
            Wire.end();
            display = new U8G2_SSD1306_128X64_NONAME_F_SW_I2C(
                U8G2_R0,
                static_cast<uint8_t>(found_scl),
                static_cast<uint8_t>(found_sda),
                U8X8_PIN_NONE
            );
            display->setI2CAddress(found_address << 1);
            display->begin();
            oled_status("Shrike LM", "OLED detected");
            return true;
        }
    }
    Wire.end();

    if (!fpga_bridge_begin()) return false;
    uint8_t detected_address = 0;
    Serial.println("Scanning FPGA-header I2C addresses...");
    for (uint8_t address = 1; address < 0x7f; ++address) {
        if (!fpga_i2c_probe(address)) continue;
        Serial.printf("FPGA-header I2C ACK: 0x%02x\n", address);
        if (detected_address == 0) detected_address = address;
    }
    if (detected_address != 0) {
        // Shrike-Fi FPGA physical pin 9/SDA (GPIO18) and pin 8/SCL
        // (GPIO17) are reached through the internal ESP32-to-FPGA SPI bus.
        found_sda = 18;
        found_scl = 17;
        found_address = detected_address;
        display = new U8G2_SSD1306_FPGA_I2C(U8G2_R0);
        display->setI2CAddress(found_address << 1);
        display->begin();
        Serial.println(
            "OLED routed through FPGA header: SDA=GPIO18/PIN9 SCL=GPIO17/PIN8");
        oled_status("Shrike LM", "OLED via FPGA");
        return true;
    }
    return false;
}

void oled_status(const char *line1, const char *line2) {
    if (!display) return;
    clear_lines();
    snprintf(lines[2], sizeof(lines[2]), "%s", line1 ? line1 : "");
    snprintf(lines[4], sizeof(lines[4]), "%s", line2 ? line2 : "");
    redraw();
}

void oled_begin_text(const char *title) {
    if (!display) return;
    clear_lines();
    snprintf(lines[0], sizeof(lines[0]), "%s", title ? title : "Shrike LM");
    cursor_row = 2;
    redraw();
}

void oled_append_text(const char *text, size_t length) {
    if (!display || !text) return;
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

int oled_sda_pin() { return found_sda; }
int oled_scl_pin() { return found_scl; }
uint8_t oled_address() { return found_address; }

