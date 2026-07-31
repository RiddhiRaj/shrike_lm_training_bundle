#include "fpga_bridge.h"

#include <SPI.h>

#include "fpga_bitstream.inc"

namespace {

constexpr int PIN_MISO = 13;
constexpr int PIN_MOSI = 11;
constexpr int PIN_SCK = 12;
constexpr int PIN_CS = 10;
constexpr int PIN_PWR = 9;
constexpr int PIN_EN = 8;

constexpr uint16_t FPGA_SCL = 1u << 12;  // FPGA GPIO17, physical pin 8.
constexpr uint16_t FPGA_SDA = 1u << 13;  // FPGA GPIO18, physical pin 9.
constexpr uint16_t FPGA_ALL_INPUTS = 0x3fffu;

SPIClass fpga_spi(FSPI);
uint16_t direction = FPGA_ALL_INPUTS;
bool ready = false;

void select() {
    digitalWrite(PIN_CS, LOW);
    delayMicroseconds(5);
}

void deselect() {
    delayMicroseconds(5);
    digitalWrite(PIN_CS, HIGH);
    delayMicroseconds(5);
}

void command(uint8_t cmd, uint8_t data) {
    fpga_spi.beginTransaction(SPISettings(500000, MSBFIRST, SPI_MODE0));
    select();
    fpga_spi.transfer(cmd);
    fpga_spi.transfer(data);
    deselect();
    fpga_spi.endTransaction();
}

uint16_t read_all() {
    fpga_spi.beginTransaction(SPISettings(500000, MSBFIRST, SPI_MODE0));
    select();
    const uint8_t high = fpga_spi.transfer(0);
    delayMicroseconds(20);
    const uint8_t low = fpga_spi.transfer(0);
    deselect();
    fpga_spi.endTransaction();
    return static_cast<uint16_t>(low) |
        (static_cast<uint16_t>(high & 0x3fu) << 8);
}

void set_lines(bool scl_release, bool sda_release) {
    uint16_t next = direction | FPGA_SCL | FPGA_SDA;
    if (!scl_release) next &= ~FPGA_SCL;
    if (!sda_release) next &= ~FPGA_SDA;
    if (next == direction) return;
    direction = next;
    command(0x11, static_cast<uint8_t>((direction >> 8) & 0x3fu));
}

void i2c_start() {
    set_lines(true, true);
    set_lines(true, false);
    set_lines(false, false);
}

void i2c_stop() {
    set_lines(false, false);
    set_lines(true, false);
    set_lines(true, true);
}

bool i2c_write_byte(uint8_t value) {
    for (uint8_t mask = 0x80; mask; mask >>= 1) {
        const bool bit = value & mask;
        set_lines(false, bit);
        set_lines(true, bit);
        set_lines(false, bit);
    }
    set_lines(false, true);
    set_lines(true, true);
    const bool ack = (read_all() & FPGA_SDA) == 0;
    set_lines(false, true);
    return ack;
}

void program_fpga() {
    pinMode(PIN_PWR, OUTPUT);
    pinMode(PIN_EN, OUTPUT);
    pinMode(PIN_CS, OUTPUT);
    digitalWrite(PIN_PWR, LOW);
    digitalWrite(PIN_EN, LOW);
    digitalWrite(PIN_CS, HIGH);

    fpga_spi.begin(PIN_SCK, PIN_MISO, PIN_MOSI, PIN_CS);
    delay(3);
    digitalWrite(PIN_PWR, HIGH);
    digitalWrite(PIN_EN, HIGH);
    digitalWrite(PIN_CS, LOW);
    delay(10);
    digitalWrite(PIN_CS, HIGH);
    delay(1);

    fpga_spi.beginTransaction(SPISettings(16000000, MSBFIRST, SPI_MODE0));
    const size_t length = shrike_gpio_bridge_bitstream_len;
    for (size_t offset = 0; offset < length; offset += 256) {
        const size_t count = min<size_t>(256, length - offset);
        select();
        for (size_t i = 0; i < count; ++i) {
            fpga_spi.transfer(shrike_gpio_bridge_bitstream[offset + i]);
        }
        deselect();
    }
    fpga_spi.endTransaction();
    delay(10);
}

}  // namespace

bool fpga_bridge_begin() {
    Serial.printf("Programming FPGA GPIO bridge (%u bytes)...\n",
        shrike_gpio_bridge_bitstream_len);
    program_fpga();

    direction = FPGA_ALL_INPUTS;
    command(0x20, 0x00);
    command(0x21, 0x00);
    command(0x10, 0xff);
    command(0x11, 0x3f);
    ready = true;

    const uint16_t released = read_all();
    direction &= static_cast<uint16_t>(~(FPGA_SCL | FPGA_SDA));
    command(0x11, static_cast<uint8_t>((direction >> 8) & 0x3fu));
    delayMicroseconds(50);
    const uint16_t driven_low = read_all();
    direction = FPGA_ALL_INPUTS;
    command(0x11, 0x3f);
    const bool self_test = (released & (FPGA_SCL | FPGA_SDA)) ==
            (FPGA_SCL | FPGA_SDA) &&
        (driven_low & (FPGA_SCL | FPGA_SDA)) == 0;
    Serial.printf(
        "FPGA GPIO bridge self-test: released=0x%04x low=0x%04x %s\n",
        released, driven_low, self_test ? "PASS" : "FAIL");
    set_lines(true, true);
    return self_test;
}

bool fpga_i2c_probe(uint8_t address) {
    if (!ready) return false;
    i2c_start();
    const bool ack = i2c_write_byte(static_cast<uint8_t>(address << 1));
    i2c_stop();
    return ack;
}

extern "C" uint8_t fpga_u8x8_byte(
    u8x8_t *u8x8,
    uint8_t msg,
    uint8_t arg_int,
    void *arg_ptr
) {
    switch (msg) {
        case U8X8_MSG_BYTE_INIT:
            return ready ? 1 : 0;
        case U8X8_MSG_BYTE_SET_DC:
            return 1;
        case U8X8_MSG_BYTE_START_TRANSFER:
            i2c_start();
            return i2c_write_byte(u8x8_GetI2CAddress(u8x8)) ? 1 : 0;
        case U8X8_MSG_BYTE_SEND: {
            const uint8_t *data = static_cast<const uint8_t *>(arg_ptr);
            while (arg_int--) {
                if (!i2c_write_byte(*data++)) return 0;
            }
            return 1;
        }
        case U8X8_MSG_BYTE_END_TRANSFER:
            i2c_stop();
            return 1;
        default:
            return 0;
    }
}
