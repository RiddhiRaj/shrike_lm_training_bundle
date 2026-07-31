#pragma once

#include <Arduino.h>
#include <U8g2lib.h>

bool fpga_bridge_begin();
bool fpga_i2c_probe(uint8_t address);

extern "C" uint8_t fpga_u8x8_byte(
    u8x8_t *u8x8, uint8_t msg, uint8_t arg_int, void *arg_ptr
);
