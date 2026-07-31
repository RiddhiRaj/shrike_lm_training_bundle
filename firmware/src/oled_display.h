#pragma once

#include <Arduino.h>

bool oled_begin_auto();
void oled_status(const char *line1, const char *line2 = nullptr);
void oled_begin_text(const char *title);
void oled_append_text(const char *text, size_t length);
int oled_sda_pin();
int oled_scl_pin();
uint8_t oled_address();

