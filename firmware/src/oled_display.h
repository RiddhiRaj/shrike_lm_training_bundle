#pragma once

#include <Arduino.h>

bool oled_begin();
void oled_status(const char *line1, const char *line2 = nullptr);
void oled_begin_text(const char *title);
void oled_append_text(const char *text, size_t length);
