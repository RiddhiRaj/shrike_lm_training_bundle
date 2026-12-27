#!/bin/sh
# Use empty SDK include files. The test provides its small ESP and RTOS API
# substitutes before including the real sources.
set -eu
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
mkdir "$build/freertos"
for header in Arduino.h esp_partition.h esp_spi_flash.h freertos/FreeRTOS.h freertos/semphr.h freertos/task.h
do
    touch "$build/$header"
done
c++ -std=c++20 -O3 -ffast-math -pthread -Wall -Wextra -fsanitize=address,undefined \
    -fno-sanitize-recover=all -I"$build" -Ifirmware/src tests/test_runtime.cpp -o "$build/runtime"
for model in tinystories simplewiki
do
    "$build/runtime" "models/butterfly-$model-12m/deployment/model.bin"
done
