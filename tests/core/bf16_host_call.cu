// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Must not compile: codec math may not be called from host code.
#include "core/bf16.cuh"

int main() {
    return int(retransmit::bf16_exponent(uint16_t(0x3f80u)));
}
