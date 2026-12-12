/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include "engine.hpp"

// The arena parameter is kept for source compatibility; the engine owns no memory.
Engine::Engine(MemoryArena&) {}

void Engine::forward(AttentionContext& ctx) {
    run_attention_forward(ctx);
}

void Engine::backward(AttentionContext& ctx) {
    run_attention_backward(ctx);
}

void Engine::backward(subq::AttentionBackwardContext<float>& ctx) {
    subq::run_attention_backward_raw(ctx);
}

void Engine::backward(subq::AttentionBackwardContext<double>& ctx) {
    subq::run_attention_backward_raw(ctx);
}
