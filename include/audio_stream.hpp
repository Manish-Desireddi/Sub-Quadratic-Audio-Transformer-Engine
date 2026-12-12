/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.  
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#pragma once
#include <vector>
#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <algorithm>
#include <iterator>

constexpr size_t AUDIO_CHUNK_CAPACITY = 16384;

// Fixed-capacity static audio buffer eliminating all heap malloc/free during streaming
template <size_t MaxSamples = AUDIO_CHUNK_CAPACITY>
class StaticAudioBuffer {
public:
    StaticAudioBuffer() noexcept : data_{}, size_(0) {}

    StaticAudioBuffer(std::initializer_list<float> init) noexcept : StaticAudioBuffer() {
        assign(init.begin(), init.end());
    }

    StaticAudioBuffer(const std::vector<float>& vec) noexcept : StaticAudioBuffer() {
        assign(vec.begin(), vec.end());
    }

    // Copies only the live samples. The defaulted copy would move all MaxSamples floats
    // (64 KiB) on every ring push/pop even for a 20 ms chunk. data_ is deliberately left
    // uninitialised here; only [0, size_) is ever observable.
    StaticAudioBuffer(const StaticAudioBuffer& other) noexcept : size_(other.size_) {
        std::copy(other.data_.begin(), other.data_.begin() + size_, data_.begin());
    }

    StaticAudioBuffer& operator=(const StaticAudioBuffer& other) noexcept {
        if (this != &other) {
            size_ = other.size_;
            std::copy(other.data_.begin(), other.data_.begin() + size_, data_.begin());
        }
        return *this;
    }

    StaticAudioBuffer& operator=(const std::vector<float>& vec) {
        assign(vec.begin(), vec.end());
        return *this;
    }

    template <typename InputIt>
    void assign(InputIt first, InputIt last) {
        size_t n = static_cast<size_t>(std::distance(first, last));
        if (n > MaxSamples) {
            n = MaxSamples;
        }
        std::copy(first, first + n, data_.begin());
        size_ = n;
    }

    void assign(size_t n, float val) {
        resize(n, val);
    }

    void resize(size_t n, float val = 0.0f) {
        if (n > MaxSamples) {
            n = MaxSamples;
        }
        if (n > size_) {
            std::fill(data_.begin() + size_, data_.begin() + n, val);
        }
        size_ = n;
    }

    void push_back(float val) noexcept {
        if (size_ < MaxSamples) {
            data_[size_++] = val;
        }
    }

    void clear() noexcept {
        size_ = 0;
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] constexpr size_t capacity() const noexcept { return MaxSamples; }
    [[nodiscard]] constexpr size_t max_size() const noexcept { return MaxSamples; }

    float* data() noexcept { return data_.data(); }
    const float* data() const noexcept { return data_.data(); }

    float& operator[](size_t idx) noexcept { return data_[idx]; }
    const float& operator[](size_t idx) const noexcept { return data_[idx]; }

    float& at(size_t idx) {
        if (idx >= size_) throw std::out_of_range("StaticAudioBuffer out of range");
        return data_[idx];
    }
    const float& at(size_t idx) const {
        if (idx >= size_) throw std::out_of_range("StaticAudioBuffer out of range");
        return data_[idx];
    }

    float* begin() noexcept { return data_.data(); }
    float* end() noexcept { return data_.data() + size_; }
    const float* begin() const noexcept { return data_.data(); }
    const float* end() const noexcept { return data_.data() + size_; }

    bool operator==(const StaticAudioBuffer& other) const noexcept {
        if (size_ != other.size_) return false;
        return std::equal(begin(), end(), other.begin());
    }

private:
    std::array<float, MaxSamples> data_;
    size_t size_;
};

// Represents a chunk of raw PCM float audio data with fixed static capacity
struct AudioChunk {
    StaticAudioBuffer<AUDIO_CHUNK_CAPACITY> samples;
    uint64_t timestamp{0};
};

// Thread-safe lock-free ring-buffer for high-throughput asynchronous audio ingestion
class AudioStreamBuffer {
public:
    AudioStreamBuffer(size_t max_chunks = 1024)
        : max_chunks_(max_chunks), head_(0), tail_(0), stopped_(false) {
        if (max_chunks == 0 || (max_chunks & (max_chunks - 1)) != 0) {
            // Power of 2 required for fast modulo mask
            size_t power = 1;
            while(power < max_chunks) power *= 2;
            max_chunks_ = power;
        }
        buffer_.resize(max_chunks_);
        mask_ = max_chunks_ - 1;
    }

    // Push a new audio chunk into the buffer (Producer)
    bool push(const AudioChunk& chunk) {
        if (stopped_.load(std::memory_order_relaxed)) return false;
        
        size_t current_tail = tail_.load(std::memory_order_relaxed);
        size_t next_tail = (current_tail + 1) & mask_;
        
        size_t current_head = head_.load(std::memory_order_acquire);
        
        if (next_tail == current_head) {
            // Buffer full: Acoustic frame drop!
            // Try to advance the head pointer to overwrite the oldest unread chunk.
            // If the consumer pops concurrently, the CAS will fail, meaning space opened up anyway.
            size_t next_head = (current_head + 1) & mask_;
            if (head_.compare_exchange_strong(current_head, next_head, std::memory_order_release, std::memory_order_relaxed)) {
                // Count only real evictions; a failed CAS means the consumer made room.
                overwritten_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        
        buffer_[current_tail] = chunk;
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    // Pop the oldest audio chunk from the buffer (Consumer)
    bool pop(AudioChunk& chunk, bool block = true) {
        // Yield briefly for the common case of a chunk arriving within microseconds,
        // then sleep: a pure yield-spin pins a core for as long as the stream is idle.
        constexpr unsigned kYieldSpins = 64;
        unsigned empty_polls = 0;
        while (true) {
            size_t current_head = head_.load(std::memory_order_acquire);

            if (current_head == tail_.load(std::memory_order_acquire)) {
                // Buffer empty
                if (!block || stopped_.load(std::memory_order_acquire)) return false;
                if (empty_polls < kYieldSpins) {
                    ++empty_polls;
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                continue;
            }
            empty_polls = 0;

            AudioChunk staged = buffer_[current_head];
            size_t next_head = (current_head + 1) & mask_;

            // CAS prevents ABA: if producer advanced head_ (frame drop) between our load and
            // this store, the CAS fails and we retry from the updated position.
            if (head_.compare_exchange_weak(
                    current_head, next_head,
                    std::memory_order_release,
                    std::memory_order_acquire)) {
                chunk = std::move(staged);
                return true;
            }
            // CAS failed — producer advanced head_; retry with new head value
        }
    }


    void stop() {
        stopped_.store(true, std::memory_order_release);
    }

    [[nodiscard]] size_t capacity() const noexcept { return max_chunks_; }
    // Chunks discarded by drop-oldest overflow since construction.
    [[nodiscard]] uint64_t overwritten_chunks() const noexcept {
        return overwritten_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool is_stopped() const noexcept { return stopped_.load(std::memory_order_relaxed); }
    [[nodiscard]] size_t size() const noexcept {
        size_t h = head_.load(std::memory_order_relaxed);
        size_t t = tail_.load(std::memory_order_relaxed);
        return (t >= h) ? (t - h) : (max_chunks_ - (h - t));
    }
    [[nodiscard]] bool empty() const noexcept {
        return head_.load(std::memory_order_relaxed) == tail_.load(std::memory_order_relaxed);
    }

private:
    std::vector<AudioChunk> buffer_;
    size_t max_chunks_;
    size_t mask_;
    
    // Align atomics to cache lines to prevent false sharing between producer/consumer
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
    alignas(64) std::atomic<bool> stopped_;
    std::atomic<uint64_t> overwritten_{0};
};
