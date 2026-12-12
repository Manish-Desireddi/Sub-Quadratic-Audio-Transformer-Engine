/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.  
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX // windows.h min/max macros break std::min/max in Catch2 headers
#endif
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "network_ingest.hpp"
#include "audio_stream.hpp"

#include <ixwebsocket/IXWebSocket.h>
#include <ixwebsocket/IXNetSystem.h>

#include <vector>
#include <chrono>
#include <thread>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <fstream>
#include <cstdio>
#include <memory>
#include <iostream>
#include <sstream>

namespace {

// Helper to poll for conditions with a timeout (avoids flaky sleep calls)
template <typename Predicate>
bool wait_for_condition(Predicate pred, std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < timeout) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

// Global network subsystem initializer for Windows Winsock
struct NetSystemGuard {
    NetSystemGuard() { ix::initNetSystem(); }
    ~NetSystemGuard() { ix::uninitNetSystem(); }
};
static NetSystemGuard s_net_guard;

// Helper to serialize NetworkAudioHeader + payload into a binary string
std::string build_packet(uint32_t stream_id, uint64_t seq_no, uint64_t timestamp_us,
                         uint32_t sample_rate, uint16_t channels, uint16_t format,
                         const void* payload_data, size_t payload_bytes,
                         uint32_t magic = subq::SUBQ_HEADER_MAGIC) {
    subq::NetworkAudioHeader header;
    header.magic = magic;
    header.stream_id = stream_id;
    header.seq_no = seq_no;
    header.timestamp_us = timestamp_us;
    header.sample_rate = sample_rate;
    header.channels = channels;
    header.format = format;
    header.payload_bytes = static_cast<uint32_t>(payload_bytes);

    std::string packet;
    packet.resize(sizeof(subq::NetworkAudioHeader) + payload_bytes);
    std::memcpy(&packet[0], &header, sizeof(subq::NetworkAudioHeader));
    if (payload_bytes > 0 && payload_data != nullptr) {
        std::memcpy(&packet[sizeof(subq::NetworkAudioHeader)], payload_data, payload_bytes);
    }
    return packet;
}

} // anonymous namespace

TEST_CASE("NetworkAudioHeader struct alignment and layout", "[network][header]") {
    REQUIRE(sizeof(subq::NetworkAudioHeader) == 36);
    REQUIRE(subq::SUBQ_HEADER_MAGIC == 0x53554251);
    REQUIRE(subq::SUBQ_HEADER_MAGIC_SWAPPED == 0x51425553);
}

TEST_CASE("Live stream packet ingestion over local WebSocket", "[network][ingest][websocket]") {
    const uint16_t test_port = 18081;
    subq::NetworkStreamConfig config;
    config.host = "127.0.0.1";
    config.port = test_port;
    config.endpoint = "/audio";
    config.sample_rate = 24000;
    config.channels = 1;
    config.chunk_size = 512;

    AudioStreamBuffer ring_buffer(64);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver != nullptr);

    REQUIRE(receiver->start(config, ring_buffer));
    REQUIRE(receiver->is_active());

    // Setup client
    ix::WebSocket client;
    std::string url = "ws://127.0.0.1:" + std::to_string(test_port) + "/audio";
    client.setUrl(url);

    std::atomic<bool> connected{false};
    client.setOnMessageCallback([&connected](const ix::WebSocketMessagePtr& msg) {
        if (msg->type == ix::WebSocketMessageType::Open) {
            connected.store(true);
        }
    });

    client.start();
    REQUIRE(wait_for_condition([&] { return connected.load(); }));

    // Send 10 packets of Float32 audio
    const size_t num_packets = 10;
    const size_t samples_per_packet = 512;
    std::vector<float> sample_data(samples_per_packet);
    for (size_t i = 0; i < samples_per_packet; ++i) {
        sample_data[i] = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
    }

    for (size_t i = 0; i < num_packets; ++i) {
        std::string pkt = build_packet(
            /*stream_id=*/1,
            /*seq_no=*/i,
            /*timestamp_us=*/1000000 + i * 21333,
            /*sample_rate=*/24000,
            /*channels=*/1,
            /*format=*/0, // Float32
            sample_data.data(),
            sample_data.size() * sizeof(float)
        );
        client.sendBinary(pkt);
    }

    // Wait for all 10 packets to be received
    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= num_packets; }));

    // Pop and verify chunks
    for (size_t i = 0; i < num_packets; ++i) {
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, /*block=*/false));
        REQUIRE(chunk.timestamp == 1000000 + i * 21333);
        REQUIRE(chunk.samples.size() == samples_per_packet);
        for (size_t s = 0; s < samples_per_packet; ++s) {
            REQUIRE_THAT(chunk.samples[s], Catch::Matchers::WithinAbs(sample_data[s], 1e-5f));
        }
    }

    REQUIRE(receiver->get_packets_received() == num_packets);
    REQUIRE(receiver->get_dropped_packets() == 0);
    REQUIRE(receiver->get_bytes_received() == num_packets * (sizeof(subq::NetworkAudioHeader) + samples_per_packet * sizeof(float)));

    client.stop();
    receiver->stop();
    REQUIRE_FALSE(receiver->is_active());
}

TEST_CASE("Timestamp continuity and sequence ordering", "[network][ordering][sequence]") {
    const uint16_t test_port = 18082;
    subq::NetworkStreamConfig config;
    config.host = "127.0.0.1";
    config.port = test_port;
    config.endpoint = "/audio";

    AudioStreamBuffer ring_buffer(256);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring_buffer));

    ix::WebSocket client;
    client.setUrl("ws://127.0.0.1:" + std::to_string(test_port) + "/audio");
    std::atomic<bool> connected{false};
    client.setOnMessageCallback([&connected](const ix::WebSocketMessagePtr& msg) {
        if (msg->type == ix::WebSocketMessageType::Open) connected.store(true);
    });
    client.start();
    REQUIRE(wait_for_condition([&] { return connected.load(); }));

    const size_t packet_count = 50;
    const uint64_t base_ts = 5000000;
    const uint64_t interval_us = 10000;
    std::vector<float> dummy_samples(128, 0.123f);

    for (size_t i = 0; i < packet_count; ++i) {
        std::string pkt = build_packet(
            1, i, base_ts + i * interval_us, 24000, 1, 0,
            dummy_samples.data(), dummy_samples.size() * sizeof(float)
        );
        client.sendBinary(pkt);
    }

    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= packet_count; }));

    uint64_t last_ts = 0;
    for (size_t i = 0; i < packet_count; ++i) {
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, /*block=*/false));
        REQUIRE(chunk.timestamp == base_ts + i * interval_us);
        if (i > 0) {
            REQUIRE(chunk.timestamp > last_ts);
            REQUIRE(chunk.timestamp - last_ts == interval_us);
        }
        last_ts = chunk.timestamp;
    }

    client.stop();
    receiver->stop();
}

TEST_CASE("Format decoding: Float32 and Int16 Mono/Stereo", "[network][decoding][formats]") {
    const uint16_t test_port = 18083;
    subq::NetworkStreamConfig config;
    config.host = "127.0.0.1";
    config.port = test_port;
    config.raw_pcm_fallback = true; // exercised by the raw PCM section below

    AudioStreamBuffer ring_buffer(64);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring_buffer));

    ix::WebSocket client;
    client.setUrl("ws://127.0.0.1:" + std::to_string(test_port) + "/audio");
    std::atomic<bool> connected{false};
    client.setOnMessageCallback([&connected](const ix::WebSocketMessagePtr& msg) {
        if (msg->type == ix::WebSocketMessageType::Open) connected.store(true);
    });
    client.start();
    REQUIRE(wait_for_condition([&] { return connected.load(); }));

    SECTION("Float32 Stereo Downmix to Mono") {
        // Interleaved Stereo: [L0, R0, L1, R1]
        std::vector<float> stereo_samples = {0.2f, 0.6f, -0.4f, 0.8f};
        std::string pkt = build_packet(1, 0, 100, 24000, /*channels=*/2, /*format=Float32*/0,
                                       stereo_samples.data(), stereo_samples.size() * sizeof(float));
        client.sendBinary(pkt);

        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= 1; }));
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, false));
        REQUIRE(chunk.samples.size() == 2);
        REQUIRE_THAT(chunk.samples[0], Catch::Matchers::WithinAbs(0.4f, 1e-5f)); // (0.2 + 0.6) / 2
        REQUIRE_THAT(chunk.samples[1], Catch::Matchers::WithinAbs(0.2f, 1e-5f)); // (-0.4 + 0.8) / 2
    }

    SECTION("Int16 Mono Normalized Conversion") {
        // Int16 samples: 0, 16384 (0.5), -32768 (-1.0), 32767 (~0.99997)
        std::vector<int16_t> pcm16 = {0, 16384, -32768, 32767};
        std::string pkt = build_packet(1, 1, 200, 24000, /*channels=*/1, /*format=Int16*/1,
                                       pcm16.data(), pcm16.size() * sizeof(int16_t));
        client.sendBinary(pkt);

        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= 1; }));
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, false));
        REQUIRE(chunk.samples.size() == 4);
        REQUIRE_THAT(chunk.samples[0], Catch::Matchers::WithinAbs(0.0f, 1e-4f));
        REQUIRE_THAT(chunk.samples[1], Catch::Matchers::WithinAbs(0.5f, 1e-4f));
        REQUIRE_THAT(chunk.samples[2], Catch::Matchers::WithinAbs(-1.0f, 1e-4f));
        REQUIRE_THAT(chunk.samples[3], Catch::Matchers::WithinAbs(0.999969f, 1e-4f));
    }

    SECTION("Int16 Stereo Normalized Downmix") {
        // Stereo pairs: (16384, 32767), (-32768, 0)
        std::vector<int16_t> pcm16_stereo = {16384, 32767, -32768, 0};
        std::string pkt = build_packet(1, 2, 300, 24000, /*channels=*/2, /*format=Int16*/1,
                                       pcm16_stereo.data(), pcm16_stereo.size() * sizeof(int16_t));
        client.sendBinary(pkt);

        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= 1; }));
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, false));
        REQUIRE(chunk.samples.size() == 2);
        REQUIRE_THAT(chunk.samples[0], Catch::Matchers::WithinAbs(0.74998f, 1e-4f)); // (0.5 + 1.0)/2
        REQUIRE_THAT(chunk.samples[1], Catch::Matchers::WithinAbs(-0.5f, 1e-4f));    // (-1.0 + 0.0)/2
    }

    SECTION("Raw PCM Fallback Ingestion") {
        std::vector<float> raw_floats = {0.1f, 0.2f, 0.3f, 0.4f};
        std::string raw_pkt(reinterpret_cast<const char*>(raw_floats.data()), raw_floats.size() * sizeof(float));
        client.sendBinary(raw_pkt);

        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= 1; }));
        AudioChunk chunk;
        REQUIRE(ring_buffer.pop(chunk, false));
        REQUIRE(chunk.samples.size() == 4);
        REQUIRE_THAT(chunk.samples[0], Catch::Matchers::WithinAbs(0.1f, 1e-5f));
        REQUIRE_THAT(chunk.samples[3], Catch::Matchers::WithinAbs(0.4f, 1e-5f));
    }

    SECTION("Corrupt / Malformed Packet Rejection") {
        // Byte-swapped SUBQ magic: a recognised foreign header is rejected even when the raw
        // PCM fallback is on (any other unknown prefix is, by definition, raw PCM there).
        std::vector<float> data = {1.0f, 2.0f};
        std::string bad_pkt = build_packet(1, 99, 999, 24000, 1, 0,
                                           data.data(), data.size() * sizeof(float),
                                           /*magic=*/subq::SUBQ_HEADER_MAGIC_SWAPPED);
        client.sendBinary(bad_pkt);

        // Truncated packet
        std::string trunc_pkt = bad_pkt.substr(0, 16);
        client.sendBinary(trunc_pkt);

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        AudioChunk chunk;
        REQUIRE_FALSE(ring_buffer.pop(chunk, /*block=*/false));
        REQUIRE(receiver->get_dropped_packets() >= 1);
    }

    client.stop();
    receiver->stop();
}

TEST_CASE("Backpressure: Atomic CAS drop-oldest frame policy", "[network][backpressure][lockfree]") {
    const uint16_t test_port = 18084;
    subq::NetworkStreamConfig config;
    config.host = "127.0.0.1";
    config.port = test_port;

    // Small ring buffer of size 8
    AudioStreamBuffer small_buffer(8);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, small_buffer));

    ix::WebSocket client;
    client.setUrl("ws://127.0.0.1:" + std::to_string(test_port) + "/audio");
    std::atomic<bool> connected{false};
    client.setOnMessageCallback([&connected](const ix::WebSocketMessagePtr& msg) {
        if (msg->type == ix::WebSocketMessageType::Open) connected.store(true);
    });
    client.start();
    REQUIRE(wait_for_condition([&] { return connected.load(); }));

    // Burst 50 packets without popping to force buffer overwrite
    const size_t burst_count = 50;
    std::vector<float> sample = {0.42f};
    for (size_t i = 0; i < burst_count; ++i) {
        std::string pkt = build_packet(1, i, 1000 + i, 24000, 1, 0, sample.data(), sizeof(float));
        client.sendBinary(pkt);
    }

    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() >= burst_count; }));

    // Pop all remaining chunks
    std::vector<AudioChunk> popped;
    AudioChunk chunk;
    while (small_buffer.pop(chunk, /*block=*/false)) {
        popped.push_back(chunk);
    }

    // Buffer capacity is 8, so we should have at most 8 newest chunks
    REQUIRE(popped.size() <= 8);
    REQUIRE(popped.size() > 0);

    // Oldest popped chunk must have a timestamp from the latter half of the burst
    REQUIRE(popped.front().timestamp >= 1000 + (burst_count - 8));
    REQUIRE(popped.back().timestamp == 1000 + burst_count - 1);

    client.stop();
    receiver->stop();
}

TEST_CASE("Clean start/stop lifecycle and zero resource leaks", "[network][lifecycle][raii]") {
    const uint16_t test_port = 18085;
    subq::NetworkStreamConfig config;
    config.host = "127.0.0.1";
    config.port = test_port;

    AudioStreamBuffer ring_buffer(32);

    SECTION("Rapid Start/Stop Cycling on Same Port") {
        auto receiver = subq::create_websocket_receiver();
        for (int iter = 0; iter < 5; ++iter) {
            REQUIRE(receiver->start(config, ring_buffer));
            REQUIRE(receiver->is_active());
            receiver->stop();
            REQUIRE_FALSE(receiver->is_active());
        }
    }

    SECTION("Consumer Unblocking on Buffer Stop") {
        std::atomic<bool> consumer_exited{false};
        std::thread consumer([&] {
            AudioChunk chunk;
            bool res = ring_buffer.pop(chunk, /*block=*/true);
            consumer_exited.store(!res);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ring_buffer.stop();

        REQUIRE(wait_for_condition([&] { return consumer_exited.load(); }));
        consumer.join();
    }

    SECTION("RAII Destructor Safe Teardown") {
        {
            auto receiver = subq::create_websocket_receiver();
            REQUIRE(receiver->start(config, ring_buffer));
            REQUIRE(receiver->is_active());
            // Exiting block destroys receiver without explicit stop()
        }
        // Port must be immediately re-bindable
        auto receiver2 = subq::create_websocket_receiver();
        REQUIRE(receiver2->start(config, ring_buffer));
        REQUIRE(receiver2->is_active());
        receiver2->stop();
    }
}

TEST_CASE("AudioStreamBuffer high-concurrency producer-consumer stress test", "[audio_stream][stress][concurrency]") {
    const size_t buffer_size = 128;
    AudioStreamBuffer ring_buffer(buffer_size);

    const size_t total_chunks = 50000;
    const size_t samples_per_chunk = 64;

    std::atomic<bool> producer_done{false};
    std::atomic<size_t> chunks_popped{0};
    std::atomic<uint64_t> last_popped_timestamp{0};
    std::atomic<bool> monotonic_timestamps{true};
    std::atomic<bool> samples_valid{true};

    // Consumer thread
    std::thread consumer([&] {
        while (true) {
            AudioChunk chunk;
            bool popped = ring_buffer.pop(chunk, /*block=*/false);
            if (!popped) {
                if (producer_done.load(std::memory_order_relaxed)) {
                    // Try one last time to avoid race condition
                    if (!ring_buffer.pop(chunk, /*block=*/false)) {
                        break;
                    }
                } else {
                    std::this_thread::yield();
                    continue;
                }
            }
            {
                size_t count = chunks_popped.fetch_add(1, std::memory_order_relaxed);
                if (count > 0) {
                    uint64_t prev = last_popped_timestamp.load(std::memory_order_relaxed);
                    if (chunk.timestamp <= prev) {
                        monotonic_timestamps.store(false, std::memory_order_relaxed);
                    }
                }
                last_popped_timestamp.store(chunk.timestamp, std::memory_order_relaxed);

                // Verify sample validity (no torn writes or NaN/Inf)
                if (chunk.samples.size() != samples_per_chunk) {
                    samples_valid.store(false, std::memory_order_relaxed);
                } else {
                    for (float s : chunk.samples) {
                        if (std::isnan(s) || std::isinf(s)) {
                            samples_valid.store(false, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    });

    // Producer thread
    std::thread producer([&] {
        std::vector<float> base_samples(samples_per_chunk, 0.5f);
        for (size_t i = 0; i < total_chunks; ++i) {
            AudioChunk chunk;
            chunk.timestamp = 1000 + i;
            chunk.samples = base_samples;
            chunk.samples[0] = static_cast<float>(i); // mark with sequence
            
            while (!ring_buffer.push(chunk)) {
                std::this_thread::yield();
            }
            if (i % 1000 == 0) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    producer.join();
    consumer.join();

    // Drain remaining chunks if any
    AudioChunk remaining;
    while (ring_buffer.pop(remaining, false)) {
        chunks_popped.fetch_add(1, std::memory_order_relaxed);
        if (remaining.timestamp <= last_popped_timestamp.load(std::memory_order_relaxed)) {
            monotonic_timestamps.store(false, std::memory_order_relaxed);
        }
        last_popped_timestamp.store(remaining.timestamp, std::memory_order_relaxed);
    }

    ring_buffer.stop();

    REQUIRE(chunks_popped.load() > 0);
    REQUIRE(chunks_popped.load() <= total_chunks);
    REQUIRE(monotonic_timestamps.load());
    REQUIRE(samples_valid.load());
}

TEST_CASE("AudioStreamBuffer atomic CAS drop-oldest overrun stress test", "[audio_stream][stress][overrun]") {
    const size_t small_capacity = 32;
    AudioStreamBuffer ring_buffer(small_capacity);

    const size_t flood_count = 10000;
    std::vector<float> dummy_data(32, 0.1234f);

    // Push 10,000 items in a tight loop with NO consumer reading to stress CAS drop-oldest loop
    for (size_t i = 0; i < flood_count; ++i) {
        AudioChunk chunk;
        chunk.timestamp = 50000 + i;
        chunk.samples = dummy_data;
        REQUIRE(ring_buffer.push(chunk));
    }

    // Now pop all remaining elements in the buffer
    std::vector<AudioChunk> retained;
    AudioChunk chunk;
    while (ring_buffer.pop(chunk, /*block=*/false)) {
        retained.push_back(chunk);
    }

    // Must have retained at most small_capacity elements
    REQUIRE(retained.size() <= small_capacity);
    REQUIRE(retained.size() > 0);

    // Verify retained chunks are strictly the most recent ones
    uint64_t expected_min_ts = 50000 + (flood_count - small_capacity);
    REQUIRE(retained.front().timestamp >= expected_min_ts);
    REQUIRE(retained.back().timestamp == 50000 + flood_count - 1);

    // Verify strict monotonic ordering of retained elements
    for (size_t i = 1; i < retained.size(); ++i) {
        REQUIRE(retained[i].timestamp > retained[i - 1].timestamp);
        REQUIRE(retained[i].samples.size() == 32);
        REQUIRE_THAT(retained[i].samples[0], Catch::Matchers::WithinAbs(0.1234f, 1e-5f));
    }
}


TEST_CASE("Default listener config is loopback only", "[network][security]") {
    subq::NetworkStreamConfig config;
    REQUIRE(config.host == "127.0.0.1");
    REQUIRE(config.max_connections > 0);
    REQUIRE(config.auth_token.empty());
    REQUIRE_FALSE(config.raw_pcm_fallback);
    REQUIRE(config.idle_timeout_ms == 30000);
}

TEST_CASE("TLS requested without usable cert/key fails closed", "[network][security][tls]") {
    AudioStreamBuffer ring_buffer(8);

    SECTION("missing cert and key") {
        subq::NetworkStreamConfig config;
        config.port = 18082;
        config.enable_ssl = true;
        auto receiver = subq::create_websocket_receiver();
        REQUIRE_FALSE(receiver->start(config, ring_buffer));
        REQUIRE_FALSE(receiver->is_active());
    }

    SECTION("cert without key") {
        subq::NetworkStreamConfig config;
        config.port = 18083;
        config.enable_ssl = true;
        config.ssl_cert_path = "server.crt";
        auto receiver = subq::create_websocket_receiver();
        REQUIRE_FALSE(receiver->start(config, ring_buffer));
        REQUIRE_FALSE(receiver->is_active());
    }
}

TEST_CASE("Shared-token auth gates packet ingestion", "[network][security][auth]") {
    const uint16_t test_port = 18084;
    subq::NetworkStreamConfig config;
    config.port = test_port;
    config.auth_token = "s3cret-test-token";

    AudioStreamBuffer ring_buffer(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring_buffer));

    const std::string url = "ws://127.0.0.1:" + std::to_string(test_port) + "/audio";
    std::vector<float> samples(64, 0.25f);
    const std::string pkt = build_packet(1, 0, 0, 24000, 1,
                                         static_cast<uint16_t>(subq::AudioPayloadFormat::Float32),
                                         samples.data(), samples.size() * sizeof(float));

    auto run_client = [&](const std::string& auth_header) {
        ix::WebSocket client;
        client.setUrl(url);
        if (!auth_header.empty()) {
            client.setExtraHeaders({{"Authorization", auth_header}});
        }
        std::atomic<bool> open{false};
        client.setOnMessageCallback([&open](const ix::WebSocketMessagePtr& msg) {
            if (msg->type == ix::WebSocketMessageType::Open) open.store(true);
        });
        client.start();
        if (wait_for_condition([&] { return open.load(); }, std::chrono::milliseconds(1000))) {
            client.sendBinary(pkt);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        client.stop();
    };

    SECTION("no credentials is rejected") {
        run_client("");
        REQUIRE(receiver->get_packets_received() == 0);
    }

    SECTION("wrong token is rejected") {
        run_client("Bearer wrong");
        REQUIRE(receiver->get_packets_received() == 0);
    }

    SECTION("correct token is accepted") {
        run_client("Bearer s3cret-test-token");
        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 1; }));
    }

    receiver->stop();
}

TEST_CASE("Connection cap rejects clients beyond max_connections", "[network][security][limits]") {
    const uint16_t test_port = 18085;
    subq::NetworkStreamConfig config;
    config.port = test_port;
    config.max_connections = 1;

    AudioStreamBuffer ring_buffer(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring_buffer));

    const std::string url = "ws://127.0.0.1:" + std::to_string(test_port) + "/audio";
    auto make_client = [&](std::atomic<bool>& open) {
        auto client = std::make_unique<ix::WebSocket>();
        client->setUrl(url);
        client->disableAutomaticReconnection();
        client->setOnMessageCallback([&open](const ix::WebSocketMessagePtr& msg) {
            if (msg->type == ix::WebSocketMessageType::Open) open.store(true);
        });
        client->start();
        return client;
    };

    std::atomic<bool> first_open{false};
    std::atomic<bool> second_open{false};
    auto first = make_client(first_open);
    REQUIRE(wait_for_condition([&] { return first_open.load(); }));

    auto second = make_client(second_open);
    REQUIRE_FALSE(wait_for_condition([&] { return second_open.load(); },
                                     std::chrono::milliseconds(700)));

    second->stop();
    first->stop();
    receiver->stop();
}

namespace {

// Opens a client and blocks until the server completes the handshake.
struct TestClient {
    ix::WebSocket ws;
    std::atomic<bool> open{false};
    explicit TestClient(uint16_t port) {
        ws.setUrl("ws://127.0.0.1:" + std::to_string(port) + "/audio");
        ws.disableAutomaticReconnection();
        ws.setOnMessageCallback([this](const ix::WebSocketMessagePtr& msg) {
            if (msg->type == ix::WebSocketMessageType::Open) open.store(true);
            if (msg->type == ix::WebSocketMessageType::Close) closed.store(true);
        });
        ws.start();
    }
    std::atomic<bool> closed{false};
    bool ready() { return wait_for_condition([this] { return open.load(); }); }
    ~TestClient() { ws.stop(); }
};

std::string float_packet(uint32_t stream_id, uint64_t seq, uint32_t rate,
                         const std::vector<float>& samples, uint32_t magic = subq::SUBQ_HEADER_MAGIC) {
    return build_packet(stream_id, seq, seq, rate, 1, 0, samples.data(),
                        samples.size() * sizeof(float), magic);
}

} // namespace

TEST_CASE("Oversized payload is split into chunks without loss", "[network][stream]") {
    const uint16_t port = 18086;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    const size_t total = 40000; // > AUDIO_CHUNK_CAPACITY (16384)
    std::vector<float> ramp(total);
    for (size_t i = 0; i < total; ++i) ramp[i] = static_cast<float>(i);

    TestClient client(port);
    REQUIRE(client.ready());
    client.ws.sendBinary(float_packet(1, 0, 24000, ramp));
    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 1; }));

    size_t seen = 0;
    AudioChunk chunk;
    while (ring.pop(chunk, /*block=*/false)) {
        for (size_t i = 0; i < chunk.samples.size(); ++i, ++seen) {
            REQUIRE(chunk.samples[i] == static_cast<float>(seen));
        }
    }
    REQUIRE(seen == total);
    receiver->stop();
}

TEST_CASE("Byte-swapped magic is rejected, not decoded", "[network][stream]") {
    const uint16_t port = 18087;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    std::vector<float> samples(32, 0.5f);
    TestClient client(port);
    REQUIRE(client.ready());
    client.ws.sendBinary(float_packet(1, 0, 24000, samples, subq::SUBQ_HEADER_MAGIC_SWAPPED));

    REQUIRE(wait_for_condition([&] { return receiver->get_stats().malformed_packets >= 1; }));
    AudioChunk chunk;
    REQUIRE_FALSE(ring.pop(chunk, /*block=*/false));
    REQUIRE(receiver->get_packets_received() == 0);
    receiver->stop();
}

TEST_CASE("Sample-rate mismatch is rejected", "[network][stream]") {
    const uint16_t port = 18088;
    subq::NetworkStreamConfig config;
    config.port = port;
    config.sample_rate = 24000;
    AudioStreamBuffer ring(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    std::vector<float> samples(32, 0.5f);
    TestClient client(port);
    REQUIRE(client.ready());
    client.ws.sendBinary(float_packet(1, 0, 48000, samples));

    REQUIRE(wait_for_condition([&] { return receiver->get_stats().malformed_packets >= 1; }));
    AudioChunk chunk;
    REQUIRE_FALSE(ring.pop(chunk, /*block=*/false));
    receiver->stop();
}

TEST_CASE("Sequence tracking is per stream and monotonic", "[network][stream]") {
    const uint16_t port = 18089;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(64);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    std::vector<float> samples(8, 0.1f);
    TestClient client(port);
    REQUIRE(client.ready());

    SECTION("interleaved streams do not look like reordering") {
        for (uint64_t seq = 0; seq < 3; ++seq) {
            client.ws.sendBinary(float_packet(1, seq, 24000, samples));
            client.ws.sendBinary(float_packet(2, seq, 24000, samples));
        }
        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 6; }));
        auto stats = receiver->get_stats();
        REQUIRE(stats.dropped_packets == 0);
        REQUIRE(stats.out_of_order_packets == 0);
    }

    SECTION("a late packet does not rewind the baseline") {
        for (uint64_t seq : {0, 5, 3, 6}) {
            client.ws.sendBinary(float_packet(1, seq, 24000, samples));
        }
        REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 4; }));
        auto stats = receiver->get_stats();
        REQUIRE(stats.out_of_order_packets == 1);
        REQUIRE(stats.dropped_packets == 4); // only the 0 -> 5 gap
    }
    receiver->stop();
}

TEST_CASE("Concurrent clients push every packet exactly once", "[network][stream][concurrency]") {
    const uint16_t port = 18090;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(2048);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    constexpr size_t kClients = 4;
    constexpr size_t kPerClient = 200;
    std::vector<float> samples(16, 0.2f);

    std::vector<std::unique_ptr<TestClient>> clients;
    for (size_t c = 0; c < kClients; ++c) clients.push_back(std::make_unique<TestClient>(port));
    for (auto& c : clients) REQUIRE(c->ready());

    std::vector<std::thread> senders;
    for (size_t c = 0; c < kClients; ++c) {
        senders.emplace_back([&, c] {
            for (uint64_t seq = 0; seq < kPerClient; ++seq) {
                clients[c]->ws.sendBinary(float_packet(static_cast<uint32_t>(c + 1), seq, 24000, samples));
            }
        });
    }
    for (auto& t : senders) t.join();

    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == kClients * kPerClient; },
                               std::chrono::milliseconds(10000)));
    size_t popped = 0;
    AudioChunk chunk;
    while (ring.pop(chunk, /*block=*/false)) ++popped;
    REQUIRE(popped == kClients * kPerClient);
    receiver->stop();
}

TEST_CASE("Listen URL populates receiver config", "[network][cli]") {
    std::string error;

    SECTION("plain ws with host, port and path") {
        subq::NetworkStreamConfig cfg;
        REQUIRE(subq::apply_listen_url("ws://127.0.0.1:9000/stream", cfg, error));
        REQUIRE(cfg.host == "127.0.0.1");
        REQUIRE(cfg.port == 9000);
        REQUIRE(cfg.endpoint == "/stream");
        REQUIRE_FALSE(cfg.enable_ssl);
    }
    SECTION("wss enables TLS and keeps default endpoint without a path") {
        subq::NetworkStreamConfig cfg;
        REQUIRE(subq::apply_listen_url("wss://0.0.0.0:9443", cfg, error));
        REQUIRE(cfg.host == "0.0.0.0");
        REQUIRE(cfg.port == 9443);
        REQUIRE(cfg.endpoint == "/audio");
        REQUIRE(cfg.enable_ssl);
    }
    SECTION("missing port keeps the default port") {
        subq::NetworkStreamConfig cfg;
        REQUIRE(subq::apply_listen_url("ws://localhost/audio", cfg, error));
        REQUIRE(cfg.host == "localhost");
        REQUIRE(cfg.port == 8080);
    }
}

TEST_CASE("Invalid listen URLs are rejected and leave config untouched", "[network][cli]") {
    const std::vector<std::string> bad = {
        "", "http://127.0.0.1:8080", "127.0.0.1:8080", "ws://", "ws:///audio",
        "ws://host:0", "ws://host:65536", "ws://host:abc", "ws://host:",
        "ws://[::1]:8080", "ws://::1", "ws://user@host:8080",
    };
    for (const auto& url : bad) {
        INFO("url: " << url);
        subq::NetworkStreamConfig cfg;
        std::string error;
        REQUIRE_FALSE(subq::apply_listen_url(url, cfg, error));
        REQUIRE_FALSE(error.empty());
        REQUIRE(cfg.host == "127.0.0.1");
        REQUIRE(cfg.port == 8080);
        REQUIRE_FALSE(cfg.enable_ssl);
    }
}

TEST_CASE("Stream-table exhaustion does not reject valid audio", "[network][stream][security]") {
    const uint16_t port = 18091;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(2048);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    std::vector<float> samples(4, 0.3f);
    TestClient client(port);
    REQUIRE(client.ready());

    // More distinct stream ids than the receiver tracks for sequence accounting.
    const size_t streams = 1100;
    for (size_t id = 1; id <= streams; ++id) {
        client.ws.sendBinary(float_packet(static_cast<uint32_t>(id), 0, 24000, samples));
    }
    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == streams; },
                               std::chrono::milliseconds(10000)));
    REQUIRE(receiver->get_stats().malformed_packets == 0);
    receiver->stop();
}

TEST_CASE("Raw PCM frames are rejected unless explicitly enabled", "[network][security]") {
    const uint16_t port = 18092;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    TestClient client(port);
    REQUIRE(client.ready());
    std::vector<float> raw = {0.1f, 0.2f, 0.3f, 0.4f};
    client.ws.sendBinary(std::string(reinterpret_cast<const char*>(raw.data()),
                                     raw.size() * sizeof(float)));

    REQUIRE(wait_for_condition([&] { return receiver->get_stats().malformed_packets >= 1; }));
    AudioChunk chunk;
    REQUIRE_FALSE(ring.pop(chunk, /*block=*/false));
    receiver->stop();
}

TEST_CASE("Idle clients are disconnected", "[network][security][limits]") {
    const uint16_t port = 18093;
    subq::NetworkStreamConfig config;
    config.port = port;
    config.idle_timeout_ms = 300;
    AudioStreamBuffer ring(16);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE(receiver->start(config, ring));

    SECTION("silent client is closed") {
        TestClient client(port);
        REQUIRE(client.ready());
        REQUIRE(wait_for_condition([&] { return client.closed.load(); },
                                   std::chrono::milliseconds(3000)));
    }

    SECTION("active client stays connected") {
        TestClient client(port);
        REQUIRE(client.ready());
        std::vector<float> samples(8, 0.1f);
        for (uint64_t seq = 0; seq < 15; ++seq) {
            client.ws.sendBinary(float_packet(1, seq, 24000, samples));
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        REQUIRE_FALSE(client.closed.load());
        REQUIRE(receiver->get_packets_received() == 15);
    }

    SECTION("idle_timeout_ms = 0 disables the check") {
        receiver->stop();
        config.port = 18094;
        config.idle_timeout_ms = 0;
        REQUIRE(receiver->start(config, ring));
        TestClient client(18094);
        REQUIRE(client.ready());
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        REQUIRE_FALSE(client.closed.load());
    }
    receiver->stop();
}

TEST_CASE("Frame decoder runs the wire path without a socket", "[network][decoder]") {
    subq::NetworkStreamConfig config;
    config.sample_rate = 24000;
    AudioStreamBuffer ring(16);
    auto decoder = subq::create_frame_decoder(config, ring);
    REQUIRE(decoder != nullptr);

    SECTION("valid frame is decoded") {
        std::vector<float> samples = {0.25f, -0.5f, 0.75f};
        const std::string pkt = float_packet(1, 0, 24000, samples);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(pkt.data()), pkt.size());
        AudioChunk chunk;
        REQUIRE(ring.pop(chunk, /*block=*/false));
        REQUIRE(chunk.samples.size() == 3);
        REQUIRE(chunk.samples[1] == -0.5f);
        REQUIRE(decoder->get_packets_received() == 1);
    }

    SECTION("malformed frames are counted, never pushed") {
        const uint8_t junk[] = {0x51, 0x55, 0x42, 0x53, 0x01, 0x02};
        decoder->ingest_frame(junk, sizeof(junk));
        decoder->ingest_frame(nullptr, 0);
        AudioChunk chunk;
        REQUIRE_FALSE(ring.pop(chunk, /*block=*/false));
        REQUIRE(decoder->get_stats().malformed_packets == 1);
    }
}

#ifndef IXWEBSOCKET_USE_TLS
TEST_CASE("TLS listener refuses to start when TLS is compiled out", "[network][security][tls]") {
    const std::string cert = "tls_stub.crt";
    const std::string key = "tls_stub.key";
    std::ofstream(cert) << "not a real certificate";
    std::ofstream(key) << "not a real key";

    subq::NetworkStreamConfig config;
    config.port = 18099;
    config.enable_ssl = true;
    config.ssl_cert_path = cert;
    config.ssl_key_path = key;

    AudioStreamBuffer ring(8);
    auto receiver = subq::create_websocket_receiver();
    REQUIRE_FALSE(receiver->start(config, ring));
    REQUIRE_FALSE(receiver->is_active());

    std::remove(cert.c_str());
    std::remove(key.c_str());
}
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <ctime>
#endif

namespace {

// Process CPU time (user + kernel) in milliseconds; wall time would hide a spin.
double process_cpu_ms() {
#ifdef _WIN32
    FILETIME create, exit_time, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &create, &exit_time, &kernel, &user);
    auto to_ms = [](const FILETIME& ft) {
        ULARGE_INTEGER v;
        v.LowPart = ft.dwLowDateTime;
        v.HighPart = ft.dwHighDateTime;
        return static_cast<double>(v.QuadPart) / 10000.0; // 100 ns units
    };
    return to_ms(kernel) + to_ms(user);
#else
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

} // namespace

TEST_CASE("Blocking pop on an empty ring does not burn a core", "[stream][cpu]") {
    AudioStreamBuffer ring(8);
    std::atomic<bool> popped{false};
    AudioChunk received;

    const double cpu_before = process_cpu_ms();
    std::thread consumer([&] { popped.store(ring.pop(received, /*block=*/true)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    const double cpu_used = process_cpu_ms() - cpu_before;

    // A yield-spin consumes roughly the full 400 ms of one core.
    REQUIRE(cpu_used < 150.0);

    AudioChunk chunk;
    chunk.samples.resize(4, 0.5f);
    chunk.timestamp = 42;
    const auto pushed_at = std::chrono::steady_clock::now();
    ring.push(chunk);
    consumer.join();
    const auto latency = std::chrono::steady_clock::now() - pushed_at;

    REQUIRE(popped.load());
    REQUIRE(received.timestamp == 42);
    REQUIRE(latency < std::chrono::milliseconds(50)); // backoff must stay responsive
}

TEST_CASE("Failed bind leaves the receiver restartable", "[network][lifecycle]") {
    const uint16_t port = 18100;
    AudioStreamBuffer ring(8);
    auto receiver = subq::create_websocket_receiver();

    // 203.0.113.0/24 is reserved for documentation, so no local interface owns it and
    // bind fails on every platform. (A duplicate-port bind is not usable here: Windows
    // lets SO_REUSEADDR listeners share a port.)
    subq::NetworkStreamConfig unbindable;
    unbindable.host = "203.0.113.1";
    unbindable.port = port;
    REQUIRE_FALSE(receiver->start(unbindable, ring));
    REQUIRE_FALSE(receiver->is_active());

    subq::NetworkStreamConfig config;
    config.port = port;
    REQUIRE(receiver->start(config, ring));
    REQUIRE(receiver->is_active());

    std::vector<float> samples(8, 0.1f);
    TestClient client(port);
    REQUIRE(client.ready());
    client.ws.sendBinary(float_packet(1, 0, 24000, samples));
    REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 1; }));
    receiver->stop();
}

TEST_CASE("A second listener cannot share a bound port", "[network][security][lifecycle]") {
    const uint16_t port = 18101;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring_a(8), ring_b(8);

    auto first = subq::create_websocket_receiver();
    REQUIRE(first->start(config, ring_a));

    // Windows treats SO_REUSEADDR as permission to share a live port, which would let
    // another local process intercept the stream; the bind must be exclusive.
    auto second = subq::create_websocket_receiver();
    REQUIRE_FALSE(second->start(config, ring_b));
    REQUIRE_FALSE(second->is_active());
    first->stop();
}

TEST_CASE("Port is reusable immediately after stop with a client connected", "[network][lifecycle]") {
    const uint16_t port = 18102;
    subq::NetworkStreamConfig config;
    config.port = port;
    AudioStreamBuffer ring(8);

    // Exclusive binding must not break quick restarts (connections left in TIME_WAIT).
    for (int round = 0; round < 3; ++round) {
        INFO("round " << round);
        auto receiver = subq::create_websocket_receiver();
        REQUIRE(receiver->start(config, ring));
        {
            TestClient client(port);
            REQUIRE(client.ready());
            std::vector<float> samples(8, 0.1f);
            client.ws.sendBinary(float_packet(1, 0, 24000, samples));
            REQUIRE(wait_for_condition([&] { return receiver->get_packets_received() == 1; }));
        }
        receiver->stop();
    }
}

TEST_CASE("A huge sequence jump cannot poison the drop counter", "[network][stream]") {
    subq::NetworkStreamConfig config;
    AudioStreamBuffer ring(16);
    auto decoder = subq::create_frame_decoder(config, ring);

    std::vector<float> samples(4, 0.1f);
    for (uint64_t seq : {uint64_t{0}, UINT64_MAX - 1}) {
        const std::string pkt = float_packet(1, seq, 24000, samples);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(pkt.data()), pkt.size());
    }
    REQUIRE(decoder->get_packets_received() == 2);
    REQUIRE(decoder->get_dropped_packets() > 0);
    REQUIRE(decoder->get_dropped_packets() <= 65536);
}

TEST_CASE("Payloads that cannot fit the ring are rejected, not evicted over it", "[network][stream]") {
    subq::NetworkStreamConfig config;
    AudioStreamBuffer ring(4); // holds at most 3 chunks without overwriting itself
    auto decoder = subq::create_frame_decoder(config, ring);

    SECTION("fits: 3 chunks") {
        std::vector<float> samples(3 * AUDIO_CHUNK_CAPACITY, 0.1f);
        const std::string pkt = float_packet(1, 0, 24000, samples);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(pkt.data()), pkt.size());
        REQUIRE(decoder->get_packets_received() == 1);
        REQUIRE(ring.size() == 3);
    }

    SECTION("does not fit: 4 chunks") {
        // A queued chunk must survive an oversized frame.
        std::vector<float> small(8, 0.2f);
        const std::string first = float_packet(1, 0, 24000, small);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(first.data()), first.size());

        std::vector<float> samples(4 * AUDIO_CHUNK_CAPACITY, 0.1f);
        const std::string pkt = float_packet(1, 1, 24000, samples);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(pkt.data()), pkt.size());

        REQUIRE(decoder->get_stats().malformed_packets == 1);
        REQUIRE(ring.size() == 1);
        AudioChunk chunk;
        REQUIRE(ring.pop(chunk, /*block=*/false));
        REQUIRE(chunk.samples.size() == 8);
    }
}

#include <catch2/benchmark/catch_benchmark.hpp>

// Hidden from ctest (leading '.'); run with: test_network_ingest "[bench]"
TEST_CASE("Ring push/pop cost for a typical 20 ms chunk", "[.][bench]") {
    AudioStreamBuffer ring(64);
    AudioChunk in, out;
    in.samples.resize(480, 0.25f); // 20 ms at 24 kHz
    BENCHMARK("push+pop 480-sample chunk") {
        ring.push(in);
        ring.pop(out, /*block=*/false);
        return out.samples.size();
    };
}

TEST_CASE("Copy semantics keep content and size", "[stream][chunk]") {
    AudioChunk a;
    a.timestamp = 7;
    a.samples.resize(5, 0.5f);
    a.samples[4] = -1.0f;

    AudioChunk copy = a;
    REQUIRE(copy.timestamp == 7);
    REQUIRE(copy.samples == a.samples);

    AudioChunk assigned;
    assigned.samples.resize(100, 9.0f);
    assigned = a;
    REQUIRE(assigned.samples == a.samples);
    REQUIRE(assigned.samples.size() == 5);

    AudioChunk full;
    full.samples.resize(AUDIO_CHUNK_CAPACITY, 1.0f);
    AudioChunk full_copy = full;
    REQUIRE(full_copy.samples == full.samples);
}

TEST_CASE("Ring counts chunks lost to drop-oldest overflow", "[stream][telemetry]") {
    AudioStreamBuffer ring(4); // holds 3 chunks
    AudioChunk chunk;
    chunk.samples.resize(4, 0.1f);
    for (int i = 0; i < 6; ++i) ring.push(chunk);
    REQUIRE(ring.overwritten_chunks() == 3);

    AudioChunk out;
    REQUIRE(ring.pop(out, /*block=*/false));
    ring.push(chunk); // space available again: no further overwrite
    REQUIRE(ring.overwritten_chunks() == 3);
}

TEST_CASE("Receiver stats expose ring overwrites", "[network][telemetry]") {
    subq::NetworkStreamConfig config;
    AudioStreamBuffer ring(4);
    auto decoder = subq::create_frame_decoder(config, ring);
    std::vector<float> samples(8, 0.1f);
    for (uint64_t seq = 0; seq < 6; ++seq) {
        const std::string pkt = float_packet(1, seq, 24000, samples);
        decoder->ingest_frame(reinterpret_cast<const uint8_t*>(pkt.data()), pkt.size());
    }
    REQUIRE(decoder->get_stats().ring_overwrites == 3);
}

TEST_CASE("Connection telemetry counts auth rejects, idle closes and live clients", "[network][telemetry]") {
    SECTION("unauthorized clients are counted") {
        const uint16_t port = 18103;
        subq::NetworkStreamConfig config;
        config.port = port;
        config.auth_token = "tok";
        AudioStreamBuffer ring(8);
        auto receiver = subq::create_websocket_receiver();
        REQUIRE(receiver->start(config, ring));
        TestClient client(port); // sends no Authorization header
        REQUIRE(wait_for_condition([&] { return receiver->get_stats().unauthorized_connections == 1; }));
        receiver->stop();
    }

    SECTION("idle disconnects are counted") {
        const uint16_t port = 18104;
        subq::NetworkStreamConfig config;
        config.port = port;
        config.idle_timeout_ms = 300;
        AudioStreamBuffer ring(8);
        auto receiver = subq::create_websocket_receiver();
        REQUIRE(receiver->start(config, ring));
        TestClient client(port);
        REQUIRE(client.ready());
        REQUIRE(wait_for_condition([&] { return receiver->get_stats().idle_disconnects == 1; },
                                   std::chrono::milliseconds(3000)));
        receiver->stop();
    }

    SECTION("active connection gauge rises and falls") {
        const uint16_t port = 18105;
        subq::NetworkStreamConfig config;
        config.port = port;
        AudioStreamBuffer ring(8);
        auto receiver = subq::create_websocket_receiver();
        REQUIRE(receiver->start(config, ring));
        REQUIRE(receiver->get_stats().active_connections == 0);
        {
            TestClient client(port);
            REQUIRE(client.ready());
            REQUIRE(wait_for_condition([&] { return receiver->get_stats().active_connections == 1; }));
        }
        REQUIRE(wait_for_condition([&] { return receiver->get_stats().active_connections == 0; }));
        receiver->stop();
    }
}

namespace {

// Captures std::cerr for the lifetime of the object.
struct CerrCapture {
    std::ostringstream buffer;
    std::streambuf* original;
    CerrCapture() : original(std::cerr.rdbuf(buffer.rdbuf())) {}
    ~CerrCapture() { std::cerr.rdbuf(original); }
};

} // namespace

TEST_CASE("Verbose receiver logging is gated behind debug", "[network][telemetry][debug]") {
    const uint8_t junk[] = {0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01};
    AudioStreamBuffer ring(8);

    SECTION("silent by default") {
        subq::NetworkStreamConfig config;
        auto decoder = subq::create_frame_decoder(config, ring);
        CerrCapture capture;
        decoder->ingest_frame(junk, sizeof(junk));
        REQUIRE(capture.buffer.str().empty());
        REQUIRE(decoder->get_stats().malformed_packets == 1);
    }

    SECTION("explains each rejected frame when debug is on") {
        subq::NetworkStreamConfig config;
        config.debug = true;
        auto decoder = subq::create_frame_decoder(config, ring);
        CerrCapture capture;
        decoder->ingest_frame(junk, sizeof(junk));
        const std::string log = capture.buffer.str();
        REQUIRE(log.find("[debug]") != std::string::npos);
        REQUIRE(log.find("malformed") != std::string::npos);
        REQUIRE(log.find("6 bytes") != std::string::npos);
    }
}
