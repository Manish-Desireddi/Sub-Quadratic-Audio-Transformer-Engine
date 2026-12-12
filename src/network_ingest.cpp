/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include "network_ingest.hpp"
#include <ixwebsocket/IXWebSocketServer.h>
#include <ixwebsocket/IXWebSocket.h>
#include <ixwebsocket/IXNetSystem.h>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>
#include <unordered_map>
#include <memory>

namespace subq {

class WebSocketAudioReceiver : public INetworkAudioReceiver {
public:
    WebSocketAudioReceiver()
        : active_(false),
          target_buffer_(nullptr),
          packets_received_(0),
          bytes_received_(0),
          dropped_packets_(0),
          out_of_order_packets_(0),
          malformed_packets_(0),
          client_connections_(0),
          net_initialized_(false) {}

    ~WebSocketAudioReceiver() override {
        stop();
    }

    bool start(const NetworkStreamConfig& config, AudioStreamBuffer& target_buffer) override {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (active_.load(std::memory_order_relaxed)) {
            return true; // Already running
        }

        config_ = config;
        target_buffer_ = &target_buffer;

        // Reset telemetry counters
        packets_received_.store(0, std::memory_order_relaxed);
        bytes_received_.store(0, std::memory_order_relaxed);
        dropped_packets_.store(0, std::memory_order_relaxed);
        out_of_order_packets_.store(0, std::memory_order_relaxed);
        malformed_packets_.store(0, std::memory_order_relaxed);
        client_connections_.store(0, std::memory_order_relaxed);
        unauthorized_connections_.store(0, std::memory_order_relaxed);
        idle_disconnects_.store(0, std::memory_order_relaxed);
        active_connections_.store(0, std::memory_order_relaxed);
        debug_ = config_.debug || env_debug_enabled();
        {
            std::lock_guard<std::mutex> seq_lock(seq_mutex_);
            last_seq_by_stream_.clear();
        }

        // 0. TLS must fail closed. Falling back to plaintext when the operator asked
        // for WSS would silently expose the stream, so reject unusable TLS config
        // before any socket or Winsock state is created.
        if (config_.enable_ssl) {
#ifndef IXWEBSOCKET_USE_TLS
            // IXWebSocket rejects every TLS connection when built without TLS, so a
            // listener that "starts" here would silently serve nobody.
            std::cerr << "[NetworkIngest] TLS requested but this build has no TLS support "
                         "(configure with -DSUBQ_ENABLE_TLS=ON).\n";
            target_buffer_ = nullptr;
            return false;
#endif
            if (config_.ssl_cert_path.empty() || config_.ssl_key_path.empty()) {
                std::cerr << "[NetworkIngest] TLS enabled but certificate or key path is empty.\n";
                target_buffer_ = nullptr;
                return false;
            }
            if (!std::ifstream(config_.ssl_cert_path).good() || !std::ifstream(config_.ssl_key_path).good()) {
                std::cerr << "[NetworkIngest] TLS enabled but certificate or key file is unreadable.\n";
                target_buffer_ = nullptr;
                return false;
            }
        }

        // 1. Initialize platform networking (Winsock on Windows)
        if (!net_initialized_) {
            ix::initNetSystem();
            net_initialized_ = true;
        }

        // 2. Instantiate IXWebSocket server; maxConnections bounds per-client thread/socket use
        server_ = std::make_unique<ix::WebSocketServer>(
            config_.port, config_.host, ix::SocketServer::kDefaultTcpBacklog,
            config_.max_connections);

        // 3. Configure TLS
        if (config_.enable_ssl) {
            ix::SocketTLSOptions tls_options;
            tls_options.certFile = config_.ssl_cert_path;
            tls_options.keyFile = config_.ssl_key_path;
            server_->setTLSOptions(tls_options);
        }

        // 4. Configure connection callback
        server_->setOnConnectionCallback([this](std::weak_ptr<ix::WebSocket> webSocketWeak,
                                                std::shared_ptr<ix::ConnectionState> connectionState) {
            client_connections_.fetch_add(1, std::memory_order_relaxed);
            // Resolved only in debug mode; getRemoteIp() is not free.
            const std::string remote = debug_ ? connectionState->getRemoteIp() : std::string();

            if (auto webSocket = webSocketWeak.lock()) {
                // Per-connection auth state; unauthenticated peers never reach handle_message.
                auto authorized = std::make_shared<std::atomic<bool>>(config_.auth_token.empty());
                auto last_activity = std::make_shared<std::atomic<int64_t>>(now_ns());
                auto opened = std::make_shared<std::atomic<bool>>(false);
                if (config_.idle_timeout_ms > 0) {
                    std::lock_guard<std::mutex> conns_lock(conns_mutex_);
                    conns_.push_back({webSocketWeak, last_activity});
                }
                webSocket->setOnMessageCallback(
                    [this, webSocketWeak, authorized, last_activity, opened, remote](const ix::WebSocketMessagePtr& msg) {
                        if (msg->type == ix::WebSocketMessageType::Message) {
                            last_activity->store(now_ns(), std::memory_order_relaxed);
                        }
                        if (msg->type == ix::WebSocketMessageType::Close) {
                            if (opened->exchange(false)) {
                                active_connections_.fetch_sub(1, std::memory_order_relaxed);
                                if (debug_) {
                                    std::cerr << "[NetworkIngest][debug] client closed: " << remote
                                              << " code=" << msg->closeInfo.code << std::endl;
                                }
                            }
                            return;
                        }
                        if (msg->type == ix::WebSocketMessageType::Open) {
                            opened->store(true);
                            active_connections_.fetch_add(1, std::memory_order_relaxed);
                            if (debug_) {
                                std::cerr << "[NetworkIngest][debug] client opened: " << remote
                                          << " uri=" << msg->openInfo.uri << std::endl;
                            }
                            if (!config_.auth_token.empty()) {
                                auto it = msg->openInfo.headers.find("Authorization");
                                const std::string expected = "Bearer " + config_.auth_token;
                                if (it != msg->openInfo.headers.end() &&
                                    constant_time_equals(it->second, expected)) {
                                    authorized->store(true, std::memory_order_release);
                                } else if (auto ws = webSocketWeak.lock()) {
                                    unauthorized_connections_.fetch_add(1, std::memory_order_relaxed);
                                    if (debug_) {
                                        std::cerr << "[NetworkIngest][debug] rejected unauthorized client: "
                                                  << remote << std::endl;
                                    }
                                    ws->close(1008, "unauthorized");
                                }
                            }
                            return;
                        }
                        if (!authorized->load(std::memory_order_acquire)) {
                            return;
                        }
                        handle_message(msg);
                    });
            }
        });

        // 5. Bind and start listening
        auto res = server_->listen();
        if (!res.first) {
            std::cerr << "[NetworkIngest] Failed to bind to " << config_.host 
                      << ":" << config_.port << " - " << res.second << "\n";
            // Undo steps 1-2 so a failed bind leaves no server or Winsock reference behind.
            server_.reset();
            if (net_initialized_) {
                ix::uninitNetSystem();
                net_initialized_ = false;
            }
            target_buffer_ = nullptr;
            return false;
        }

        server_->start();
        active_.store(true, std::memory_order_release);
        if (config_.idle_timeout_ms > 0) {
            start_idle_watchdog();
        }
        return true;
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (!active_.load(std::memory_order_relaxed)) {
            return;
        }

        active_.store(false, std::memory_order_release);

        // Join the watchdog before the server goes away so it never closes a dead socket.
        stop_idle_watchdog();

        if (server_) {
            server_->stop();
            server_.reset();
        }

        if (net_initialized_) {
            ix::uninitNetSystem();
            net_initialized_ = false;
        }

        {
            std::lock_guard<std::mutex> push_lock(push_mutex_);
            target_buffer_ = nullptr;
        }
    }

    // Shared by the socket callback and the socket-free decoder used for fuzzing.
    void ingest_frame(const uint8_t* data, size_t size) override {
        if (!active_.load(std::memory_order_acquire) || target_buffer_ == nullptr) {
            return;
        }
        if (data == nullptr || size == 0) {
            if (size != 0) count_malformed("null frame pointer", size);
            return;
        }
        decode_frame(data, size);
    }

    void attach_for_decoding(const NetworkStreamConfig& config, AudioStreamBuffer& target_buffer) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        config_ = config;
        target_buffer_ = &target_buffer;
        debug_ = config_.debug || env_debug_enabled();
        active_.store(true, std::memory_order_release);
    }

    bool is_active() const override {
        return active_.load(std::memory_order_acquire);
    }

    size_t get_packets_received() const override {
        return packets_received_.load(std::memory_order_relaxed);
    }

    size_t get_bytes_received() const override {
        return bytes_received_.load(std::memory_order_relaxed);
    }

    size_t get_dropped_packets() const override {
        return dropped_packets_.load(std::memory_order_relaxed);
    }

    NetworkIngestStats get_stats() const override {
        NetworkIngestStats stats;
        stats.packets_received = packets_received_.load(std::memory_order_relaxed);
        stats.bytes_received = bytes_received_.load(std::memory_order_relaxed);
        stats.dropped_packets = dropped_packets_.load(std::memory_order_relaxed);
        stats.out_of_order_packets = out_of_order_packets_.load(std::memory_order_relaxed);
        stats.malformed_packets = malformed_packets_.load(std::memory_order_relaxed);
        stats.client_connections = client_connections_.load(std::memory_order_relaxed);
        stats.unauthorized_connections = unauthorized_connections_.load(std::memory_order_relaxed);
        stats.idle_disconnects = idle_disconnects_.load(std::memory_order_relaxed);
        stats.active_connections = active_connections_.load(std::memory_order_relaxed);
        {
            // target_buffer_ is cleared under this mutex by stop().
            std::lock_guard<std::mutex> lock(push_mutex_);
            if (target_buffer_ != nullptr) stats.ring_overwrites = target_buffer_->overwritten_chunks();
        }
        return stats;
    }

private:
    struct Connection {
        std::weak_ptr<ix::WebSocket> socket;
        std::shared_ptr<std::atomic<int64_t>> last_activity_ns;
    };

    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // IXWebSocket pings detect dead peers, not silent ones; a live client that never
    // sends audio would otherwise hold a max_connections slot forever.
    void start_idle_watchdog() {
        {
            std::lock_guard<std::mutex> lock(watchdog_mutex_);
            watchdog_stop_ = false;
        }
        const int64_t timeout_ns = static_cast<int64_t>(config_.idle_timeout_ms) * 1000000;
        // Poll at a quarter of the timeout, bounded so tiny timeouts do not spin.
        size_t period_ms = config_.idle_timeout_ms / 4;
        if (period_ms < 10) period_ms = 10;
        if (period_ms > 1000) period_ms = 1000;
        const auto period = std::chrono::milliseconds(period_ms);
        watchdog_ = std::thread([this, timeout_ns, period] {
            std::unique_lock<std::mutex> lock(watchdog_mutex_);
            while (!watchdog_stop_) {
                watchdog_cv_.wait_for(lock, period, [this] { return watchdog_stop_; });
                if (watchdog_stop_) break;
                lock.unlock();
                close_idle_connections(timeout_ns);
                lock.lock();
            }
        });
    }

    void stop_idle_watchdog() {
        {
            std::lock_guard<std::mutex> lock(watchdog_mutex_);
            watchdog_stop_ = true;
        }
        watchdog_cv_.notify_all();
        if (watchdog_.joinable()) watchdog_.join();
        std::lock_guard<std::mutex> conns_lock(conns_mutex_);
        conns_.clear();
    }

    void close_idle_connections(int64_t timeout_ns) {
        const int64_t now = now_ns();
        std::vector<std::shared_ptr<ix::WebSocket>> to_close;
        {
            std::lock_guard<std::mutex> conns_lock(conns_mutex_);
            auto it = conns_.begin();
            while (it != conns_.end()) {
                auto socket = it->socket.lock();
                if (!socket) {
                    it = conns_.erase(it);
                } else if (now - it->last_activity_ns->load(std::memory_order_relaxed) > timeout_ns) {
                    to_close.push_back(std::move(socket));
                    it = conns_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        // Close outside conns_mutex_: close() can re-enter connection callbacks.
        for (auto& socket : to_close) {
            idle_disconnects_.fetch_add(1, std::memory_order_relaxed);
            if (debug_) {
                std::cerr << "[NetworkIngest][debug] closing idle client after "
                          << config_.idle_timeout_ms << " ms without data" << std::endl;
            }
            socket->close(1001, "idle timeout");
        }
    }

    // Compares every byte of the shorter input regardless of where a mismatch is, so
    // timing does not reveal the matching prefix. Token length is not hidden.
    static bool constant_time_equals(const std::string& a, const std::string& b) {
        unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
        const size_t n = a.size() < b.size() ? a.size() : b.size();
        for (size_t i = 0; i < n; ++i) {
            diff |= static_cast<unsigned char>(a[i] ^ b[i]);
        }
        return diff == 0;
    }

    void count_malformed(const char* reason, size_t bytes) {
        malformed_packets_.fetch_add(1, std::memory_order_relaxed);
        dropped_packets_.fetch_add(1, std::memory_order_relaxed);
        if (debug_) {
            std::cerr << "[NetworkIngest][debug] malformed: " << reason << " (" << bytes
                      << " bytes)" << std::endl;
        }
    }

    // DEBUG=1 or LOG_LEVEL=debug, read once at start so the hot path only tests a bool.
    static bool env_debug_enabled() {
        const char* debug = std::getenv("DEBUG");
        if (debug != nullptr && std::string(debug) == "1") return true;
        const char* level = std::getenv("LOG_LEVEL");
        return level != nullptr && std::string(level) == "debug";
    }

    static bool is_known_foreign_magic(uint32_t magic) {
        // Byte-swapped SUBQ frames are rejected rather than decoded: header fields
        // are never swapped, so accepting them would misparse every field.
        return magic == SUBQ_HEADER_MAGIC_SWAPPED;
    }

    void handle_message(const ix::WebSocketMessagePtr& msg) {
        if (msg->type != ix::WebSocketMessageType::Message) {
            return;
        }
        ingest_frame(reinterpret_cast<const uint8_t*>(msg->str.data()), msg->str.size());
    }

    void decode_frame(const uint8_t* data, size_t size) {

        if (size >= 4) {
            uint32_t magic = 0;
            std::memcpy(&magic, data, sizeof(magic));
            if (magic == SUBQ_HEADER_MAGIC && size >= sizeof(NetworkAudioHeader)) {
                // memcpy: the payload of a std::string is not guaranteed to be aligned.
                NetworkAudioHeader hdr;
                std::memcpy(&hdr, data, sizeof(hdr));
                parse_headered_packet(hdr, data + sizeof(hdr), size - sizeof(hdr), size);
                return;
            }
            if (magic == SUBQ_HEADER_MAGIC || is_known_foreign_magic(magic)) {
                count_malformed("truncated header or foreign magic", size);
                return;
            }
        }

        // Fallback for unheadered raw PCM streams
        if (config_.raw_pcm_fallback) {
            parse_raw_pcm_packet(data, size);
        } else {
            count_malformed("unheadered frame while raw PCM is disabled", size);
        }
    }

    // Decodes `frames` mono frames and pushes them as chunks of at most
    // AUDIO_CHUNK_CAPACITY samples, so a large payload is split instead of truncated.
    // The ring is single-producer and IXWebSocket runs one thread per client, so
    // pushes are serialized here; the consumer side stays lock-free.
    template <typename SampleAt>
    void push_mono_frames(size_t frames, uint64_t timestamp_us, uint32_t sample_rate,
                          size_t wire_bytes, SampleAt&& sample_at) {
        if (frames == 0) return;
        std::lock_guard<std::mutex> lock(push_mutex_);
        if (target_buffer_ == nullptr) return;

        // The ring holds capacity-1 chunks; a frame needing more would overwrite its own
        // earlier chunks and evict everything queued, so reject it up front.
        const size_t chunks_needed = (frames + AUDIO_CHUNK_CAPACITY - 1) / AUDIO_CHUNK_CAPACITY;
        if (chunks_needed > target_buffer_->capacity() - 1) {
            count_malformed("payload needs more chunks than the ring holds", wire_bytes);
            return;
        }

        // Timing is taken only in debug mode so the default path pays nothing for it.
        const auto started = debug_ ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point();
        AudioChunk chunk;
        for (size_t start = 0; start < frames; start += AUDIO_CHUNK_CAPACITY) {
            const size_t remaining = frames - start;
            const size_t n = remaining < AUDIO_CHUNK_CAPACITY ? remaining : AUDIO_CHUNK_CAPACITY;
            chunk.samples.resize(n);
            for (size_t i = 0; i < n; ++i) {
                chunk.samples[i] = sample_at(start + i);
            }
            chunk.timestamp = timestamp_us +
                (sample_rate != 0 ? static_cast<uint64_t>(start) * 1000000ull / sample_rate : 0);
            target_buffer_->push(chunk);
        }
        packets_received_.fetch_add(1, std::memory_order_relaxed);
        bytes_received_.fetch_add(wire_bytes, std::memory_order_relaxed);
        if (debug_) {
            const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - started).count();
            std::cerr << "[NetworkIngest][debug] frame ok: " << frames << " mono frames, "
                      << chunks_needed << " chunk(s), " << sample_rate << " Hz, " << wire_bytes
                      << " wire bytes, decode+push " << micros << " us, ring size "
                      << target_buffer_->size() << std::endl;
        }
    }

    // Gap accounting only. When the table is full, unseen streams are accepted but
    // untracked: rejecting them would let one peer cycling stream ids block every
    // new legitimate stream until restart.
    void track_sequence(uint32_t stream_id, uint64_t seq_no) {
        std::lock_guard<std::mutex> seq_lock(seq_mutex_);
        auto it = last_seq_by_stream_.find(stream_id);
        if (it == last_seq_by_stream_.end()) {
            if (last_seq_by_stream_.size() < kMaxTrackedStreams) {
                last_seq_by_stream_.emplace(stream_id, seq_no);
            }
            return;
        }
        if (seq_no > it->second) {
            // seq_no > last, so the subtraction cannot wrap. Clamped so one forged jump
            // cannot make the drop counter meaningless.
            uint64_t gap = seq_no - it->second - 1;
            if (gap > kMaxCountedGap) gap = kMaxCountedGap;
            dropped_packets_.fetch_add(gap, std::memory_order_relaxed);
            it->second = seq_no;
        } else {
            // Late or duplicate: count it but keep the baseline so the next in-order
            // packet is not misreported as a gap.
            out_of_order_packets_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void parse_headered_packet(const NetworkAudioHeader& hdr, const uint8_t* payload,
                               size_t actual_payload_bytes, size_t total_wire_bytes) {
        // Enforce maximum payload size to prevent malicious header-declared oversized allocations.
        // 8 MiB covers ~42 seconds of 48 kHz stereo Float32, well beyond any single streaming chunk.
        constexpr size_t kMaxPayloadBytes = 8u * 1024u * 1024u;
        if (hdr.payload_bytes > kMaxPayloadBytes ||
            hdr.payload_bytes != actual_payload_bytes ||
            hdr.sample_rate == 0 ||
            // No resampler exists: a rate mismatch would silently skew every feature.
            (config_.sample_rate != 0 && hdr.sample_rate != config_.sample_rate) ||
            (hdr.channels != 1 && hdr.channels != 2)) {
            count_malformed("invalid header fields (size, rate or channels)", total_wire_bytes);
            return;
        }

        const bool is_float = hdr.format == static_cast<uint16_t>(AudioPayloadFormat::Float32);
        const bool is_int16 = hdr.format == static_cast<uint16_t>(AudioPayloadFormat::Int16);
        if (!is_float && !is_int16) {
            count_malformed("unsupported sample format", total_wire_bytes);
            return;
        }
        const size_t sample_bytes = is_float ? sizeof(float) : sizeof(int16_t);
        if (actual_payload_bytes % (hdr.channels * sample_bytes) != 0) {
            count_malformed("payload not aligned to whole frames", total_wire_bytes);
            return;
        }

        track_sequence(hdr.stream_id, hdr.seq_no);

        const size_t frames = actual_payload_bytes / (hdr.channels * sample_bytes);
        const size_t ch = hdr.channels;

        if (is_float) {
            const float* src = reinterpret_cast<const float*>(payload);
            push_mono_frames(frames, hdr.timestamp_us, hdr.sample_rate, total_wire_bytes,
                [src, ch](size_t i) {
                    return ch == 1 ? src[i] : 0.5f * (src[2 * i] + src[2 * i + 1]);
                });
        } else {
            const int16_t* src = reinterpret_cast<const int16_t*>(payload);
            constexpr float kScale = 1.0f / 32768.0f;
            push_mono_frames(frames, hdr.timestamp_us, hdr.sample_rate, total_wire_bytes,
                [src, ch](size_t i) {
                    return ch == 1
                        ? static_cast<float>(src[i]) * kScale
                        : (static_cast<float>(src[2 * i]) + static_cast<float>(src[2 * i + 1])) *
                              (0.5f * kScale);
                });
        }
    }

    void parse_raw_pcm_packet(const uint8_t* data, size_t size) {
        const uint64_t now_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        const size_t ch = (config_.channels == 0) ? 1 : config_.channels;
        const uint32_t rate = static_cast<uint32_t>(config_.sample_rate);

        if (size % (ch * sizeof(float)) == 0) {
            const float* src = reinterpret_cast<const float*>(data);
            const float inv = 1.0f / static_cast<float>(ch);
            push_mono_frames(size / (ch * sizeof(float)), now_us, rate, size,
                [src, ch, inv](size_t i) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < ch; ++c) sum += src[i * ch + c];
                    return sum * inv;
                });
        } else if (size % (ch * sizeof(int16_t)) == 0) {
            const int16_t* src = reinterpret_cast<const int16_t*>(data);
            const float scale = (1.0f / 32768.0f) / static_cast<float>(ch);
            push_mono_frames(size / (ch * sizeof(int16_t)), now_us, rate, size,
                [src, ch, scale](size_t i) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < ch; ++c) sum += static_cast<float>(src[i * ch + c]);
                    return sum * scale;
                });
        } else {
            count_malformed("raw payload not aligned to whole frames", size);
        }
    }

    // Bounds per-process memory if a peer cycles through stream ids.
    static constexpr size_t kMaxTrackedStreams = 1024;
    static constexpr uint64_t kMaxCountedGap = 65536;

    mutable std::mutex push_mutex_;

    std::mutex lifecycle_mutex_;
    std::mutex seq_mutex_;
    std::atomic<bool> active_;
    AudioStreamBuffer* target_buffer_;
    NetworkStreamConfig config_;
    std::unique_ptr<ix::WebSocketServer> server_;

    // Telemetry atomics
    std::atomic<uint64_t> packets_received_;
    std::atomic<uint64_t> bytes_received_;
    std::atomic<uint64_t> dropped_packets_;
    std::atomic<uint64_t> out_of_order_packets_;
    std::atomic<uint64_t> malformed_packets_;
    std::atomic<uint64_t> client_connections_;
    std::atomic<uint64_t> unauthorized_connections_{0};
    std::atomic<uint64_t> idle_disconnects_{0};
    std::atomic<uint64_t> active_connections_{0};
    bool debug_ = false;

    std::mutex conns_mutex_;
    std::vector<Connection> conns_;
    std::mutex watchdog_mutex_;
    std::condition_variable watchdog_cv_;
    bool watchdog_stop_ = false;
    std::thread watchdog_;

    // Sequence tracking, keyed by stream_id (guarded by seq_mutex_)
    std::unordered_map<uint32_t, uint64_t> last_seq_by_stream_;
    bool net_initialized_;
};

bool apply_listen_url(const std::string& url, NetworkStreamConfig& config, std::string& error) {
    bool tls = false;
    size_t pos = 0;
    if (url.rfind("wss://", 0) == 0) {
        tls = true;
        pos = 6;
    } else if (url.rfind("ws://", 0) == 0) {
        pos = 5;
    } else {
        error = "URL must start with ws:// or wss://";
        return false;
    }

    const size_t path_pos = url.find('/', pos);
    const std::string authority =
        url.substr(pos, path_pos == std::string::npos ? std::string::npos : path_pos - pos);
    const std::string path = path_pos == std::string::npos ? "" : url.substr(path_pos);

    if (authority.empty()) {
        error = "URL has no host";
        return false;
    }
    if (authority.find('[') != std::string::npos || authority.find('@') != std::string::npos ||
        std::count(authority.begin(), authority.end(), ':') > 1) {
        error = "IPv6 literals and userinfo are not supported";
        return false;
    }

    std::string host = authority;
    uint16_t port = config.port;
    const size_t colon = authority.find(':');
    if (colon != std::string::npos) {
        host = authority.substr(0, colon);
        const std::string port_str = authority.substr(colon + 1);
        if (port_str.empty() || port_str.size() > 5 ||
            !std::all_of(port_str.begin(), port_str.end(),
                         [](unsigned char c) { return c >= '0' && c <= '9'; })) {
            error = "invalid port '" + port_str + "'";
            return false;
        }
        const unsigned long value = std::stoul(port_str);
        if (value == 0 || value > 65535) {
            error = "port out of range (1-65535)";
            return false;
        }
        port = static_cast<uint16_t>(value);
    }
    if (host.empty()) {
        error = "URL has no host";
        return false;
    }

    config.host = host;
    config.port = port;
    config.enable_ssl = tls;
    if (!path.empty()) config.endpoint = path;
    return true;
}

std::unique_ptr<INetworkAudioReceiver> create_frame_decoder(const NetworkStreamConfig& config,
                                                            AudioStreamBuffer& target_buffer) {
    auto receiver = std::make_unique<WebSocketAudioReceiver>();
    receiver->attach_for_decoding(config, target_buffer);
    return receiver;
}

std::unique_ptr<INetworkAudioReceiver> create_websocket_receiver() {
    return std::make_unique<WebSocketAudioReceiver>();
}

} // namespace subq
