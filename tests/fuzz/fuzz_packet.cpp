// libFuzzer target: untrusted WebSocket frames through the receiver decode path.
#include "audio_stream.hpp"
#include "network_ingest.hpp"

#include <cstdint>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  // Raw PCM fallback is enabled so both the headered and unheadered parsers are reachable.
  static AudioStreamBuffer ring(64);
  static const auto decoder = [] {
    subq::NetworkStreamConfig config;
    config.sample_rate = 24000;
    config.channels = 2;
    config.raw_pcm_fallback = true;
    return subq::create_frame_decoder(config, ring);
  }();

  decoder->ingest_frame(data, size);

  AudioChunk chunk;
  while (ring.pop(chunk, /*block=*/false)) {
  }
  return 0;
}
