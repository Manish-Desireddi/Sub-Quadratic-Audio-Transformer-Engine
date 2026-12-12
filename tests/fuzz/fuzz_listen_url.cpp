// libFuzzer target: operator-supplied --ws-url strings through apply_listen_url.
#include "network_ingest.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string url(reinterpret_cast<const char *>(data), size);
  const subq::NetworkStreamConfig original;
  subq::NetworkStreamConfig config = original;
  std::string error;

  if (subq::apply_listen_url(url, config, error)) {
    // Accepted URLs must yield a usable listen address.
    if (config.host.empty() || config.port == 0) std::abort();
  } else {
    // A rejected URL must explain itself and must not half-apply.
    if (error.empty()) std::abort();
    if (config.host != original.host || config.port != original.port ||
        config.endpoint != original.endpoint || config.enable_ssl != original.enable_ssl) {
      std::abort();
    }
  }
  return 0;
}
