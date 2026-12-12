// libFuzzer target: untrusted .safetensors bytes through SafetensorLoader::load.
// The loader maps files from disk, so each input is written to a per-process temp file.
#include "arena.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

std::string fuzz_path() {
  static const std::string path =
      (std::filesystem::temp_directory_path() /
       ("subq_fuzz_" + std::to_string(reinterpret_cast<std::uintptr_t>(&path)) + ".safetensors"))
          .string();
  return path;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  // One arena for the whole run; load() restores the offset itself on failure, and
  // reset_head() reclaims successful loads so the arena never fills up.
  static MemoryArena arena(4u * 1024u * 1024u);
  arena.reset_head();

  const std::string path = fuzz_path();
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
  }

  SafetensorLoader loader(arena);
  loader.load(path);
  return 0;
}
