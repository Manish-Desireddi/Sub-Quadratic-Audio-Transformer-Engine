/*
 * Copyright (c) 2026 Manish. All rights reserved.
 *
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include "safetensors.hpp"
#include "gpu_macros.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <nlohmann/json.hpp>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using json = nlohmann::json;

namespace {

// Read-only file mapping released on every exit path of load().
class MappedFile {
public:
  MappedFile() = default;
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;
  ~MappedFile() { close(); }

  // Returns an empty string on success, otherwise a human-readable reason.
  std::string open(const std::string &path) {
#ifdef _WIN32
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
      return "cannot open file (error " + std::to_string(GetLastError()) + ")";
    }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0) {
      CloseHandle(file);
      return "cannot query file size";
    }
    size_ = static_cast<size_t>(size.QuadPart);
    HANDLE mapping = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mapping == NULL) {
      CloseHandle(file);
      return "cannot create file mapping (empty or unmappable file)";
    }
    data_ = static_cast<uint8_t *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(mapping);
    CloseHandle(file);
    if (!data_) {
      return "cannot map view of file";
    }
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      return std::string("cannot open file: ") + std::strerror(errno);
    }
    struct stat sb;
    if (fstat(fd, &sb) < 0) {
      std::string reason = std::string("fstat failed: ") + std::strerror(errno);
      ::close(fd);
      return reason;
    }
    size_ = static_cast<size_t>(sb.st_size);
    void *p = mmap(NULL, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
      return std::string("mmap failed: ") + std::strerror(errno);
    }
    data_ = static_cast<uint8_t *>(p);
#endif
    return {};
  }

  const uint8_t *data() const { return data_; }
  size_t size() const { return size_; }

private:
  void close() {
    if (!data_) return;
#ifdef _WIN32
    UnmapViewOfFile(data_);
#else
    munmap(data_, size_);
#endif
    data_ = nullptr;
  }

  uint8_t *data_ = nullptr;
  size_t size_ = 0;
};

bool dtype_info(const std::string &dtype, PrecisionMode &precision,
                size_t &item_size) {
  if (dtype == "F32") {
    precision = PrecisionMode::FP32;
    item_size = 4;
  } else if (dtype == "F16") {
    precision = PrecisionMode::FP16;
    item_size = 2;
  } else if (dtype == "BF16") {
    precision = PrecisionMode::BF16;
    item_size = 2;
  } else {
    return false;
  }
  return true;
}

// a * b with overflow detection; returns false if the product exceeds SIZE_MAX.
bool checked_mul(size_t a, size_t b, size_t &out) {
  if (a != 0 && b > SIZE_MAX / a) return false;
  out = a * b;
  return true;
}

} // namespace

SafetensorLoader::SafetensorLoader(MemoryArena &arena)
    : arena_(arena), data_start_offset_(0) {}

bool SafetensorLoader::load(const std::string &filepath) {
  filepath_ = filepath;
  metadata_map_.clear();
  tensors_.clear();

  MappedFile file;
  const std::string open_error = file.open(filepath);
  if (!open_error.empty()) {
    std::cerr << "Failed to open safetensors file '" << filepath
              << "': " << open_error << std::endl;
    return false;
  }

  const uint8_t *mapped_data = file.data();
  const size_t file_size = file.size();
  if (file_size < 8) {
    std::cerr << "Safetensors file too small for header length prefix."
              << std::endl;
    return false;
  }

  // memcpy instead of a cast: the prefix is not guaranteed to be aligned.
  uint64_t header_size = 0;
  std::memcpy(&header_size, mapped_data, sizeof(header_size));

  // Subtraction form avoids wrap-around of 8 + header_size (CWE-190).
  if (header_size > file_size - 8) {
    std::cerr << "[Security] Invalid header size: exceeds file bounds."
              << std::endl;
    return false;
  }
  // Bounds the JSON parser's memory use on hostile input.
  if (header_size > kMaxHeaderBytes) {
    std::cerr << "[Security] Safetensors header exceeds " << kMaxHeaderBytes
              << " byte limit." << std::endl;
    return false;
  }

  data_start_offset_ = 8 + static_cast<size_t>(header_size);
  const size_t data_size = file_size - data_start_offset_;

  // Restore arena and maps on any failure so a rejected file leaves no trace.
  const size_t arena_offset_before = arena_.get_offset();
  bool committed = false;
  struct Rollback {
    SafetensorLoader &self;
    size_t arena_offset;
    bool &committed;
    ~Rollback() {
      if (committed) return;
      self.metadata_map_.clear();
      self.tensors_.clear();
      self.arena_.set_offset(arena_offset);
    }
  } rollback{*this, arena_offset_before, committed};

  try {
    // nlohmann keeps the last of any repeated key, so duplicates must be caught while
    // parsing; afterwards a tensor declared twice with different ranges is invisible.
    std::unordered_set<std::string> top_level_keys;
    std::string duplicate_key;
    auto track_keys = [&](int depth, json::parse_event_t event, json &parsed) {
      if (depth == 1 && event == json::parse_event_t::key &&
          !top_level_keys.insert(parsed.get<std::string>()).second &&
          duplicate_key.empty()) {
        duplicate_key = parsed.get<std::string>();
      }
      return true;
    };
    json header = json::parse(
        mapped_data + 8, mapped_data + 8 + static_cast<size_t>(header_size),
        track_keys);
    if (!duplicate_key.empty()) {
      throw std::runtime_error("Duplicate tensor name '" + duplicate_key + "' in header.");
    }
    if (!header.is_object()) {
      throw std::runtime_error("Header is not a JSON object.");
    }

    // First pass: validate every entry and collect byte ranges, so nothing is
    // allocated for a file that is going to be rejected anyway.
    struct Entry {
      std::string name;
      std::vector<size_t> shape;
      std::string dtype;
      PrecisionMode precision;
      size_t start;
      size_t end;
    };
    std::vector<Entry> entries;
    entries.reserve(header.size());

    for (auto &el : header.items()) {
      if (el.key() == "__metadata__") continue;

      const json &tensor = el.value();
      if (!tensor.is_object()) {
        throw std::runtime_error("Tensor entry '" + el.key() + "' is not an object.");
      }
      if (!tensor.contains("dtype") || !tensor["dtype"].is_string()) {
        throw std::runtime_error("Tensor '" + el.key() + "' has no dtype.");
      }

      Entry entry;
      entry.name = el.key();
      entry.dtype = tensor["dtype"].get<std::string>();
      size_t item_size = 0;
      if (!dtype_info(entry.dtype, entry.precision, item_size)) {
        throw std::runtime_error("Tensor '" + el.key() + "' has unsupported dtype '" +
                                 entry.dtype + "' (supported: F32, F16, BF16).");
      }

      if (!tensor.contains("shape") || !tensor["shape"].is_array()) {
        throw std::runtime_error("Tensor '" + el.key() + "' has no shape.");
      }
      const json &shape_json = tensor["shape"];
      if (shape_json.size() > 4) {
        throw std::runtime_error("Invalid shape dimensions (max 4 allowed).");
      }
      size_t element_count = 1;
      for (const auto &dim : shape_json) {
        // is_number_unsigned rejects negatives instead of wrapping them.
        if (!dim.is_number_unsigned()) {
          throw std::runtime_error("Tensor '" + el.key() +
                                   "' has a non-integer or negative dimension.");
        }
        const size_t d = dim.get<size_t>();
        if (!checked_mul(element_count, d, element_count)) {
          throw std::runtime_error("Tensor '" + el.key() + "' element count overflows.");
        }
        entry.shape.push_back(d);
      }

      if (!tensor.contains("data_offsets") || !tensor["data_offsets"].is_array() ||
          tensor["data_offsets"].size() != 2 ||
          !tensor["data_offsets"][0].is_number_unsigned() ||
          !tensor["data_offsets"][1].is_number_unsigned()) {
        throw std::runtime_error("Invalid data offsets in header.");
      }
      entry.start = tensor["data_offsets"][0].get<size_t>();
      entry.end = tensor["data_offsets"][1].get<size_t>();
      if (entry.start > entry.end || entry.end > data_size) {
        throw std::runtime_error("Data offsets exceed file size boundaries.");
      }

      size_t expected_bytes = 0;
      if (!checked_mul(element_count, item_size, expected_bytes) ||
          expected_bytes != entry.end - entry.start) {
        throw std::runtime_error("Tensor '" + el.key() +
                                 "' shape and dtype do not match its byte range.");
      }
      entries.push_back(std::move(entry));
    }

    // Overlapping ranges would alias one file region into two tensors.
    std::vector<const Entry *> by_start;
    by_start.reserve(entries.size());
    for (const auto &e : entries) by_start.push_back(&e);
    std::sort(by_start.begin(), by_start.end(),
              [](const Entry *a, const Entry *b) { return a->start < b->start; });
    for (size_t i = 1; i < by_start.size(); ++i) {
      if (by_start[i]->start < by_start[i - 1]->end) {
        throw std::runtime_error("Tensors '" + by_start[i - 1]->name + "' and '" +
                                 by_start[i]->name + "' overlap.");
      }
    }

    // Second pass: copy into the arena.
    for (const auto &entry : entries) {
      std::vector<size_t> strides(entry.shape.size());
      if (!entry.shape.empty()) {
        strides.back() = 1;
        for (int i = static_cast<int>(entry.shape.size()) - 2; i >= 0; --i) {
          strides[i] = strides[i + 1] * entry.shape[i + 1];
        }
      }

      SafetensorMetadata meta;
      meta.dtype = entry.dtype;
      meta.shape = entry.shape;
      meta.data_offset_start = entry.start;
      meta.data_offset_end = entry.end;
      metadata_map_[entry.name] = meta;

      const size_t tensor_bytes = entry.end - entry.start;
      void *d_ptr = arena_.allocate(tensor_bytes);
      const uint8_t *src = mapped_data + data_start_offset_ + entry.start;

#if defined(USE_CUDA) || defined(USE_HIP)
      CHECK_GPU_ERROR(gpuMemcpy(d_ptr, src, tensor_bytes, gpuMemcpyHostToDevice));
      const bool on_host = false;
#else
      std::memcpy(d_ptr, src, tensor_bytes);
      const bool on_host = true;
#endif

      TensorDescriptor td;
      td.dimensions = entry.shape;
      td.strides = strides;
      td.precision = entry.precision;
      td.data = d_ptr;
      td.is_on_host = on_host;
      tensors_[entry.name] = td;
    }
  } catch (const std::exception &e) {
    std::cerr << "Failed to parse Safetensors: " << e.what() << std::endl;
    return false;
  }

  committed = true;
  return true;
}

bool SafetensorLoader::has_tensor(const std::string &name) const {
  return tensors_.find(name) != tensors_.end();
}

TensorDescriptor SafetensorLoader::get_tensor(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("Tensor '" + name + "' not found in SafetensorLoader.");
  }
  return it->second;
}
