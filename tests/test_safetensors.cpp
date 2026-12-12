/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.  
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include <catch2/catch_test_macros.hpp>
#include "safetensors.hpp"
#include "arena.hpp"
#include <fstream>
#include <vector>
#include <cstdint>

TEST_CASE("Safetensors Loader parses correct header and maps tensors", "[safetensors]") {
    // 1. Create a dummy .safetensors file in memory/disk
    std::string dummy_file = "dummy.safetensors";
    
    // Valid JSON header describing 1 tensor and metadata
    std::string json_header = R"({"__metadata__": {"format": "pt"}, "weight": {"dtype": "F32", "shape": [10, 20], "data_offsets": [0, 800]}})";
    
    // Write 8-byte length prefix (little endian)
    uint64_t header_size = json_header.length();
    
    std::ofstream out(dummy_file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    out.write(json_header.c_str(), header_size);
    
    // Write 800 bytes of dummy binary data
    std::vector<char> dummy_data(800, 0);
    out.write(dummy_data.data(), dummy_data.size());
    out.close();

    // 2. Load with SafetensorLoader
    MemoryArena arena(1024 * 1024 * 10); // 10MB
    SafetensorLoader loader(arena);
    
    bool result = loader.load(dummy_file);
    REQUIRE(result == true);
    
    // 3. Verify has_tensor and get_tensor
    REQUIRE(loader.has_tensor("weight") == true);
    REQUIRE(loader.has_tensor("nonexistent") == false);

    TensorDescriptor td = loader.get_tensor("weight");
    REQUIRE(td.dimensions == std::vector<size_t>{10, 20});
    REQUIRE(td.strides == std::vector<size_t>{20, 1});
    REQUIRE(td.precision == PrecisionMode::FP32);
    REQUIRE(td.data != nullptr);

    // 4. Verify metadata
    REQUIRE(loader.metadata().find("weight") != loader.metadata().end());
    const auto& meta = loader.metadata().at("weight");
    REQUIRE(meta.dtype == "F32");
    REQUIRE(meta.shape == std::vector<size_t>{10, 20});
    REQUIRE(meta.data_offset_start == 0);
    REQUIRE(meta.data_offset_end == 800);

    // 5. Verify exception for missing tensor
    REQUIRE_THROWS_AS(loader.get_tensor("missing_layer"), std::runtime_error);

    // Cleanup
    std::remove(dummy_file.c_str());
}

namespace {

// Writes a safetensors-shaped file: u64 LE header length, raw header bytes, payload.
void write_safetensors(const std::string& path, const std::string& header,
                       size_t payload_bytes, size_t declared_header_size = SIZE_MAX) {
    const uint64_t header_size = declared_header_size == SIZE_MAX ? header.size() : declared_header_size;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<char> payload(payload_bytes, 0);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

struct TempFile {
    std::string path;
    explicit TempFile(std::string p) : path(std::move(p)) {}
    ~TempFile() { std::remove(path.c_str()); }
};

} // namespace

TEST_CASE("Safetensors loader rejects malformed tensor metadata", "[safetensors][security]") {
    MemoryArena arena(1024 * 1024);
    TempFile file("st_malformed.safetensors");

    auto load_header = [&](const std::string& header, size_t payload) {
        write_safetensors(file.path, header, payload);
        SafetensorLoader loader(arena);
        return loader.load(file.path);
    };

    SECTION("unsupported dtype is not reinterpreted as F32") {
        REQUIRE_FALSE(load_header(R"({"w":{"dtype":"I64","shape":[2],"data_offsets":[0,16]}})", 16));
    }
    SECTION("missing dtype") {
        REQUIRE_FALSE(load_header(R"({"w":{"shape":[2],"data_offsets":[0,8]}})", 8));
    }
    SECTION("shape does not match byte length") {
        REQUIRE_FALSE(load_header(R"({"w":{"dtype":"F32","shape":[10,20],"data_offsets":[0,400]}})", 400));
    }
    SECTION("negative dimension") {
        REQUIRE_FALSE(load_header(R"({"w":{"dtype":"F32","shape":[-1,4],"data_offsets":[0,16]}})", 16));
    }
    SECTION("element count overflows size_t") {
        REQUIRE_FALSE(load_header(
            R"({"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", 0));
    }
    SECTION("header is not a JSON object") {
        REQUIRE_FALSE(load_header(R"([1,2,3])", 0));
    }
    SECTION("tensor entry is not an object") {
        REQUIRE_FALSE(load_header(R"({"w":5})", 0));
    }
    SECTION("overlapping tensor ranges") {
        REQUIRE_FALSE(load_header(
            R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
            R"("b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}})", 24));
    }
    SECTION("file shorter than length prefix") {
        std::ofstream(file.path, std::ios::binary).write("abc", 3);
        SafetensorLoader loader(arena);
        REQUIRE_FALSE(loader.load(file.path));
    }
}

TEST_CASE("Safetensors loader accepts contiguous multi-dtype tensors", "[safetensors]") {
    MemoryArena arena(1024 * 1024);
    TempFile file("st_valid.safetensors");
    write_safetensors(file.path,
        R"({"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
        R"("b":{"dtype":"F16","shape":[4],"data_offsets":[16,24]},)"
        R"("c":{"dtype":"BF16","shape":[0],"data_offsets":[24,24]}})", 24);
    SafetensorLoader loader(arena);
    REQUIRE(loader.load(file.path));
    REQUIRE(loader.get_tensor("a").precision == PrecisionMode::FP32);
    REQUIRE(loader.get_tensor("b").precision == PrecisionMode::FP16);
    REQUIRE(loader.get_tensor("c").precision == PrecisionMode::BF16);
}

TEST_CASE("Safetensors loader rejects headers above the size cap", "[safetensors][security]") {
    MemoryArena arena(1024);
    TempFile file("st_bighdr.safetensors");
    const size_t header_bytes = SafetensorLoader::kMaxHeaderBytes + 1;
    std::string header(header_bytes, ' ');
    header.replace(0, 2, "{}");
    write_safetensors(file.path, header, 0);
    SafetensorLoader loader(arena);
    REQUIRE_FALSE(loader.load(file.path));
}

TEST_CASE("Failed safetensors load is transactional", "[safetensors][security]") {
    MemoryArena arena(1024 * 1024);
    TempFile file("st_partial.safetensors");
    // Keys are visited in sorted order: "a_ok" is allocated before "b_bad" fails.
    write_safetensors(file.path,
        R"({"a_ok":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
        R"("b_bad":{"dtype":"F32","shape":[4],"data_offsets":[16,20]}})", 20);

    const size_t offset_before = arena.get_offset();
    SafetensorLoader loader(arena);
    REQUIRE_FALSE(loader.load(file.path));
    REQUIRE(loader.tensors().empty());
    REQUIRE(loader.metadata().empty());
    REQUIRE(arena.get_offset() == offset_before);
}

TEST_CASE("Safetensors loader rejects duplicate tensor names", "[safetensors][security]") {
    MemoryArena arena(1024 * 1024);
    TempFile file("st_duplicate.safetensors");
    // JSON objects with repeated keys parse "successfully" (last wins), which would let a
    // file declare one tensor twice with different ranges.
    write_safetensors(file.path,
        R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
        R"("w":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}})", 16);
    const size_t offset_before = arena.get_offset();
    SafetensorLoader loader(arena);
    REQUIRE_FALSE(loader.load(file.path));
    REQUIRE(loader.tensors().empty());
    REQUIRE(arena.get_offset() == offset_before);
}
