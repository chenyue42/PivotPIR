#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <stdexcept>

namespace rng {

// A public seed, named by what it generates. The name itself (at most 32
// bytes) is the ChaCha20 key, so the seed's value is its name.
struct Seed {
  const char *name;
  consteval Seed(const char *n) : name(n) {
    size_t len = 0;
    while (n[len]) len++;
    if (len == 0 || len > 32) throw "a seed name is 1 to 32 bytes";
  }
  constexpr bool operator==(const Seed &o) const {
    size_t i = 0;
    while (name[i] && name[i] == o.name[i]) i++;
    return name[i] == o.name[i];
  }
};

class Csprng {
 public:
  using result_type = uint64_t;
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }

  // A fixed, reproducible stream: for tests and benchmarks only. Anything
  // secret (keys, noise) must come from from_os().
  explicit Csprng(uint64_t seed, uint64_t label = 0) {
    unsigned char key[32] = {0};
    std::memcpy(key, &seed, sizeof(seed));
    std::memcpy(key + 8, &label, sizeof(label));
    const unsigned char iv[16] = {0};
    init(key, iv);
  }

  // The stream of a public seed (params.h): the masks every party derives.
  explicit Csprng(Seed seed) {
    unsigned char key[32] = {0};
    for (size_t i = 0; i < 32 && seed.name[i]; i++) key[i] = static_cast<unsigned char>(seed.name[i]);
    const unsigned char iv[16] = {0};
    init(key, iv);
  }

  // A stream keyed from the operating system's entropy source.
  static Csprng from_os() {
    unsigned char key[32], iv[16];
    if (RAND_bytes(key, sizeof(key)) != 1 || RAND_bytes(iv, sizeof(iv)) != 1)
      throw std::runtime_error("Csprng: RAND_bytes failed");
    return Csprng(key, iv);
  }

  result_type operator()() {
    if (pos_ + sizeof(result_type) > buf_.size()) refill();
    result_type v;
    std::memcpy(&v, buf_.data() + pos_, sizeof(v));
    pos_ += sizeof(v);
    return v;
  }

 private:
  static constexpr size_t buffer_bytes = 4096;  // multiple of 8, so words never straddle

  Csprng(const unsigned char key[32], const unsigned char iv[16]) {
    init(key, iv);
  }

  void init(const unsigned char key[32], const unsigned char iv[16]) {
    ctx_.reset(EVP_CIPHER_CTX_new());
    if (!ctx_ ||
        EVP_EncryptInit_ex(ctx_.get(), EVP_chacha20(), nullptr, key, iv) != 1)
      throw std::runtime_error("Csprng: ChaCha20 init failed");
    pos_ = buf_.size();  // force a refill on first use
  }

  void refill() {
    // Keystream = ChaCha20 encryption of zeros.
    static const unsigned char zeros[buffer_bytes] = {0};
    int outl = 0;
    if (EVP_EncryptUpdate(ctx_.get(), buf_.data(), &outl, zeros, buffer_bytes) != 1 ||
        outl != static_cast<int>(buffer_bytes))
      throw std::runtime_error("Csprng: ChaCha20 keystream failed");
    pos_ = 0;
  }

  struct CtxDeleter {
    void operator()(EVP_CIPHER_CTX *c) const { EVP_CIPHER_CTX_free(c); }
  };
  std::unique_ptr<EVP_CIPHER_CTX, CtxDeleter> ctx_;
  std::array<unsigned char, buffer_bytes> buf_;
  size_t pos_ = 0;
};

}  // namespace rng
