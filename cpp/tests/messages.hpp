// ITCH 5.0 messages built byte by byte from the specification's offsets, for
// tests. The same layouts as the builders in tests/test_itch.py.
#pragma once

#include <zlib.h>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace qml::testing {

using Msg = std::vector<std::uint8_t>;

inline void put(Msg& m, std::uint64_t v, int width) {
  for (int i = width - 1; i >= 0; --i) m.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

inline void put(Msg& m, const std::string& s, std::size_t width) {
  for (std::size_t i = 0; i < width; ++i) {
    m.push_back(static_cast<std::uint8_t>(i < s.size() ? s[i] : ' '));
  }
}

inline Msg header(char kind, std::uint16_t locate, std::uint64_t ts = 0) {
  Msg m{static_cast<std::uint8_t>(kind)};
  put(m, locate, 2);
  put(m, 0, 2);
  put(m, ts, 6);
  return m;
}

inline Msg system(char code, std::uint64_t ts = 0) {
  Msg m = header('S', 0, ts);
  m.push_back(static_cast<std::uint8_t>(code));
  return m;
}

inline Msg directory(std::uint16_t locate, const std::string& stock) {
  Msg m = header('R', locate);
  put(m, stock, 8);
  m.resize(39, 0);
  return m;
}

inline Msg add(std::uint16_t locate, std::uint64_t ref, char side, std::uint32_t shares,
               std::uint32_t price, std::uint64_t ts = 0) {
  Msg m = header('A', locate, ts);
  put(m, ref, 8);
  m.push_back(static_cast<std::uint8_t>(side));
  put(m, shares, 4);
  put(m, "STOCK", 8);
  put(m, price, 4);
  return m;
}

inline Msg execute(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares) {
  Msg m = header('E', locate);
  put(m, ref, 8);
  put(m, shares, 4);
  put(m, 1, 8);
  return m;
}

inline Msg execute_price(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares,
                         bool printable, std::uint32_t price) {
  Msg m = header('C', locate);
  put(m, ref, 8);
  put(m, shares, 4);
  put(m, 2, 8);
  m.push_back(printable ? 'Y' : 'N');
  put(m, price, 4);
  return m;
}

inline Msg cancel(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares) {
  Msg m = header('X', locate);
  put(m, ref, 8);
  put(m, shares, 4);
  return m;
}

inline Msg remove(std::uint16_t locate, std::uint64_t ref) {
  Msg m = header('D', locate);
  put(m, ref, 8);
  return m;
}

inline Msg replace(std::uint16_t locate, std::uint64_t old_ref, std::uint64_t new_ref,
                   std::uint32_t shares, std::uint32_t price) {
  Msg m = header('U', locate);
  put(m, old_ref, 8);
  put(m, new_ref, 8);
  put(m, shares, 4);
  put(m, price, 4);
  return m;
}

inline Msg hidden_trade(std::uint16_t locate, std::uint32_t shares, std::uint32_t price) {
  Msg m = header('P', locate);
  put(m, 0, 8);
  m.push_back('B');
  put(m, shares, 4);
  put(m, "STOCK", 8);
  put(m, price, 4);
  put(m, 4, 8);
  return m;
}

inline Msg cross(std::uint16_t locate, std::uint64_t shares, std::uint32_t price, char type) {
  Msg m = header('Q', locate);
  put(m, shares, 8);
  put(m, "STOCK", 8);
  put(m, price, 4);
  put(m, 3, 8);
  m.push_back(static_cast<std::uint8_t>(type));
  return m;
}

inline std::span<const std::uint8_t> bytes(const Msg& m) { return {m.data(), m.size()}; }

// Writes messages to a gzipped file, each with its 2-byte big-endian length
// prefix.
inline void write_gz(const std::string& path, const std::vector<Msg>& msgs,
                     const Msg& raw_tail = {}) {
  gzFile f = gzopen(path.c_str(), "wb");
  if (f == nullptr) throw std::runtime_error("cannot write " + path);
  for (const auto& m : msgs) {
    Msg framed;
    put(framed, m.size(), 2);
    framed.insert(framed.end(), m.begin(), m.end());
    gzwrite(f, framed.data(), static_cast<unsigned>(framed.size()));
  }
  if (!raw_tail.empty()) gzwrite(f, raw_tail.data(), static_cast<unsigned>(raw_tail.size()));
  gzclose(f);
}

}  // namespace qml::testing
