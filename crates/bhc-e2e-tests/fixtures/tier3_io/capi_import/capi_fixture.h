/* For the capi_import fixture: entities only a C wrapper can reach. */
#ifndef CAPI_FIXTURE_H
#define CAPI_FIXTURE_H

#include <stdint.h>

static inline uint64_t fixture_mix(uint64_t a, uint32_t b) {
  return a * 31 + b;
}

#define FIXTURE_TWICE(x) ((x) * 2)

#define FIXTURE_ANSWER 42

static inline void fixture_store(int64_t *p, int64_t v) { *p = v; }

#endif
