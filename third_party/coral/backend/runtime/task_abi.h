#ifndef NCORAL_TASK_ABI_H_
#define NCORAL_TASK_ABI_H_
#include <stddef.h>
#include <stdint.h>

#define NC_KERNEL_ABI 2u
#define NC_KERNEL_ABI_V3 3u
#define NC_KERNEL_ABI_V4 4u
#define NC_KERNEL_ZVT 2u
#define NC_ARGS_ADDRESS 0x00010000u

/* Same kernel ABI for one or several cores. All pointers are device addresses.
 * A kernel may be invoked repeatedly for different logical programs on a core.
 * Across v2, v3, and v4: program_id[0..2] stays at byte offset 8 and grid[0..2]
 * stays at byte offset 20 so device coordinate lowering works unchanged. */
typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;

typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t binding_count, scalar_count, done;
  uint32_t bindings[8], scalars[12];
} NcKernelArgsV3;

typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t binding_count, scalar_count, done;
  uint32_t bindings_ptr, scalars_ptr;
} NcKernelArgsV4;

#if defined(__cplusplus)
#define NC_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NC_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define NC_STATIC_ASSERT(cond, msg)
#endif

NC_STATIC_ASSERT(sizeof(NcKernelArgs) == 68u, "unexpected ABI v2 size");
NC_STATIC_ASSERT(offsetof(NcKernelArgs, program_id) == 8u, "v2 program_id offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgs, grid) == 20u, "v2 grid offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgs, done) == 64u, "v2 done offset");

NC_STATIC_ASSERT(sizeof(NcKernelArgsV3) == 128u, "unexpected ABI v3 size");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV3, program_id) == 8u, "v3 program_id offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV3, grid) == 20u, "v3 grid offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV3, done) == 44u, "v3 done offset");

NC_STATIC_ASSERT(sizeof(NcKernelArgsV4) == 56u, "unexpected ABI v4 size");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV4, program_id) == 8u, "v4 program_id offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV4, grid) == 20u, "v4 grid offset");
NC_STATIC_ASSERT(offsetof(NcKernelArgsV4, done) == 44u, "v4 done offset");

static inline uint32_t nc_v4_binding(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->bindings_ptr;
  return table[index];
}

static inline uint32_t nc_v4_scalar(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->scalars_ptr;
  return table[index];
}
#endif
