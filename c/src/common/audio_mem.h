#ifndef AUDIO_MEM_H
#define AUDIO_MEM_H

/* 统一前缀：audio_ + 模块前缀(mem_)
 * 顺序分配器（bump allocator / arena）。
 *
 * 设计目的：
 *   - 所有模块在 init 阶段从同一块连续内存中按固定顺序切分，运行期不再 malloc，
 *     避免长期运行产生内存碎片；
 *   - 分配地址按 AUDIO_MEM_ALIGN 对齐，满足 float/int32/simd 访问要求；
 *   - 不支持单块释放，deinit 时由调用方一次性回收整块内存池。 */

#include <stddef.h>
#include <stdint.h>

#define AUDIO_MEM_ALIGN 16u

typedef struct {
    uint8_t *base; /* 内存池起始地址；只用于计算偏移 */
    size_t size;   /* 内存池总字节数 */
    size_t used;   /* 已分配字节数（含对齐填充） */
} AudioArena;

/* 向上对齐到 align 的整数倍。align 必须为 2 的幂。 */
size_t audio_mem_align_up(size_t value, size_t align);

/* 初始化 arena。mem 必须按 AUDIO_MEM_ALIGN 对齐，size 为可用字节数。 */
void audio_arena_init(AudioArena *arena, void *mem, size_t size);

/* 从 arena 分配 bytes 字节，返回 16 字节对齐的地址。
 * bytes 为 0 时仅推进对齐指针，可用于让后续分配从对齐位置开始。
 * 空间不足返回 NULL，且不会修改 used。 */
void *audio_arena_alloc(AudioArena *arena, size_t bytes);

/* 查询已使用/剩余字节数，便于调试与断言（不改变 arena 状态）。 */
size_t audio_arena_used(const AudioArena *arena);
size_t audio_arena_remaining(const AudioArena *arena);

/* 把 used 重置为 0（仅重置游标，不清零内容，内存池仍归调用方所有）。 */
void audio_arena_reset(AudioArena *arena);

#endif
