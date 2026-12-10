#include "audio_mem.h"

#include <string.h>

size_t audio_mem_align_up(size_t value, size_t align) {
    if (align == 0) return value;
    return (value + align - 1u) & ~(align - 1u);
}

void audio_arena_init(AudioArena *arena, void *mem, size_t size) {
    if (!arena) return;
    arena->base = (uint8_t *)mem;
    arena->size = size;
    arena->used = 0;
}

void *audio_arena_alloc(AudioArena *arena, size_t bytes) {
    if (!arena) return NULL;
    size_t off = audio_mem_align_up(arena->used, AUDIO_MEM_ALIGN);
    if (off > arena->size || bytes > arena->size - off) return NULL;
    void *p = arena->base ? (void *)(arena->base + off) : NULL;
    arena->used = off + bytes;
    return p;
}

size_t audio_arena_used(const AudioArena *arena) {
    return arena ? arena->used : 0;
}

size_t audio_arena_remaining(const AudioArena *arena) {
    if (!arena || arena->used > arena->size) return 0;
    return arena->size - arena->used;
}

void audio_arena_reset(AudioArena *arena) {
    if (arena) arena->used = 0;
}
