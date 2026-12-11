/* Native C99 + POSIX pthreads kernels for raw-text Parquet decoding, BPE tokenization, and exact BFD packing. */

#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_1) || defined(NP_PART_3B)
#include <sys/mman.h>
#endif
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3B) || defined(NP_PART_7) || defined(NP_PART_8A) || defined(NP_PART_8B) || defined(NP_PART_9) || defined(NP_PART_10) || defined(NP_PART_11)
#include <pthread.h>
#endif
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3B) || defined(NP_PART_8B)
#include <fcntl.h>
#include <unistd.h>
#endif
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3B)
#include <sys/stat.h>
#endif
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_8B)
#include <errno.h>
#include <sys/uio.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__SSE2__) && defined(__x86_64__) && !defined(__CHAR_UNSIGNED__)
#define NP_HAVE_SSE2_VEC 1
typedef char np_v16qi __attribute__((vector_size(16)));
#define NP_V16(x) ((np_v16qi){ (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), \
                               (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x), (char)(x) })
#endif

#ifdef NP_SPLIT_BUILD
#define NP_INTERNAL __attribute__((visibility("hidden")))
#define NP_DATA_DECL extern __attribute__((visibility("hidden")))
#define NP_DATA_DEF __attribute__((visibility("hidden")))
#else
#define NP_INTERNAL static
#define NP_DATA_DECL static
#define NP_DATA_DEF static
#endif

/* =========================================================================
 * 1. Unicode 16.0 2-level table (4 bits/codepoint: bits 0..2 class, bit 3 NFC suspect)
 *    Classes: 0=P, 1=Ll, 2=Lu/Lt, 3=Lm/Lo, 4=M, 5=N, 6=WS, 7=NL
 * ========================================================================= */

#ifdef NP_SPLIT_BUILD
NP_DATA_DECL uint8_t g_ucd_idx[4352];
NP_DATA_DECL uint8_t *g_ucd_pages;
NP_DATA_DECL int g_ucd_ready;
NP_DATA_DECL uint8_t g_ascii_cls[128];
NP_DATA_DECL uint8_t g_is_ascii_letter[256];
NP_DATA_DECL uint8_t g_is_ascii_lower[256];
NP_DATA_DECL uint8_t g_is_ascii_upper[256];
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_1)
NP_DATA_DEF uint8_t g_ucd_idx[4352];
NP_DATA_DEF uint8_t *g_ucd_pages = NULL;
NP_DATA_DEF int g_ucd_ready = 0;
NP_DATA_DEF uint8_t g_ascii_cls[128];
NP_DATA_DEF uint8_t g_is_ascii_letter[256];
NP_DATA_DEF uint8_t g_is_ascii_lower[256];
NP_DATA_DEF uint8_t g_is_ascii_upper[256];
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5Q) || defined(NP_PART_5O) || defined(NP_PART_5G)
static const uint64_t g_mask0[16] = {
    0ULL,
    0xFFULL,
    0xFFFFULL,
    0xFFFFFFULL,
    0xFFFFFFFFULL,
    0xFFFFFFFFFFULL,
    0xFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFULL,
    ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL,
};
static const uint64_t g_mask1[16] = {
    0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL,
    0ULL,
    0xFFULL,
    0xFFFFULL,
    0xFFFFFFULL,
    0xFFFFFFFFULL,
    0xFFFFFFFFFFULL,
    0xFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFULL,
};
#endif

NP_INTERNAL void *np_alloc_huge(size_t nbytes);
NP_INTERNAL int append_non_ascii_window(
    const uint8_t *s, size_t sl, uint8_t **buf_p, size_t *pos_p, size_t *cap_p
);
#define NP_CHK_THREAD_JOIN(tids, created) do { for (int32_t _j = 0; _j < (created); _j++) pthread_join((tids)[_j], NULL); } while (0)

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_1)
NP_INTERNAL void *np_alloc_huge(size_t nbytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *p = NULL;
        if (posix_memalign(&p, (2u << 20), nbytes) == 0 && p != NULL) {
            madvise(p, nbytes, MADV_HUGEPAGE);
            return p;
        }
    }
#endif
    return malloc(nbytes);
}

void native_init_ucd(const uint8_t *idx4352, const uint8_t *pages, int n_pages) {
    memcpy(g_ucd_idx, idx4352, 4352);
    size_t sz = (size_t)n_pages * 128u;
    uint8_t *copy = (uint8_t *)malloc(sz);
    if (!copy) return;
    memcpy(copy, pages, sz);
    free(g_ucd_pages);
    g_ucd_pages = copy;
    memset(g_is_ascii_letter, 0, sizeof(g_is_ascii_letter));
    memset(g_is_ascii_lower, 0, sizeof(g_is_ascii_lower));
    memset(g_is_ascii_upper, 0, sizeof(g_is_ascii_upper));
    for (int cp = 0; cp < 128; cp++) {
        uint8_t pid = g_ucd_idx[0];
        uint8_t b = g_ucd_pages[(size_t)pid * 128u + (cp >> 1)];
        uint8_t cls = (cp & 1) ? ((b >> 4) & 7u) : (b & 7u);
        g_ascii_cls[cp] = cls;
        if (cls >= 1u && cls <= 3u) g_is_ascii_letter[cp] = 1u;
        if (cp >= 'a' && cp <= 'z') g_is_ascii_lower[cp] = 1u;
        if (cp >= 'A' && cp <= 'Z') g_is_ascii_upper[cp] = 1u;
    }
    g_ucd_ready = 1;
}

void native_free(void *ptr) {
    free(ptr);
}
#endif

static inline uint8_t ucd_get_raw(uint32_t cp) {
    if (cp >= 0x110000u) return 0;
    uint8_t pid = g_ucd_idx[cp >> 8];
    uint8_t off = (uint8_t)(cp & 0xFFu);
    uint8_t b = g_ucd_pages[(size_t)pid * 128u + (off >> 1)];
    return (off & 1u) ? (b >> 4) : (b & 0x0Fu);
}

static inline uint32_t utf8_decode(const uint8_t *s, size_t len, size_t *step) {
    uint8_t c0 = s[0];
    if (c0 < 0x80u) {
        *step = 1;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2) {
        *step = 2;
        return ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
    }
    if ((c0 & 0xF0u) == 0xE0u && len >= 3) {
        *step = 3;
        return ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
    }
    if ((c0 & 0xF8u) == 0xF0u && len >= 4) {
        *step = 4;
        return ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
               ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
    }
    *step = 1;
    return 0xFFFDu;
}

static inline uint8_t char_cls_at(const uint8_t *s, size_t len, size_t *step, int *nfc_flag) {
    uint8_t c0 = s[0];
    if (__builtin_expect(c0 < 0x80u, 1)) {
        *step = 1;
        return g_ascii_cls[c0];
    }
    uint32_t cp = utf8_decode(s, len, step);
    uint8_t raw = ucd_get_raw(cp);
    if (__builtin_expect(raw & 8u, 0)) *nfc_flag = 1;
    return raw & 7u;
}

/* =========================================================================
 * 2. Fast C99 Snappy Decompressor (16-byte wild copies) + Parquet Decoders
 * ========================================================================= */

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline void copy_64(uint8_t *dst, const uint8_t *src) {
    uint64_t v;
    memcpy(&v, src, 8);
    memcpy(dst, &v, 8);
}

static inline void copy_128(uint8_t *dst, const uint8_t *src) {
    uint64_t v0, v1;
    memcpy(&v0, src, 8);
    memcpy(&v1, src + 8, 8);
    memcpy(dst, &v0, 8);
    memcpy(dst + 8, &v1, 8);
}

typedef struct {
    int64_t dpos;
    int32_t csz;
    int32_t usz;
    int32_t ptype;
    int32_t enc;
    int32_t n_vals;
    int32_t codec; /* 0=UNCOMPRESSED, 1=SNAPPY */
    int32_t is_opt;
    int32_t rg_idx;
} PqPageDesc;

typedef struct {
    uint8_t *raw;
    uint32_t *offs;
    uint32_t *lens;
    int32_t n_vals;
} PqDict;

NP_INTERNAL int snappy_decompress_buf(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len);
NP_INTERNAL int decode_rle_bitpacked_u32(
    const uint8_t *buf, size_t len, int bit_width, int32_t count, uint32_t *out, uint32_t max_valid
);
NP_INTERNAL int decode_dict_page(const uint8_t *file_data, const PqPageDesc *pg, PqDict *dict);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_1)
/* Append ONLY NFC-relevant UTF-8 runs (codepoints with NFC_QC!=YES or CCC!=0, i.e. (raw&8)||(raw&7)==4,
 * plus 1 immediately preceding UTF-8 codepoint) separated by '\n', plus trailing '\n'.
 * Exhaustively verified over all 1,114,112 Unicode 16.0 codepoints: 100% NFC-check equivalent, ~150x smaller! */
NP_INTERNAL int append_non_ascii_window(
    const uint8_t *s, size_t sl, uint8_t **buf_p, size_t *pos_p, size_t *cap_p
) {
    size_t pos = 0u;
    size_t prev_cp_start = 0u;
    size_t emitted_end = 0u;
    int has_emitted = 0;
    uint8_t *buf = *buf_p;
    size_t bpos = *pos_p;
    size_t cap = *cap_p;

    while (pos < sl) {
        if (__builtin_expect(s[pos] < 0x80u, 1)) {
            prev_cp_start = pos;
            pos++;
            continue;
        }
        size_t cp_start = pos;
        size_t step = 1u;
        uint32_t cp = utf8_decode(s + pos, sl - pos, &step);
        uint8_t raw = ucd_get_raw(cp);
        if (__builtin_expect((raw & 8u) == 0u && (raw & 7u) != 4u, 1)) {
            prev_cp_start = cp_start;
            pos += step;
            continue;
        }
        size_t w0 = (cp_start > 0u) ? prev_cp_start : 0u;
        if (has_emitted && w0 < emitted_end) w0 = emitted_end;
        size_t w1 = cp_start + step;
        while (w1 < sl && s[w1] >= 0x80u) {
            size_t st2 = 1u;
            uint32_t cp2 = utf8_decode(s + w1, sl - w1, &st2);
            uint8_t r2 = ucd_get_raw(cp2);
            if ((r2 & 8u) == 0u && (r2 & 7u) != 4u) break;
            w1 += st2;
        }
        size_t sep = (has_emitted && w0 > emitted_end) ? 1u : 0u;
        size_t add = (w1 - w0) + sep + 1u;
        if (bpos + add > cap) {
            cap = (bpos + add) * 2u + 4096u;
            uint8_t *nb = (uint8_t *)realloc(buf, cap);
            if (!nb) return -1;
            buf = nb;
        }
        if (sep) buf[bpos++] = '\n';
        memcpy(buf + bpos, s + w0, w1 - w0);
        bpos += (w1 - w0);
        emitted_end = w1;
        has_emitted = 1;
        prev_cp_start = cp_start;
        pos = w1;
    }
    if (bpos + 1u > cap) {
        cap = (bpos + 1u) * 2u + 4096u;
        uint8_t *nb = (uint8_t *)realloc(buf, cap);
        if (!nb) return -1;
        buf = nb;
    }
    buf[bpos++] = '\n';
    *buf_p = buf;
    *pos_p = bpos;
    *cap_p = cap;
    return 0;
}

/* Scratch buffer MUST have at least expected_len + 32 bytes allocated! */
NP_INTERNAL int snappy_decompress_buf(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len) {
    const uint8_t *ip = src;
    const uint8_t *ip_end = src + src_len;
    uint64_t ulen = 0;
    unsigned shift = 0;
    while (1) {
        if (ip >= ip_end || shift > 35) return -1;
        uint8_t b = *ip++;
        ulen |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) break;
        shift += 7;
    }
    if (ulen != expected_len) return -2;

    uint8_t *op = dst;
    uint8_t *op_end = dst + expected_len;
    const uint8_t *ip_fast_end = (src_len > 20u) ? (ip_end - 20u) : ip;

    while (ip < ip_end) {
        uint8_t tag = *ip++;
        uint32_t type = tag & 3u;
        if (type == 0u) {
            size_t len = (size_t)(tag >> 2) + 1u;
            if (__builtin_expect(len <= 16u && ip < ip_fast_end && (size_t)(op_end - op) >= len, 1)) {
                copy_128(op, ip);
                ip += len;
                op += len;
                continue;
            }
            if (len > 60u) {
                size_t extra = len - 60u;
                if ((size_t)(ip_end - ip) < extra) return -3;
                len = 0;
                for (size_t k = 0; k < extra; k++) len |= (size_t)ip[k] << (8u * k);
                len += 1u;
                ip += extra;
            }
            if ((size_t)(ip_end - ip) < len || (size_t)(op_end - op) < len) return -4;
            memcpy(op, ip, len);
            ip += len;
            op += len;
        } else {
            size_t len, offset;
            if (type == 1u) {
                if (ip >= ip_end) return -5;
                len = (size_t)((tag >> 2) & 7u) + 4u;
                offset = ((size_t)(tag & 0xE0u) << 3) | (size_t)(*ip++);
            } else if (type == 2u) {
                if ((size_t)(ip_end - ip) < 2u) return -6;
                len = (size_t)(tag >> 2) + 1u;
                offset = (size_t)read_u16_le(ip);
                ip += 2;
            } else {
                if ((size_t)(ip_end - ip) < 4u) return -7;
                len = (size_t)(tag >> 2) + 1u;
                offset = (size_t)read_u32_le(ip);
                ip += 4;
            }
            if (offset == 0u || offset > (size_t)(op - dst) || (size_t)(op_end - op) < len) return -8;
            const uint8_t *ref = op - offset;
            if (__builtin_expect(offset >= 16u && len <= 16u, 1)) {
                copy_128(op, ref);
                op += len;
            } else if (__builtin_expect(offset >= 8u, 1)) {
                size_t rem = len;
                while (rem >= 8u) {
                    copy_64(op, ref);
                    op += 8;
                    ref += 8;
                    rem -= 8;
                }
                if (rem > 0u) {
                    copy_64(op, ref);
                    op += rem;
                }
            } else {
                for (size_t k = 0; k < len; k++) op[k] = ref[k];
                op += len;
            }
        }
    }
    return (op == op_end) ? 0 : -9;
}

NP_INTERNAL int decode_rle_bitpacked_u32(
    const uint8_t *buf, size_t len, int bit_width, int32_t count, uint32_t *out, uint32_t max_valid
) {
    if (bit_width < 0 || bit_width > 32) return -1;
    if (bit_width == 0) {
        if (count > 0 && max_valid == 0) return -2;
        memset(out, 0, (size_t)count * sizeof(uint32_t));
        return 0;
    }
    size_t pos = 0;
    int32_t written = 0;
    uint64_t mask = (bit_width == 32) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    int byte_width = (bit_width + 7) >> 3;
    while (written < count) {
        uint64_t hdr = 0;
        unsigned shift = 0;
        while (1) {
            if (pos >= len || shift > 63) return -3;
            uint8_t b = buf[pos++];
            hdr |= (uint64_t)(b & 0x7Fu) << shift;
            if (!(b & 0x80u)) break;
            shift += 7;
        }
        if (hdr <= 1ULL) return -4;
        if (hdr & 1ULL) {
            uint64_t n_groups = hdr >> 1;
            uint64_t n_bytes = n_groups * (uint64_t)bit_width;
            if (n_bytes > len - pos) return -5;
            uint64_t total_vals = n_groups * 8ULL;
            int32_t take = (total_vals < (uint64_t)(count - written)) ? (int32_t)total_vals : (count - written);
            uint64_t bit_buf = 0;
            int bits_in_buf = 0;
            size_t p = pos;
            size_t p_end = pos + (size_t)n_bytes;
            for (int32_t k = 0; k < take; k++) {
                while (bits_in_buf < bit_width && p < p_end) {
                    bit_buf |= ((uint64_t)buf[p++]) << bits_in_buf;
                    bits_in_buf += 8;
                }
                uint32_t val = (uint32_t)(bit_buf & mask);
                if (val >= max_valid) return -6;
                out[written++] = val;
                bit_buf >>= bit_width;
                bits_in_buf -= bit_width;
            }
            pos = p_end;
        } else {
            uint64_t run_len = hdr >> 1;
            if ((size_t)byte_width > len - pos) return -7;
            uint32_t val = 0;
            for (int b = 0; b < byte_width; b++) val |= ((uint32_t)buf[pos++]) << (8 * b);
            if (val >= max_valid) return -8;
            int32_t take = (run_len < (uint64_t)(count - written)) ? (int32_t)run_len : (count - written);
            for (int32_t k = 0; k < take; k++) out[written++] = val;
        }
    }
    return 0;
}

NP_INTERNAL int decode_dict_page(const uint8_t *file_data, const PqPageDesc *pg, PqDict *dict) {
    uint8_t *raw = (uint8_t *)malloc((size_t)pg->usz + 32u);
    if (!raw) return -1;
    if (pg->codec == 0) {
        if (pg->csz != pg->usz) { free(raw); return -2; }
        memcpy(raw, file_data + pg->dpos, (size_t)pg->usz);
    } else if (pg->codec == 1) {
        if (snappy_decompress_buf(file_data + pg->dpos, (size_t)pg->csz, raw, (size_t)pg->usz) != 0) {
            free(raw); return -3;
        }
    } else {
        free(raw); return -4;
    }
    uint32_t *offs = (uint32_t *)malloc((size_t)pg->n_vals * sizeof(uint32_t));
    uint32_t *lens = (uint32_t *)malloc((size_t)pg->n_vals * sizeof(uint32_t));
    if (!offs || !lens) { free(raw); free(offs); free(lens); return -5; }
    size_t pos = 0;
    size_t raw_len = (size_t)pg->usz;
    for (int32_t i = 0; i < pg->n_vals; i++) {
        if (pos + 4u > raw_len) { free(raw); free(offs); free(lens); return -6; }
        uint32_t sl = read_u32_le(raw + pos);
        pos += 4u;
        if (sl > raw_len - pos) { free(raw); free(offs); free(lens); return -7; }
        offs[i] = (uint32_t)pos;
        lens[i] = sl;
        pos += sl;
    }
    if (pos != raw_len) { free(raw); free(offs); free(lens); return -8; }
    dict->raw = raw; dict->offs = offs; dict->lens = lens; dict->n_vals = pg->n_vals;
    return 0;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_9)
typedef struct {
    void *offs_ptr;
    void *data_ptr;
    int64_t n_rows;
    int64_t data_bytes;
    int32_t has_empty;
    int32_t err;
} ArrowStrChunkOut;

typedef struct {
    const uint8_t *file_data;
    const PqPageDesc *pages;
    const PqDict *dicts;
    int32_t n_rgs;
    int32_t p_start;
    int32_t p_end;
    int32_t is_large;
    ArrowStrChunkOut *out;
} PqDecodeWorkerArgs;

static void *pq_decode_worker(void *arg) {
    PqDecodeWorkerArgs *a = (PqDecodeWorkerArgs *)arg;
    ArrowStrChunkOut *out = a->out;
    out->err = 0;
    out->has_empty = 0;
    int64_t total_rows = 0;
    int64_t max_bytes = 0;
    size_t max_page_usz = 0;
    int32_t max_page_vals = 0;

    for (int32_t p = a->p_start; p < a->p_end; p++) {
        const PqPageDesc *pg = &a->pages[p];
        if (pg->ptype != 0) continue;
        total_rows += pg->n_vals;
        if ((size_t)pg->usz > max_page_usz) max_page_usz = (size_t)pg->usz;
        if (pg->n_vals > max_page_vals) max_page_vals = pg->n_vals;
        max_bytes += pg->usz;
    }

    size_t off_elem = a->is_large ? sizeof(int64_t) : sizeof(int32_t);
    void *offs_buf = malloc((size_t)(total_rows + 1) * off_elem);
    size_t data_cap = (size_t)max_bytes + 64u;
    uint8_t *data_buf = (uint8_t *)np_alloc_huge(data_cap);
    uint8_t *scratch = (uint8_t *)malloc(max_page_usz + 64u);
    uint32_t *idx_buf = max_page_vals > 0 ? (uint32_t *)malloc((size_t)max_page_vals * sizeof(uint32_t)) : NULL;
    if (!offs_buf || !data_buf || !scratch || (max_page_vals > 0 && !idx_buf)) {
        free(offs_buf); free(data_buf); free(scratch); free(idx_buf);
        out->err = -10;
        return NULL;
    }

    int32_t *offs32 = (int32_t *)offs_buf;
    int64_t *offs64 = (int64_t *)offs_buf;
    if (a->is_large) offs64[0] = 0; else offs32[0] = 0;

    int64_t row_pos = 0;
    size_t byte_pos = 0;
    int32_t has_empty = 0;

    for (int32_t p = a->p_start; p < a->p_end; p++) {
        const PqPageDesc *pg = &a->pages[p];
        if (pg->ptype != 0) continue;
        const uint8_t *raw;
        if (pg->codec == 0) {
            if (pg->csz != pg->usz) { out->err = -11; goto fail; }
            raw = a->file_data + pg->dpos;
        } else if (pg->codec == 1) {
            if (snappy_decompress_buf(a->file_data + pg->dpos, (size_t)pg->csz, scratch, (size_t)pg->usz) != 0) {
                out->err = -12; goto fail;
            }
            raw = scratch;
        } else {
            out->err = -13; goto fail;
        }

        size_t raw_len = (size_t)pg->usz;
        size_t body_off = 0;
        if (pg->is_opt) {
            if (raw_len < 4u) { out->err = -14; goto fail; }
            body_off = 4u + (size_t)read_u32_le(raw);
            if (body_off > raw_len) { out->err = -15; goto fail; }
        }

        if (pg->enc == 0) {
            size_t pos = body_off;
            for (int32_t i = 0; i < pg->n_vals; i++) {
                if (pos + 4u > raw_len) { out->err = -16; goto fail; }
                uint32_t sl = read_u32_le(raw + pos);
                pos += 4u;
                if (sl > raw_len - pos) { out->err = -17; goto fail; }
                if (sl == 0u) has_empty = 1;
                if (byte_pos + sl > data_cap) {
                    size_t new_cap = (byte_pos + sl) * 2u + 4096u;
                    uint8_t *nb = (uint8_t *)realloc(data_buf, new_cap);
                    if (!nb) { out->err = -18; goto fail; }
                    data_buf = nb; data_cap = new_cap;
                }
                if (sl > 0u) memcpy(data_buf + byte_pos, raw + pos, sl);
                byte_pos += sl;
                pos += sl;
                row_pos++;
                if (a->is_large) offs64[row_pos] = (int64_t)byte_pos;
                else {
                    if (byte_pos >= 0x7FFFFFFFu) { out->err = -19; goto fail; }
                    offs32[row_pos] = (int32_t)byte_pos;
                }
            }
            if (pos != raw_len) { out->err = -20; goto fail; }
        } else {
            if (pg->rg_idx < 0 || pg->rg_idx >= a->n_rgs || !a->dicts[pg->rg_idx].raw || body_off >= raw_len) {
                out->err = -21; goto fail;
            }
            const PqDict *d = &a->dicts[pg->rg_idx];
            int bw = raw[body_off];
            if (decode_rle_bitpacked_u32(
                    raw + body_off + 1u, raw_len - body_off - 1u, bw, pg->n_vals, idx_buf, (uint32_t)d->n_vals
                ) != 0) {
                out->err = -22; goto fail;
            }
            size_t page_bytes = 0;
            for (int32_t i = 0; i < pg->n_vals; i++) page_bytes += d->lens[idx_buf[i]];
            if (byte_pos + page_bytes > data_cap) {
                size_t new_cap = (byte_pos + page_bytes) * 2u + 4096u;
                uint8_t *nb = (uint8_t *)realloc(data_buf, new_cap);
                if (!nb) { out->err = -23; goto fail; }
                data_buf = nb; data_cap = new_cap;
            }
            for (int32_t i = 0; i < pg->n_vals; i++) {
                uint32_t di = idx_buf[i];
                uint32_t sl = d->lens[di];
                if (sl == 0u) has_empty = 1;
                if (sl > 0u) memcpy(data_buf + byte_pos, d->raw + d->offs[di], sl);
                byte_pos += sl;
                row_pos++;
                if (a->is_large) offs64[row_pos] = (int64_t)byte_pos;
                else {
                    if (byte_pos >= 0x7FFFFFFFu) { out->err = -24; goto fail; }
                    offs32[row_pos] = (int32_t)byte_pos;
                }
            }
        }
    }

    free(scratch); free(idx_buf);
    out->offs_ptr = offs_buf; out->data_ptr = data_buf;
    out->n_rows = row_pos; out->data_bytes = (int64_t)byte_pos; out->has_empty = has_empty;
    return NULL;

fail:
    free(offs_buf); free(data_buf); free(scratch); free(idx_buf);
    out->offs_ptr = NULL; out->data_ptr = NULL;
    return NULL;
}

int32_t pq_decode_text_chunks(
    const uint8_t *file_data,
    const PqPageDesc *pages,
    int32_t n_pages,
    int32_t n_rgs,
    int32_t is_large,
    int32_t n_threads,
    ArrowStrChunkOut *chunks_out,
    int32_t *out_n_chunks
) {
    if (n_pages <= 0 || n_rgs <= 0 || n_threads < 1) return -1;
    PqDict *dicts = (PqDict *)calloc((size_t)n_rgs, sizeof(PqDict));
    if (!dicts) return -2;

    int32_t n_data_pages = 0;
    for (int32_t p = 0; p < n_pages; p++) {
        if (pages[p].ptype == 2) {
            int32_t rg = pages[p].rg_idx;
            if (rg < 0 || rg >= n_rgs || dicts[rg].raw != NULL) goto fail_dicts;
            if (decode_dict_page(file_data, &pages[p], &dicts[rg]) != 0) goto fail_dicts;
        } else if (pages[p].ptype == 0) {
            n_data_pages++;
        }
    }
    if (n_data_pages == 0) {
        *out_n_chunks = 0;
        for (int32_t r = 0; r < n_rgs; r++) { free(dicts[r].raw); free(dicts[r].offs); free(dicts[r].lens); }
        free(dicts);
        return 0;
    }

    int32_t n_workers = (n_threads < n_data_pages) ? n_threads : n_data_pages;
    if (n_workers > 128) n_workers = 128;

    int32_t *data_idx = (int32_t *)malloc((size_t)n_data_pages * sizeof(int32_t));
    if (!data_idx) goto fail_dicts;
    int32_t di = 0;
    for (int32_t p = 0; p < n_pages; p++) {
        if (pages[p].ptype == 0) data_idx[di++] = p;
    }

    pthread_t tids[128];
    PqDecodeWorkerArgs wargs[128];
    /* Partition contiguous data pages by equal uncompressed byte volume to eliminate tail skew. */
    uint64_t total_usz = 0u;
    for (int32_t i = 0; i < n_data_pages; i++) total_usz += (uint64_t)pages[data_idx[i]].usz;
    int32_t cur = 0;
    uint64_t acc_usz = 0u;
    int32_t active_w = 0;
    for (int32_t w = 0; w < n_workers && cur < n_data_pages; w++) {
        int32_t ps = data_idx[cur];
        int32_t pe;
        if (w == n_workers - 1) {
            cur = n_data_pages;
            pe = n_pages;
        } else {
            uint64_t target = (total_usz * (uint64_t)(w + 1)) / (uint64_t)n_workers;
            int32_t min_left = (n_workers - 1) - w;
            int32_t max_end = n_data_pages - min_left;
            int32_t next_cur = cur + 1;
            acc_usz += (uint64_t)pages[data_idx[cur]].usz;
            while (next_cur < max_end && acc_usz + ((uint64_t)pages[data_idx[next_cur]].usz >> 1) < target) {
                acc_usz += (uint64_t)pages[data_idx[next_cur]].usz;
                next_cur++;
            }
            cur = next_cur;
            pe = (cur < n_data_pages) ? data_idx[cur] : n_pages;
        }
        wargs[active_w].file_data = file_data; wargs[active_w].pages = pages; wargs[active_w].dicts = dicts;
        wargs[active_w].n_rgs = n_rgs; wargs[active_w].p_start = ps; wargs[active_w].p_end = pe;
        wargs[active_w].is_large = is_large; wargs[active_w].out = &chunks_out[active_w];
        active_w++;
    }
    n_workers = active_w;
    for (int32_t w = 0; w < n_workers; w++) {
        if (n_workers == 1) pq_decode_worker(&wargs[w]);
        else if (pthread_create(&tids[w], NULL, pq_decode_worker, &wargs[w]) != 0) {
            for (int32_t j = 0; j < w; j++) pthread_join(tids[j], NULL);
            free(data_idx); goto fail_dicts;
        }
    }
    if (n_workers > 1) {
        for (int32_t w = 0; w < n_workers; w++) pthread_join(tids[w], NULL);
    }

    int32_t err = 0;
    for (int32_t w = 0; w < n_workers; w++) if (chunks_out[w].err != 0) err = chunks_out[w].err;
    if (err != 0) {
        for (int32_t w = 0; w < n_workers; w++) {
            free(chunks_out[w].offs_ptr); free(chunks_out[w].data_ptr);
            chunks_out[w].offs_ptr = NULL; chunks_out[w].data_ptr = NULL;
        }
    }
    free(data_idx);
    for (int32_t r = 0; r < n_rgs; r++) { free(dicts[r].raw); free(dicts[r].offs); free(dicts[r].lens); }
    free(dicts);
    *out_n_chunks = n_workers;
    return err;

fail_dicts:
    for (int32_t r = 0; r < n_rgs; r++) { free(dicts[r].raw); free(dicts[r].offs); free(dicts[r].lens); }
    free(dicts);
    return -99;
}
#endif

/* =========================================================================
 * 3. Fast C99 Parallel BPE Model Loader & Exact Tokenizer Engine
 * ========================================================================= */

#define PRETOK_QWEN3  1
#define PRETOK_O200K  2
#define PRETOK_TEKKEN 3
#define PRETOK_LLAMA3 4
#define PRETOK_GEMMA4 5

#define NORM_NONE            0
#define NORM_NFC             1
#define NORM_SPACE_METASPACE 2

static inline uint64_t hash_bytes64(const uint8_t *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
    while (n >= 8u) {
        uint64_t v;
        memcpy(&v, p, 8);
        h ^= v;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        p += 8;
        n -= 8;
    }
    if (n > 0u) {
        uint64_t v = 0;
        for (size_t i = 0; i < n; i++) v |= ((uint64_t)p[i]) << (8u * i);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (h <= 1ULL) ? 2ULL : h;
}

static inline uint64_t hash_u64(uint64_t k) {
    k ^= k >> 30;
    k *= 0xBF58476D1CE4E5B9ULL;
    k ^= k >> 27;
    k *= 0x94D049BB133111EBULL;
    k ^= k >> 31;
    return k;
}

/* Compact 16-byte VocabSlot (4 slots per cache line -> 4 MB total for Qwen3!) */
typedef struct {
    uint64_t hash;     /* 0 = empty */
    uint32_t off_len;  /* bits 0..23: str_off (< 16 MB); bits 24..31: len (<= 255) */
    uint32_t id;
} VocabSlot;

typedef struct {
    uint64_t key; /* UINT64_MAX = empty; ((uint64_t)idA << 32) | idB */
    uint64_t val; /* ((uint64_t)rank << 32) | merged_id */
} MergeSlot;

typedef struct {
    uint32_t off;
    uint32_t len;
    uint32_t id;
} AddedTok;

/* Shared lock-free L3 OOV cache (write-once slots, 0=empty, 1=claiming, >=2=published hash; 4-probe) */
#define OOV_HT_BITS 19
#define OOV_HT_SIZE (1u << OOV_HT_BITS)
#define OOV_HT_MASK (OOV_HT_SIZE - 1u)
#define OOV_STR_CAP (16u << 20) /* 16 MB -> fits in 24 bits (0xFFFFFF), slen<=64 fits in 8 bits */
#define OOV_TOK_CAP (4u << 20)  /* 4M tokens -> fits in 22 bits (0x3FFFFF), tcnt<=64 fits in 10 bits */

typedef struct {
    uint64_t hash;
    uint32_t str_meta; /* (slen << 24) | soff */
    uint32_t tok_meta; /* (tcnt << 22) | toff */
} OovSlot;

typedef struct {
    int32_t pretok_kind;
    int32_t norm_kind;
    int32_t is_raw_utf8;
    int32_t ignore_merges;
    int32_t vocab_size;
    int32_t byte_to_id[256];
    int32_t byte_fallback_id[256];
    uint8_t sp_no_split[256];
    int32_t sp_barrier_invalid;

    uint8_t *vocab_arena;
    size_t vocab_arena_len;
    VocabSlot *vocab_ht;
    uint32_t vocab_mask;
    /* Lazy per-token self-consistency state: 0=unknown, 1=bpe(tok)==[id], 2=differs */
    uint8_t *vocab_state;

    MergeSlot *merge_ht;
    uint32_t merge_mask;
    /* Pre-computed 128 KB L2-hot initial pair merge table for ASCII bytes (0..127 x 0..127) */
    uint64_t *ascii_pair;

    /* Shared wait-free OOV cache across worker threads */
    OovSlot *oov_ht;
    uint8_t *oov_str_arena;
    int32_t *oov_tok_arena;
    size_t *oov_pos; /* [0]=str_pos, [1]=tok_pos */

    uint8_t *added_arena;
    AddedTok *added_toks;
    int32_t n_added;
    uint8_t added_first[256];
    int32_t added_bkt_start[256];
    int32_t added_bkt_count[256];
    int32_t single_added_fb; /* >=0 if all added tokens share 1 first byte, else -1 */
    int32_t added_n_fb;      /* number of distinct first bytes across added tokens */
    uint8_t added_fbs[4];    /* exact first bytes when 1 <= added_n_fb <= 4 */
} BpeModel;

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t id;
} ParsedVocabItem;

typedef struct {
    const uint8_t *start;
    const uint8_t *end;
    uint8_t *arena;
    size_t arena_len;
    size_t arena_base;
    ParsedVocabItem *items;
    size_t n_items;
    int32_t max_id;
    BpeModel *model;
    int32_t err;
} VocabParseSlice;

typedef struct {
    const uint8_t *start;
    const uint8_t *end;
    int32_t is_pair_array;
    uint32_t count;
    uint32_t rank_base;
    BpeModel *model;
    int32_t err;
} MergeSlice;

typedef struct {
    const char *name;
    size_t nlen;
    const uint8_t *s;
    const uint8_t *e;
} JsonFieldSlot;

static inline int32_t vocab_lookup(const BpeModel *m, const uint8_t *raw, uint32_t len, uint64_t h) {
    if (len > 255u) return -1;
    uint32_t mask = m->vocab_mask;
    uint32_t idx = (uint32_t)h & mask;
    while (1) {
        const VocabSlot *s = &m->vocab_ht[idx];
        uint64_t sh = s->hash;
        if (sh == 0ULL) return -1;
        if (sh == h) {
            uint32_t ol = s->off_len;
            if ((ol >> 24) == len && memcmp(m->vocab_arena + (ol & 0xFFFFFFu), raw, len) == 0) {
                return (int32_t)s->id;
            }
        }
        idx = (idx + 1u) & mask;
    }
}

static inline uint64_t merge_lookup(const BpeModel *m, uint32_t id_a, uint32_t id_b) {
    uint64_t key = ((uint64_t)id_a << 32) | (uint64_t)id_b;
    uint32_t mask = m->merge_mask;
    uint32_t idx = (uint32_t)hash_u64(key) & mask;
    while (1) {
        const MergeSlot *s = &m->merge_ht[idx];
        uint64_t sk = s->key;
        if (sk == UINT64_MAX) return UINT64_MAX;
        if (sk == key) return s->val;
        idx = (idx + 1u) & mask;
    }
}

static inline const uint8_t *skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    return p;
}

NP_INTERNAL void init_u2b(void);
NP_INTERNAL int json_parse_string(const uint8_t **pp, const uint8_t *end, uint8_t *dst, size_t max_dst);
NP_INTERNAL int bytelevel_utf8_to_raw(const uint8_t *utf8, int len, uint8_t *raw_out, size_t max_out);
NP_INTERNAL const uint8_t *skip_json_value(const uint8_t *p, const uint8_t *end);
NP_INTERNAL int json_find_key(
    const uint8_t *obj_start, const uint8_t *obj_end, const char *key,
    const uint8_t **out_s, const uint8_t **out_e
);
NP_INTERNAL int json_scan_fields(
    const uint8_t *obj_s, const uint8_t *obj_e, JsonFieldSlot *slots, int n_slots, int lazy_key_idx
);
typedef struct {
    MergeSlot *base;
    size_t n_slots;
} MergeZeroSlice;

NP_INTERNAL void *vocab_parse_worker(void *arg);
NP_INTERNAL void *vocab_insert_worker(void *arg);
NP_INTERNAL void *merge_count_worker(void *arg);
NP_INTERNAL void *merge_zero_worker(void *arg);
NP_INTERNAL void *merge_insert_worker(void *arg);
NP_INTERNAL void init_ascii_pair_table(BpeModel *m);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_2A)
static int16_t g_u2b[512];
static int g_u2b_ready = 0;

NP_INTERNAL void init_u2b(void) {
    if (g_u2b_ready) return;
    for (int i = 0; i < 512; i++) g_u2b[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            g_u2b[b] = (int16_t)b;
        } else {
            g_u2b[256 + n] = (int16_t)b;
            n++;
        }
    }
    g_u2b_ready = 1;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline int utf8_encode_cp(uint32_t cp, uint8_t *dst) {
    if (cp < 0x80u) { dst[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800u) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    dst[0] = (uint8_t)(0xF0u | (cp >> 18));
    dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

NP_INTERNAL int json_parse_string(const uint8_t **pp, const uint8_t *end, uint8_t *dst, size_t max_dst) {
    const uint8_t *p = *pp;
    size_t out = 0;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') { *pp = p; return (int)out; }
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t esc = *p++;
            if (esc == '"' || esc == '\\' || esc == '/') {
                if (out >= max_dst) return -1;
                dst[out++] = esc;
            } else if (esc == 'n') { if (out >= max_dst) return -1; dst[out++] = '\n'; }
            else if (esc == 'r') { if (out >= max_dst) return -1; dst[out++] = '\r'; }
            else if (esc == 't') { if (out >= max_dst) return -1; dst[out++] = '\t'; }
            else if (esc == 'b') { if (out >= max_dst) return -1; dst[out++] = '\b'; }
            else if (esc == 'f') { if (out >= max_dst) return -1; dst[out++] = '\f'; }
            else if (esc == 'u') {
                if ((size_t)(end - p) < 4u) return -1;
                int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
                if ((h0 | h1 | h2 | h3) < 0) return -1;
                uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && (size_t)(end - p) >= 6u && p[0] == '\\' && p[1] == 'u') {
                    int l0 = hex_val(p[2]), l1 = hex_val(p[3]), l2 = hex_val(p[4]), l3 = hex_val(p[5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            p += 6;
                        }
                    }
                }
                if (out + 4u > max_dst) return -1;
                out += (size_t)utf8_encode_cp(cp, dst + out);
            } else return -1;
        } else {
            if (out >= max_dst) return -1;
            dst[out++] = c;
        }
    }
    return -1;
}

NP_INTERNAL int bytelevel_utf8_to_raw(const uint8_t *utf8, int len, uint8_t *raw_out, size_t max_out) {
    int pos = 0;
    size_t out = 0;
    while (pos < len) {
        size_t step = 0;
        uint32_t cp = utf8_decode(utf8 + pos, (size_t)(len - pos), &step);
        pos += (int)step;
        if (cp >= 512u || g_u2b[cp] < 0) return -1;
        if (out >= max_out) return -1;
        raw_out[out++] = (uint8_t)g_u2b[cp];
    }
    return (int)out;
}

static inline const uint8_t *skip_json_string_body(const uint8_t *p, const uint8_t *end) {
#ifdef NP_HAVE_SSE2_VEC
    const np_v16qi v_q = NP_V16('"');
    const np_v16qi v_b = NP_V16('\\');
    while (p + 16 <= end) {
        np_v16qi v;
        memcpy(&v, p, 16);
        uint32_t m = (uint32_t)__builtin_ia32_pmovmskb128((v == v_q) | (v == v_b)) & 0xFFFFu;
        if (m == 0u) { p += 16; continue; }
        p += (size_t)__builtin_ctz(m);
        if (*p == '\\') {
            p += (p + 2 <= end) ? 2u : (size_t)(end - p);
        } else {
            return p + 1;
        }
    }
#endif
    while (p < end) {
        if (*p == '\\') { p += (p + 2 <= end) ? 2u : (size_t)(end - p); continue; }
        if (*p == '"') return p + 1;
        p++;
    }
    return end;
}

NP_INTERNAL const uint8_t *skip_json_value(const uint8_t *p, const uint8_t *end) {
    p = skip_ws(p, end);
    if (p >= end) return end;
    uint8_t c = *p;
    if (c == '"') {
        return skip_json_string_body(p + 1, end);
    }
    if (c == '{' || c == '[') {
        uint8_t close = (c == '{') ? '}' : ']';
        int depth = 1;
        p++;
#ifdef NP_HAVE_SSE2_VEC
        const np_v16qi v_q = NP_V16('"');
        const np_v16qi v_o = NP_V16(c);
        const np_v16qi v_c = NP_V16(close);
        while (p + 16 <= end && depth > 0) {
            np_v16qi v;
            memcpy(&v, p, 16);
            uint32_t m = (uint32_t)__builtin_ia32_pmovmskb128((v == v_q) | (v == v_o) | (v == v_c)) & 0xFFFFu;
            if (m == 0u) { p += 16; continue; }
            p += (size_t)__builtin_ctz(m);
            uint8_t ch = *p++;
            if (ch == '"') p = skip_json_string_body(p, end);
            else if (ch == c) depth++;
            else depth--;
        }
#endif
        while (p < end && depth > 0) {
            uint8_t ch = *p++;
            if (ch == '"') p = skip_json_string_body(p, end);
            else if (ch == c) depth++;
            else if (ch == close) depth--;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3A)
NP_INTERNAL int json_find_key(
    const uint8_t *obj_start, const uint8_t *obj_end, const char *key,
    const uint8_t **out_s, const uint8_t **out_e
) {
    size_t klen = strlen(key);
    const uint8_t *p = skip_ws(obj_start, obj_end);
    if (p >= obj_end || *p != '{') return 0;
    p++;
    uint8_t kbuf[256];
    while (p < obj_end) {
        p = skip_ws(p, obj_end);
        if (p >= obj_end || *p == '}') return 0;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return 0;
        p++;
        int n = json_parse_string(&p, obj_end, kbuf, sizeof(kbuf));
        if (n < 0) return 0;
        p = skip_ws(p, obj_end);
        if (p >= obj_end || *p != ':') return 0;
        p = skip_ws(p + 1, obj_end);
        const uint8_t *vs = p;
        const uint8_t *ve = skip_json_value(p, obj_end);
        if ((size_t)n == klen && memcmp(kbuf, key, klen) == 0) {
            *out_s = vs; *out_e = ve;
            return 1;
        }
        p = ve;
    }
    return 0;
}

NP_INTERNAL int json_scan_fields(
    const uint8_t *obj_s, const uint8_t *obj_e, JsonFieldSlot *slots, int n_slots, int lazy_key_idx
) {
    const uint8_t *p = skip_ws(obj_s, obj_e);
    if (p >= obj_e || *p != '{') return -1;
    p++;
    uint8_t kbuf[256];
    int found = 0;
    while (p < obj_e) {
        p = skip_ws(p, obj_e);
        if (p >= obj_e || *p == '}') return 0;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return -1;
        p++;
        int n = json_parse_string(&p, obj_e, kbuf, sizeof(kbuf));
        if (n < 0) return -1;
        p = skip_ws(p, obj_e);
        if (p >= obj_e || *p != ':') return -1;
        p = skip_ws(p + 1, obj_e);
        const uint8_t *vs = p;
        int match_i = -1;
        for (int i = 0; i < n_slots; i++) {
            if ((size_t)n == slots[i].nlen && memcmp(kbuf, slots[i].name, slots[i].nlen) == 0) {
                match_i = i;
                break;
            }
        }
        if (match_i >= 0 && match_i == lazy_key_idx && found == n_slots - 1 && slots[match_i].s == NULL) {
            slots[match_i].s = vs;
            slots[match_i].e = obj_e;
            return 0;
        }
        const uint8_t *ve = skip_json_value(p, obj_e);
        if (match_i >= 0) {
            if (slots[match_i].s == NULL) found++;
            slots[match_i].s = vs;
            slots[match_i].e = ve;
        }
        p = ve;
    }
    return 0;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_2A)
NP_INTERNAL void *vocab_parse_worker(void *arg) {
    VocabParseSlice *s = (VocabParseSlice *)arg;
    size_t span = (size_t)(s->end - s->start);
    size_t arena_cap = span + 1024u;
    size_t item_cap = (span / 10u) + 1024u;
    uint8_t *arena = (uint8_t *)malloc(arena_cap);
    ParsedVocabItem *items = (ParsedVocabItem *)malloc(item_cap * sizeof(ParsedVocabItem));
    if (!arena || !items) { free(arena); free(items); s->err = -1; return NULL; }

    size_t a_pos = 0, n_it = 0;
    int32_t max_id = -1;
    uint8_t ubuf[2048], rbuf[2048];
    const uint8_t *p = s->start;
    const uint8_t *end = s->end;

    while (p < end) {
        while (p < end && *p != '"') p++;
        if (p >= end) break;
        p++;
        int ulen = json_parse_string(&p, end, ubuf, sizeof(ubuf));
        if (ulen < 0) { s->err = -2; break; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { s->err = -3; break; }
        p = skip_ws(p + 1, end);
        if (p >= end || *p < '0' || *p > '9') { s->err = -4; break; }
        uint32_t id = 0;
        while (p < end && *p >= '0' && *p <= '9') { id = id * 10u + (uint32_t)(*p - '0'); p++; }
        if ((int32_t)id > max_id) max_id = (int32_t)id;
        int rlen;
        if (s->model->is_raw_utf8) {
            rlen = ulen;
            if (rlen >= 0 && rlen <= 255) memcpy(rbuf, ubuf, (size_t)rlen);
        } else {
            rlen = bytelevel_utf8_to_raw(ubuf, ulen, rbuf, sizeof(rbuf));
        }
        if (rlen >= 0 && rlen <= 255) {
            if (a_pos + (size_t)rlen > arena_cap) {
                arena_cap = (a_pos + (size_t)rlen) * 2u + 4096u;
                uint8_t *na = (uint8_t *)realloc(arena, arena_cap);
                if (!na) { s->err = -5; break; }
                arena = na;
            }
            if (n_it >= item_cap) {
                item_cap = item_cap * 2u + 1024u;
                ParsedVocabItem *ni = (ParsedVocabItem *)realloc(items, item_cap * sizeof(ParsedVocabItem));
                if (!ni) { s->err = -6; break; }
                items = ni;
            }
            memcpy(arena + a_pos, rbuf, (size_t)rlen);
            items[n_it].hash = hash_bytes64(rbuf, (size_t)rlen);
            items[n_it].off = (uint32_t)a_pos;
            items[n_it].len = (uint32_t)rlen;
            items[n_it].id = id;
            a_pos += (size_t)rlen;
            n_it++;
        } else if (rlen > 255) {
            s->err = -7; break;
        }
    }
    s->arena = arena; s->arena_len = a_pos;
    s->items = items; s->n_items = n_it; s->max_id = max_id;
    return NULL;
}

NP_INTERNAL void *vocab_insert_worker(void *arg) {
    VocabParseSlice *s = (VocabParseSlice *)arg;
    BpeModel *m = s->model;
    if (s->arena_len > 0) memcpy(m->vocab_arena + s->arena_base, s->arena, s->arena_len);
    uint32_t mask = m->vocab_mask;
    for (size_t i = 0; i < s->n_items; i++) {
        ParsedVocabItem it = s->items[i];
        uint32_t off = (uint32_t)(s->arena_base + it.off);
        if (!m->is_raw_utf8 && it.len == 1u) m->byte_to_id[m->vocab_arena[off]] = (int32_t)it.id;
        uint32_t idx = (uint32_t)it.hash & mask;
        while (1) {
            uint64_t expected = 0ULL;
            if (__atomic_compare_exchange_n(
                    &m->vocab_ht[idx].hash, &expected, it.hash, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
                )) {
                m->vocab_ht[idx].off_len = (it.len << 24) | (off & 0xFFFFFFu);
                m->vocab_ht[idx].id = it.id;
                break;
            }
            idx = (idx + 1u) & mask;
        }
    }
    return NULL;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_2B)
NP_INTERNAL void *merge_count_worker(void *arg) {
    MergeSlice *s = (MergeSlice *)arg;
    const uint8_t *p = s->start;
    const uint8_t *end = s->end;
    uint32_t cnt = 0;
    if (s->is_pair_array) {
        while (p < end) {
            while (p < end && *p != '[') p++;
            if (p >= end) break;
            p = skip_json_value(p, end);
            cnt++;
        }
    } else {
        while (p < end) {
            while (p < end && *p != '"') p++;
            if (p >= end) break;
            p = skip_json_value(p, end);
            cnt++;
        }
    }
    s->count = cnt;
    return NULL;
}

static inline int is_all_metaspace(const uint8_t *s, int len) {
    if (len <= 0 || (len % 3) != 0) return 0;
    for (int i = 0; i < len; i += 3) {
        if (s[i] != 0xE2u || s[i + 1] != 0x96u || s[i + 2] != 0x81u) return 0;
    }
    return 1;
}

static inline int has_metaspace_from(const uint8_t *s, int len, int start) {
    for (int i = start; i + 2 < len; i++) {
        if (s[i] == 0xE2u && s[i + 1] == 0x96u && s[i + 2] == 0x81u) return 1;
    }
    return 0;
}

NP_INTERNAL void *merge_insert_worker(void *arg) {
    MergeSlice *s = (MergeSlice *)arg;
    BpeModel *m = s->model;
    const uint8_t *p = s->start;
    const uint8_t *end = s->end;
    uint32_t rank = s->rank_base;
    uint8_t u1[2048], u2[2048], r1[2048], r2[2048], combined[4096];
    uint32_t mask = m->merge_mask;
    int is_raw = m->is_raw_utf8;

    while (p < end) {
        int r1_len = -1, r2_len = -1;
        if (s->is_pair_array) {
            while (p < end && *p != '[') p++;
            if (p >= end) break;
            p++;
            while (p < end && *p != '"') p++;
            if (p >= end) { s->err = -1; break; }
            p++;
            int u1_len = json_parse_string(&p, end, u1, sizeof(u1));
            if (u1_len < 0) { s->err = -2; break; }
            while (p < end && *p != '"') p++;
            if (p >= end) { s->err = -3; break; }
            p++;
            int u2_len = json_parse_string(&p, end, u2, sizeof(u2));
            if (u2_len < 0) { s->err = -4; break; }
            while (p < end && *p != ']') p++;
            if (p < end) p++;
            if (is_raw) {
                r1_len = u1_len; memcpy(r1, u1, (size_t)u1_len);
                r2_len = u2_len; memcpy(r2, u2, (size_t)u2_len);
            } else {
                r1_len = bytelevel_utf8_to_raw(u1, u1_len, r1, sizeof(r1));
                r2_len = bytelevel_utf8_to_raw(u2, u2_len, r2, sizeof(r2));
            }
        } else {
            while (p < end && *p != '"') p++;
            if (p >= end) break;
            p++;
            int u_len = json_parse_string(&p, end, u1, sizeof(u1));
            if (u_len < 0) { s->err = -5; break; }
            uint8_t *sp = (uint8_t *)memchr(u1, ' ', (size_t)u_len);
            if (sp) {
                int l1 = (int)(sp - u1);
                int l2 = u_len - l1 - 1;
                if (is_raw) {
                    r1_len = l1; memcpy(r1, u1, (size_t)l1);
                    r2_len = l2; memcpy(r2, sp + 1, (size_t)l2);
                } else {
                    r1_len = bytelevel_utf8_to_raw(u1, l1, r1, sizeof(r1));
                    r2_len = bytelevel_utf8_to_raw(sp + 1, l2, r2, sizeof(r2));
                }
            }
        }

        if (r1_len > 0 && r2_len > 0 && (size_t)(r1_len + r2_len) <= 255u) {
            int32_t id_a = vocab_lookup(m, r1, (uint32_t)r1_len, hash_bytes64(r1, (size_t)r1_len));
            int32_t id_b = vocab_lookup(m, r2, (uint32_t)r2_len, hash_bytes64(r2, (size_t)r2_len));
            if (id_a >= 0 && id_b >= 0) {
                memcpy(combined, r1, (size_t)r1_len);
                memcpy(combined + r1_len, r2, (size_t)r2_len);
                int32_t id_m = vocab_lookup(
                    m, combined, (uint32_t)(r1_len + r2_len), hash_bytes64(combined, (size_t)(r1_len + r2_len))
                );
                if (id_m >= 0) {
                    if (is_raw) {
                        int b_starts_ms = (r2_len >= 3 && r2[0] == 0xE2u && r2[1] == 0x96u && r2[2] == 0x81u);
                        int a_all_ms = is_all_metaspace(r1, r1_len);
                        if (b_starts_ms) {
                            if (!a_all_ms) {
                                __atomic_store_n(&m->sp_no_split[r1[r1_len - 1]], 1u, __ATOMIC_RELAXED);
                                if (has_metaspace_from(r1, r1_len, 1)) {
                                    __atomic_store_n(&m->sp_barrier_invalid, 1, __ATOMIC_RELAXED);
                                }
                            }
                        } else {
                            if ((a_all_ms && r1_len > 3) || (!a_all_ms && has_metaspace_from(r1, r1_len, 1)) ||
                                has_metaspace_from(r2, r2_len, 0)) {
                                __atomic_store_n(&m->sp_barrier_invalid, 1, __ATOMIC_RELAXED);
                            }
                        }
                    }
                    uint64_t key = ((uint64_t)(uint32_t)id_a << 32) | (uint64_t)(uint32_t)id_b;
                    uint64_t val = ((uint64_t)rank << 32) | (uint64_t)(uint32_t)id_m;
                    uint32_t idx = (uint32_t)hash_u64(key) & mask;
                    while (1) {
                        uint64_t expected = UINT64_MAX;
                        if (__atomic_compare_exchange_n(
                                &m->merge_ht[idx].key, &expected, key, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
                            ) || expected == key) {
                            uint64_t cur = __atomic_load_n(&m->merge_ht[idx].val, __ATOMIC_ACQUIRE);
                            while ((val >> 32) < (cur >> 32)) {
                                if (__atomic_compare_exchange_n(
                                        &m->merge_ht[idx].val, &cur, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
                                    )) break;
                            }
                            break;
                        }
                        idx = (idx + 1u) & mask;
                    }
                }
            }
        }
        rank++;
    }
    return NULL;
}

NP_INTERNAL void *merge_zero_worker(void *arg) {
    MergeZeroSlice *z = (MergeZeroSlice *)arg;
    memset(z->base, 0xFF, z->n_slots * sizeof(MergeSlot));
    return NULL;
}

NP_INTERNAL void init_ascii_pair_table(BpeModel *m) {
    for (int a = 0; a < 128; a++) {
        uint32_t ida = (uint32_t)m->byte_to_id[a];
        uint64_t *row = m->ascii_pair + ((size_t)a << 7);
        for (int b = 0; b < 128; b++) {
            row[b] = merge_lookup(m, ida, (uint32_t)m->byte_to_id[b]);
        }
    }
}
#endif

NP_INTERNAL int detect_pretokenizer(const uint8_t *ps, const uint8_t *pe);
NP_INTERNAL int detect_normalizer(const uint8_t *ns, const uint8_t *ne);
void bpe_free(void *ptr);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3A)
static const char *REGEX_QWEN3 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char *REGEX_LLAMA3 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char *REGEX_O200K =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char *REGEX_TEKKEN =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

NP_INTERNAL int detect_pretokenizer(const uint8_t *ps, const uint8_t *pe) {
    const uint8_t *ts, *te;
    if (!json_find_key(ps, pe, "type", &ts, &te)) return 0;
    if (te - ts == 7 && memcmp(ts, "\"Split\"", 7) == 0) {
        const uint8_t *s0, *e0, *pat_s, *pat_e, *str_s, *str_e;
        if (!json_find_key(ps, pe, "behavior", &s0, &e0) ||
            e0 - s0 != 20 || memcmp(s0, "\"MergedWithPrevious\"", 20) != 0) return 0;
        if (json_find_key(ps, pe, "invert", &s0, &e0) &&
            (e0 - s0 != 5 || memcmp(s0, "false", 5) != 0)) return 0;
        if (!json_find_key(ps, pe, "pattern", &pat_s, &pat_e)) return 0;
        if (!json_find_key(pat_s, pat_e, "String", &str_s, &str_e)) return 0;
        if (str_e - str_s == 3 && memcmp(str_s, "\" \"", 3) == 0) return PRETOK_GEMMA4;
        return 0;
    }
    if (te - ts != 10 || memcmp(ts, "\"Sequence\"", 10) != 0) return 0;
    const uint8_t *arr_s, *arr_e;
    if (!json_find_key(ps, pe, "pretokenizers", &arr_s, &arr_e)) return 0;
    const uint8_t *p = skip_ws(arr_s, arr_e);
    if (p >= arr_e || *p != '[') return 0;
    p = skip_ws(p + 1, arr_e);
    const uint8_t *e0_s = p, *e0_e = skip_json_value(p, arr_e);
    p = skip_ws(e0_e, arr_e);
    if (p >= arr_e || *p != ',') return 0;
    p = skip_ws(p + 1, arr_e);
    const uint8_t *e1_s = p, *e1_e = skip_json_value(p, arr_e);
    p = skip_ws(e1_e, arr_e);
    if (p >= arr_e || *p != ']') return 0;

    const uint8_t *s0, *e0;
    if (!json_find_key(e0_s, e0_e, "type", &s0, &e0) || e0 - s0 != 7 || memcmp(s0, "\"Split\"", 7) != 0) return 0;
    if (!json_find_key(e0_s, e0_e, "behavior", &s0, &e0) || e0 - s0 != 10 || memcmp(s0, "\"Isolated\"", 10) != 0) return 0;
    if (json_find_key(e0_s, e0_e, "invert", &s0, &e0) && (e0 - s0 != 5 || memcmp(s0, "false", 5) != 0)) return 0;
    const uint8_t *pat_s, *pat_e, *reg_s, *reg_e;
    if (!json_find_key(e0_s, e0_e, "pattern", &pat_s, &pat_e)) return 0;
    if (!json_find_key(pat_s, pat_e, "Regex", &reg_s, &reg_e) || reg_s >= reg_e || *reg_s != '"') return 0;
    uint8_t rbuf[1024];
    const uint8_t *rp = reg_s + 1;
    int rlen = json_parse_string(&rp, reg_e, rbuf, sizeof(rbuf) - 1);
    if (rlen < 0) return 0;
    rbuf[rlen] = '\0';

    if (!json_find_key(e1_s, e1_e, "type", &s0, &e0) || e0 - s0 != 11 || memcmp(s0, "\"ByteLevel\"", 11) != 0) return 0;
    if (json_find_key(e1_s, e1_e, "add_prefix_space", &s0, &e0) && (e0 - s0 != 5 || memcmp(s0, "false", 5) != 0)) return 0;
    if (json_find_key(e1_s, e1_e, "use_regex", &s0, &e0) && (e0 - s0 != 5 || memcmp(s0, "false", 5) != 0)) return 0;

    if (strcmp((const char *)rbuf, REGEX_QWEN3) == 0) return PRETOK_QWEN3;
    if (strcmp((const char *)rbuf, REGEX_O200K) == 0) return PRETOK_O200K;
    if (strcmp((const char *)rbuf, REGEX_TEKKEN) == 0) return PRETOK_TEKKEN;
    if (strcmp((const char *)rbuf, REGEX_LLAMA3) == 0) return PRETOK_LLAMA3;
    return 0;
}

NP_INTERNAL int detect_normalizer(const uint8_t *ns, const uint8_t *ne) {
    if (ne - ns == 4 && memcmp(ns, "null", 4) == 0) return NORM_NONE;
    const uint8_t *ts, *te;
    if (!json_find_key(ns, ne, "type", &ts, &te)) return -1;
    if (te - ts == 5 && memcmp(ts, "\"NFC\"", 5) == 0) return NORM_NFC;
    if (te - ts == 9 && memcmp(ts, "\"Replace\"", 9) == 0) {
        const uint8_t *pat_s, *pat_e, *str_s, *str_e, *cs, *ce;
        if (!json_find_key(ns, ne, "pattern", &pat_s, &pat_e)) return -1;
        if (!json_find_key(pat_s, pat_e, "String", &str_s, &str_e)) return -1;
        if (str_e - str_s != 3 || memcmp(str_s, "\" \"", 3) != 0) return -1;
        if (!json_find_key(ns, ne, "content", &cs, &ce) || cs >= ce || *cs != '"') return -1;
        uint8_t cbuf[16];
        const uint8_t *cp = cs + 1;
        int clen = json_parse_string(&cp, ce, cbuf, sizeof(cbuf));
        if (clen == 3 && cbuf[0] == 0xE2u && cbuf[1] == 0x96u && cbuf[2] == 0x81u) return NORM_SPACE_METASPACE;
    }
    return -1;
}

void bpe_free(void *ptr) {
    if (!ptr) return;
    BpeModel *m = (BpeModel *)ptr;
    free(m->vocab_arena);
    free(m->vocab_ht);
    free(m->vocab_state);
    free(m->merge_ht);
    free(m->ascii_pair);
    free(m->oov_ht);
    free(m->oov_str_arena);
    free(m->oov_tok_arena);
    free(m->oov_pos);
    free(m->added_arena);
    free(m->added_toks);
    free(m);
}

int32_t bpe_token_to_id(void *ptr, const char *tok_utf8, int32_t tok_len) {
    if (!ptr || !tok_utf8 || tok_len <= 0) return -1;
    const BpeModel *m = (const BpeModel *)ptr;
    uint8_t fb = (uint8_t)tok_utf8[0];
    if (m->added_first[fb]) {
        int32_t st = m->added_bkt_start[fb];
        int32_t cnt = m->added_bkt_count[fb];
        for (int32_t i = 0; i < cnt; i++) {
            AddedTok at = m->added_toks[st + i];
            if ((int32_t)at.len == tok_len && memcmp(m->added_arena + at.off, tok_utf8, (size_t)tok_len) == 0) {
                return (int32_t)at.id;
            }
        }
    }
    if (!m->is_raw_utf8) {
        uint8_t rbuf[512];
        int rlen = bytelevel_utf8_to_raw((const uint8_t *)tok_utf8, tok_len, rbuf, sizeof(rbuf));
        if (rlen <= 0) return -1;
        uint64_t h = hash_bytes64(rbuf, (size_t)rlen);
        return vocab_lookup(m, rbuf, (uint32_t)rlen, h);
    }
    uint64_t h = hash_bytes64((const uint8_t *)tok_utf8, (size_t)tok_len);
    return vocab_lookup(m, (const uint8_t *)tok_utf8, (uint32_t)tok_len, h);
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3B)
static uint32_t next_pow2_u32(uint64_t v) {
    uint64_t p = 64;
    while (p < v) p <<= 1;
    return (uint32_t)p;
}

void *bpe_load_json(
    const char *path, int32_t n_threads,
    int32_t *out_vocab_size, int32_t *out_pretok_kind, int32_t *out_norm_kind
) {
    if (!g_ucd_ready) return NULL;
    init_u2b();

    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    size_t flen = (size_t)st.st_size;
    const uint8_t *data = (const uint8_t *)mmap(NULL, flen, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return NULL;

    const uint8_t *dend = data + flen;
    JsonFieldSlot top_slots[4] = {
        { "normalizer", 10, NULL, NULL },
        { "pre_tokenizer", 13, NULL, NULL },
        { "added_tokens", 12, NULL, NULL },
        { "model", 5, NULL, NULL },
    };
    if (json_scan_fields(data, dend, top_slots, 4, 3) != 0) goto fail_mmap;
    const uint8_t *ns = top_slots[0].s, *ne = top_slots[0].e;
    const uint8_t *ps = top_slots[1].s, *pe = top_slots[1].e;
    const uint8_t *as = top_slots[2].s, *ae = top_slots[2].e;
    const uint8_t *ms = top_slots[3].s, *me = top_slots[3].e;

    if (!ns || !ps || !ms) goto fail_mmap;
    int norm_kind = detect_normalizer(ns, ne);
    if (norm_kind < 0) goto fail_mmap;
    int pretok_kind = detect_pretokenizer(ps, pe);
    if (pretok_kind == 0) goto fail_mmap;
#ifdef NP_DIALECT_ONLY
#if !defined(NP_DIALECT_QWEN3)
    if (pretok_kind == PRETOK_QWEN3 || pretok_kind == PRETOK_LLAMA3) goto fail_mmap;
#endif
#if !defined(NP_DIALECT_O200K)
    if (pretok_kind == PRETOK_O200K || pretok_kind == PRETOK_TEKKEN) goto fail_mmap;
#endif
#if !defined(NP_DIALECT_GEMMA4)
    if (pretok_kind == PRETOK_GEMMA4) goto fail_mmap;
#endif
#endif
    int is_raw_utf8 = (pretok_kind == PRETOK_GEMMA4);
    if (is_raw_utf8 && norm_kind != NORM_SPACE_METASPACE) goto fail_mmap;
    if (!is_raw_utf8 && norm_kind == NORM_SPACE_METASPACE) goto fail_mmap;

    JsonFieldSlot mod_slots[8] = {
        { "type", 4, NULL, NULL },
        { "byte_fallback", 13, NULL, NULL },
        { "dropout", 7, NULL, NULL },
        { "continuing_subword_prefix", 25, NULL, NULL },
        { "end_of_word_suffix", 18, NULL, NULL },
        { "ignore_merges", 13, NULL, NULL },
        { "vocab", 5, NULL, NULL },
        { "merges", 6, NULL, NULL },
    };
    if (json_scan_fields(ms, me, mod_slots, 8, -1) != 0) goto fail_mmap;
    if (!mod_slots[0].s || mod_slots[0].e - mod_slots[0].s != 5 || memcmp(mod_slots[0].s, "\"BPE\"", 5) != 0) goto fail_mmap;
    if (is_raw_utf8) {
        if (!mod_slots[1].s || mod_slots[1].e - mod_slots[1].s != 4 || memcmp(mod_slots[1].s, "true", 4) != 0) goto fail_mmap;
    } else {
        if (mod_slots[1].s && !(mod_slots[1].e - mod_slots[1].s == 5 && memcmp(mod_slots[1].s, "false", 5) == 0) &&
            !(mod_slots[1].e - mod_slots[1].s == 4 && memcmp(mod_slots[1].s, "null", 4) == 0)) goto fail_mmap;
    }
    if (mod_slots[2].s && !(mod_slots[2].e - mod_slots[2].s == 4 && memcmp(mod_slots[2].s, "null", 4) == 0)) goto fail_mmap;
    if (mod_slots[3].s && !(mod_slots[3].e - mod_slots[3].s == 4 && memcmp(mod_slots[3].s, "null", 4) == 0) &&
        !(mod_slots[3].e - mod_slots[3].s == 2 && memcmp(mod_slots[3].s, "\"\"", 2) == 0)) goto fail_mmap;
    if (mod_slots[4].s && !(mod_slots[4].e - mod_slots[4].s == 4 && memcmp(mod_slots[4].s, "null", 4) == 0) &&
        !(mod_slots[4].e - mod_slots[4].s == 2 && memcmp(mod_slots[4].s, "\"\"", 2) == 0)) goto fail_mmap;

    int ignore_merges = 0;
    if (mod_slots[5].s && mod_slots[5].e - mod_slots[5].s == 4 && memcmp(mod_slots[5].s, "true", 4) == 0) {
        ignore_merges = 1;
    }

    const uint8_t *vs = mod_slots[6].s, *ve = mod_slots[6].e;
    const uint8_t *mgs = mod_slots[7].s, *mge = mod_slots[7].e;
    if (!vs || !mgs || (ve - vs) < 2 || *vs != '{' || *(ve - 1) != '}' ||
        (mge - mgs) < 2 || *mgs != '[' || *(mge - 1) != ']') goto fail_mmap;

    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) goto fail_mmap;
    m->pretok_kind = pretok_kind;
    m->norm_kind = norm_kind;
    m->is_raw_utf8 = is_raw_utf8;
    m->ignore_merges = ignore_merges;
    m->single_added_fb = -1;
    for (int i = 0; i < 256; i++) {
        m->byte_to_id[i] = -1;
        m->byte_fallback_id[i] = -1;
    }

    int32_t max_added_id = -1;
    if (as) {
        const uint8_t *p = skip_ws(as, ae);
        if (p < ae && *p == '[') {
            p++;
            size_t a_cap = 256, a_cnt = 0;
            size_t str_cap = 4096, str_pos = 0;
            AddedTok *atoks = (AddedTok *)malloc(a_cap * sizeof(AddedTok));
            uint8_t *aarena = (uint8_t *)malloc(str_cap);
            if (!atoks || !aarena) { free(atoks); free(aarena); bpe_free(m); goto fail_mmap; }
            uint8_t cbuf[1024];
            while (p < ae) {
                p = skip_ws(p, ae);
                if (p >= ae || *p == ']') break;
                if (*p == ',') { p++; continue; }
                const uint8_t *os = p, *oe = skip_json_value(p, ae);
                p = oe;
                const uint8_t *fs, *fe;
                if (json_find_key(os, oe, "lstrip", &fs, &fe) && fe - fs == 4 && memcmp(fs, "true", 4) == 0) goto bad_added;
                if (json_find_key(os, oe, "rstrip", &fs, &fe) && fe - fs == 4 && memcmp(fs, "true", 4) == 0) goto bad_added;
                if (json_find_key(os, oe, "single_word", &fs, &fe) && fe - fs == 4 && memcmp(fs, "true", 4) == 0) goto bad_added;
                if (json_find_key(os, oe, "normalized", &fs, &fe) && fe - fs == 4 && memcmp(fs, "true", 4) == 0) goto bad_added;
                if (!json_find_key(os, oe, "id", &fs, &fe)) goto bad_added;
                uint32_t aid = (uint32_t)strtoul((const char *)fs, NULL, 10);
                if (!json_find_key(os, oe, "content", &fs, &fe) || fs >= fe || *fs != '"') goto bad_added;
                const uint8_t *cp = fs + 1;
                int clen = json_parse_string(&cp, fe, cbuf, sizeof(cbuf));
                if (clen <= 0) goto bad_added;
                if ((int32_t)aid > max_added_id) max_added_id = (int32_t)aid;
                if (a_cnt >= a_cap) {
                    a_cap *= 2u;
                    AddedTok *nt = (AddedTok *)realloc(atoks, a_cap * sizeof(AddedTok));
                    if (!nt) goto bad_added;
                    atoks = nt;
                }
                if (str_pos + (size_t)clen > str_cap) {
                    str_cap = (str_pos + (size_t)clen) * 2u + 4096u;
                    uint8_t *na = (uint8_t *)realloc(aarena, str_cap);
                    if (!na) goto bad_added;
                    aarena = na;
                }
                memcpy(aarena + str_pos, cbuf, (size_t)clen);
                atoks[a_cnt].off = (uint32_t)str_pos;
                atoks[a_cnt].len = (uint32_t)clen;
                atoks[a_cnt].id = aid;
                str_pos += (size_t)clen;
                a_cnt++;
                continue;
            bad_added:
                free(atoks); free(aarena); bpe_free(m); goto fail_mmap;
            }
            int32_t bkt_cnt[256] = {0};
            for (size_t i = 0; i < a_cnt; i++) {
                uint8_t fb = aarena[atoks[i].off];
                m->added_first[fb] = 1;
                bkt_cnt[fb]++;
            }
            int fb_cnt = 0, last_fb = -1;
            int32_t cur = 0;
            for (int b = 0; b < 256; b++) {
                if (bkt_cnt[b] > 0) {
                    if (fb_cnt < 4) m->added_fbs[fb_cnt] = (uint8_t)b;
                    fb_cnt++;
                    last_fb = b;
                }
                m->added_bkt_start[b] = cur;
                m->added_bkt_count[b] = bkt_cnt[b];
                cur += bkt_cnt[b];
            }
            m->added_n_fb = fb_cnt;
            if (fb_cnt == 1) m->single_added_fb = last_fb;
            AddedTok *sorted = (AddedTok *)malloc((a_cnt ? a_cnt : 1u) * sizeof(AddedTok));
            if (!sorted) { free(atoks); free(aarena); bpe_free(m); goto fail_mmap; }
            int32_t bkt_pos[256];
            memcpy(bkt_pos, m->added_bkt_start, sizeof(bkt_pos));
            for (size_t i = 0; i < a_cnt; i++) {
                uint8_t fb = aarena[atoks[i].off];
                sorted[bkt_pos[fb]++] = atoks[i];
            }
            for (int b = 0; b < 256; b++) {
                int32_t st_i = m->added_bkt_start[b];
                int32_t cnt = m->added_bkt_count[b];
                for (int32_t i = 1; i < cnt; i++) {
                    AddedTok key = sorted[st_i + i];
                    int32_t j = i - 1;
                    while (j >= 0 && sorted[st_i + j].len < key.len) {
                        sorted[st_i + j + 1] = sorted[st_i + j];
                        j--;
                    }
                    sorted[st_i + j + 1] = key;
                }
            }
            free(atoks);
            m->added_toks = sorted; m->added_arena = aarena; m->n_added = (int32_t)a_cnt;
        }
    }

    const uint8_t *v_inner_s = vs + 1;
    const uint8_t *v_inner_e = ve - 1;
    int32_t nw = (n_threads > 1) ? n_threads : 1;
    if (nw > 32) nw = 32;
    int has_nl = (memchr(v_inner_s, '\n', (size_t)(v_inner_e - v_inner_s)) != NULL);
    int32_t v_nw = has_nl ? nw : 1;

    VocabParseSlice vslices[32];
    pthread_t vtids[32];
    memset(vslices, 0, sizeof(vslices));
    size_t v_span = (size_t)(v_inner_e - v_inner_s);
    const uint8_t *v_cur = v_inner_s;
    int32_t v_created = 0;
    for (int32_t w = 0; w < v_nw; w++) {
        vslices[w].start = v_cur;
        vslices[w].model = m;
        if (w == v_nw - 1) vslices[w].end = v_inner_e;
        else {
            const uint8_t *target = v_inner_s + (v_span * (size_t)(w + 1)) / (size_t)v_nw;
            if (target < v_cur) target = v_cur;
            const uint8_t *nl = (const uint8_t *)memchr(target, '\n', (size_t)(v_inner_e - target));
            vslices[w].end = nl ? (nl + 1) : v_inner_e;
            v_cur = vslices[w].end;
        }
        if (v_nw == 1) vocab_parse_worker(&vslices[w]);
        else {
            if (pthread_create(&vtids[w], NULL, vocab_parse_worker, &vslices[w]) != 0) {
                NP_CHK_THREAD_JOIN(vtids, v_created);
                for (int32_t k = 0; k < v_nw; k++) { free(vslices[k].arena); free(vslices[k].items); }
                bpe_free(m); goto fail_mmap;
            }
            v_created++;
        }
    }
    if (v_nw > 1) NP_CHK_THREAD_JOIN(vtids, v_created);

    size_t total_arena = 0, total_items = 0;
    int32_t max_vocab_id = -1;
    int v_err = 0;
    for (int32_t w = 0; w < v_nw; w++) {
        if (vslices[w].err != 0) v_err = vslices[w].err;
        vslices[w].arena_base = total_arena;
        total_arena += vslices[w].arena_len;
        total_items += vslices[w].n_items;
        if (vslices[w].max_id > max_vocab_id) max_vocab_id = vslices[w].max_id;
    }
    if (v_err != 0 || total_items < 256 || total_arena >= 0xFFFFFFu) {
        for (int32_t w = 0; w < v_nw; w++) { free(vslices[w].arena); free(vslices[w].items); }
        bpe_free(m); goto fail_mmap;
    }

    m->vocab_arena = (uint8_t *)malloc(total_arena + 16u);
    uint32_t vht_sz = next_pow2_u32((uint64_t)total_items * 3ULL / 2ULL + 1024ULL);
    m->vocab_ht = (VocabSlot *)calloc(vht_sz, sizeof(VocabSlot));
    m->vocab_mask = vht_sz - 1u;
    if (!m->vocab_arena || !m->vocab_ht) {
        for (int32_t w = 0; w < v_nw; w++) { free(vslices[w].arena); free(vslices[w].items); }
        bpe_free(m); goto fail_mmap;
    }

    /* Parallel lock-free vocab_ht assembly */
    int32_t vi_created = 0;
    for (int32_t w = 0; w < v_nw; w++) {
        if (v_nw == 1) vocab_insert_worker(&vslices[w]);
        else {
            if (pthread_create(&vtids[w], NULL, vocab_insert_worker, &vslices[w]) != 0) {
                NP_CHK_THREAD_JOIN(vtids, vi_created);
                for (int32_t k = 0; k < v_nw; k++) { free(vslices[k].arena); free(vslices[k].items); }
                bpe_free(m); goto fail_mmap;
            }
            vi_created++;
        }
    }
    if (v_nw > 1) NP_CHK_THREAD_JOIN(vtids, vi_created);
    for (int32_t w = 0; w < v_nw; w++) { free(vslices[w].arena); free(vslices[w].items); }
    m->vocab_arena_len = total_arena;

    if (m->is_raw_utf8) {
        static const char hex[] = "0123456789ABCDEF";
        uint8_t btok[6] = { '<', '0', 'x', '0', '0', '>' };
        for (int b = 0; b < 256; b++) {
            btok[3] = (uint8_t)hex[b >> 4];
            btok[4] = (uint8_t)hex[b & 15];
            int32_t bid = vocab_lookup(m, btok, 6u, hash_bytes64(btok, 6u));
            if (bid < 0) { bpe_free(m); goto fail_mmap; }
            m->byte_fallback_id[b] = bid;
        }
        static const uint8_t ms_utf8[3] = { 0xE2u, 0x96u, 0x81u };
        int32_t ms_id = vocab_lookup(m, ms_utf8, 3u, hash_bytes64(ms_utf8, 3u));
        if (ms_id < 0) { bpe_free(m); goto fail_mmap; }
        for (int b = 0; b < 128; b++) {
            if (b == ' ') {
                m->byte_to_id[b] = ms_id;
            } else {
                uint8_t ch = (uint8_t)b;
                int32_t cid = vocab_lookup(m, &ch, 1u, hash_bytes64(&ch, 1u));
                m->byte_to_id[b] = (cid >= 0) ? cid : m->byte_fallback_id[b];
            }
        }
        for (int b = 128; b < 256; b++) m->byte_to_id[b] = m->byte_fallback_id[b];
        m->sp_no_split[' '] = 1u;
        m->sp_no_split[0x81u] = 1u;
    } else {
        for (int b = 0; b < 256; b++) {
            if (m->byte_to_id[b] < 0) { bpe_free(m); goto fail_mmap; }
        }
    }

    int32_t overall_max_id = (max_vocab_id > max_added_id) ? max_vocab_id : max_added_id;
    m->vocab_size = overall_max_id + 1;
    m->vocab_state = (uint8_t *)calloc((size_t)m->vocab_size, sizeof(uint8_t));
    if (!m->vocab_state) { bpe_free(m); goto fail_mmap; }
    for (int b = 0; b < 256; b++) m->vocab_state[m->byte_to_id[b]] = 1u;

    /* Parallel merges parse + compact lock-free merge_ht */
    const uint8_t *m_inner_s = skip_ws(mgs + 1, mge - 1);
    const uint8_t *m_inner_e = mge - 1;
    int is_pair_array = (m_inner_s < m_inner_e && *m_inner_s == '[');
    int m_has_nl = (memchr(m_inner_s, '\n', (size_t)(m_inner_e - m_inner_s)) != NULL);
    int32_t m_nw = m_has_nl ? nw : 1;

    MergeSlice mslices[32];
    pthread_t mtids[32];
    memset(mslices, 0, sizeof(mslices));
    size_t m_span = (size_t)(m_inner_e - m_inner_s);
    const uint8_t *m_cur = m_inner_s;
    int32_t mc_created = 0;
    for (int32_t w = 0; w < m_nw; w++) {
        mslices[w].start = m_cur;
        mslices[w].is_pair_array = is_pair_array;
        mslices[w].model = m;
        if (w == m_nw - 1) mslices[w].end = m_inner_e;
        else {
            const uint8_t *target = m_inner_s + (m_span * (size_t)(w + 1)) / (size_t)m_nw;
            if (target < m_cur) target = m_cur;
            if (is_pair_array) {
                const uint8_t *p = target;
                const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(m_inner_e - p));
                p = nl ? (nl + 1) : m_inner_e;
                while (p < m_inner_e) {
                    const uint8_t *q = skip_ws(p, m_inner_e);
                    if (q < m_inner_e && *q == '[') { p = q; break; }
                    nl = (const uint8_t *)memchr(p, '\n', (size_t)(m_inner_e - p));
                    p = nl ? (nl + 1) : m_inner_e;
                }
                mslices[w].end = p;
            } else {
                const uint8_t *nl = (const uint8_t *)memchr(target, '\n', (size_t)(m_inner_e - target));
                mslices[w].end = nl ? (nl + 1) : m_inner_e;
            }
            m_cur = mslices[w].end;
        }
        if (m_nw == 1) merge_count_worker(&mslices[w]);
        else {
            if (pthread_create(&mtids[w], NULL, merge_count_worker, &mslices[w]) != 0) {
                NP_CHK_THREAD_JOIN(mtids, mc_created);
                bpe_free(m); goto fail_mmap;
            }
            mc_created++;
        }
    }
    if (m_nw > 1) NP_CHK_THREAD_JOIN(mtids, mc_created);

    uint32_t total_merges = 0;
    for (int32_t w = 0; w < m_nw; w++) {
        mslices[w].rank_base = total_merges;
        total_merges += mslices[w].count;
    }

    uint32_t mht_sz = next_pow2_u32((uint64_t)total_merges * 3ULL / 2ULL + 1024ULL);
    m->merge_ht = (MergeSlot *)np_alloc_huge((size_t)mht_sz * sizeof(MergeSlot));
    m->merge_mask = mht_sz - 1u;
    if (!m->merge_ht) { bpe_free(m); goto fail_mmap; }
    if (m_nw > 1 && mht_sz >= 65536u) {
        MergeZeroSlice zslices[32];
        size_t z_base = (size_t)mht_sz / (size_t)m_nw;
        size_t z_rem = (size_t)mht_sz % (size_t)m_nw;
        size_t z_cur = 0u;
        int32_t mz_created = 0;
        for (int32_t w = 0; w < m_nw; w++) {
            size_t cnt = z_base + ((size_t)w < z_rem ? 1u : 0u);
            zslices[w].base = m->merge_ht + z_cur;
            zslices[w].n_slots = cnt;
            z_cur += cnt;
            if (pthread_create(&mtids[w], NULL, merge_zero_worker, &zslices[w]) != 0) {
                NP_CHK_THREAD_JOIN(mtids, mz_created);
                bpe_free(m); goto fail_mmap;
            }
            mz_created++;
        }
        NP_CHK_THREAD_JOIN(mtids, mz_created);
    } else {
        memset(m->merge_ht, 0xFF, (size_t)mht_sz * sizeof(MergeSlot));
    }

    int32_t mi_created = 0;
    for (int32_t w = 0; w < m_nw; w++) {
        if (m_nw == 1) merge_insert_worker(&mslices[w]);
        else {
            if (pthread_create(&mtids[w], NULL, merge_insert_worker, &mslices[w]) != 0) {
                NP_CHK_THREAD_JOIN(mtids, mi_created);
                bpe_free(m); goto fail_mmap;
            }
            mi_created++;
        }
    }
    if (m_nw > 1) NP_CHK_THREAD_JOIN(mtids, mi_created);
    for (int32_t w = 0; w < m_nw; w++) {
        if (mslices[w].err != 0) { bpe_free(m); goto fail_mmap; }
    }
    if (m->is_raw_utf8 && m->sp_barrier_invalid != 0) { bpe_free(m); goto fail_mmap; }

    /* Pre-compute 128 KB L2-hot ASCII initial-pair merge lookup table + wait-free OOV cache */
    m->ascii_pair = (uint64_t *)malloc(16384u * sizeof(uint64_t));
    m->oov_ht = (OovSlot *)calloc(OOV_HT_SIZE, sizeof(OovSlot));
    m->oov_str_arena = (uint8_t *)malloc(OOV_STR_CAP);
    m->oov_tok_arena = (int32_t *)malloc(OOV_TOK_CAP * sizeof(int32_t));
    m->oov_pos = (size_t *)calloc(2u, sizeof(size_t));
    if (!m->ascii_pair || !m->oov_ht || !m->oov_str_arena || !m->oov_tok_arena || !m->oov_pos) {
        bpe_free(m); goto fail_mmap;
    }
    m->oov_pos[0] = 1u;
    m->oov_pos[1] = 0u;
    init_ascii_pair_table(m);

    munmap((void *)data, flen);
    if (out_vocab_size) *out_vocab_size = m->vocab_size;
    if (out_pretok_kind) *out_pretok_kind = m->pretok_kind;
    if (out_norm_kind) *out_norm_kind = m->norm_kind;
    return m;

fail_mmap:
    munmap((void *)data, flen);
    return NULL;
}
#endif

/* =========================================================================
 * 4. 2-Way L2 Short Cache (Inline 1 & 2 Tokens) + 2-Way Medium Cache
 *    + Wait-Free Shared OOV Cache + Lazy-Verified Vocab + ASCII Pair BPE
 * ========================================================================= */

/* L2-resident 64-byte cache-line-aligned 3-way 8K-set Short16 cache (24K entries, 512 KB, zero line straddling!) */
#define SHORT16_SET_BITS 13
#define SHORT16_SET_SIZE (1u << SHORT16_SET_BITS)
#define SHORT16_SET_MASK (SHORT16_SET_SIZE - 1u)

/* Compact 2-way 2K-set medium cache (4K entries, 64 KB, len 16..64; only 0.1% of pretokens!) */
#define MED_SET_BITS 11
#define MED_SET_SIZE (1u << MED_SET_BITS)
#define MED_SET_MASK (MED_SET_SIZE - 1u)

typedef struct __attribute__((packed)) {
    uint64_t k0;     /* bytes 0..7, zero-masked past len */
    uint64_t k1;     /* bytes 8..14 zero-masked | ((uint64_t)len << 56); 0 = empty */
    uint32_t val;    /* <0x80000000: 1 tok; >=0x80000000: (tcnt<<22)|toff in tok_arena */
} Short16Slot; /* 20 bytes */

typedef struct __attribute__((aligned(64))) {
    Short16Slot w0;
    Short16Slot w1;
    Short16Slot w2;
    uint32_t _pad;
} Short16Set; /* 64 bytes = 1 exact cache line, 3-way set-associative */

typedef struct {
    uint64_t hash;   /* 0 = empty */
    uint32_t val;    /* bit31==0: single token ID; bit31==1: (tcnt<<22) | toff */
    uint32_t extra;  /* (slen<<23) | soff (up to 8 MB str_arena) */
} MedSlot;

typedef struct {
    MedSlot w0;
    MedSlot w1;
} MedSet;

typedef struct {
    Short16Set *s_sets;
    MedSet *m_sets;
    uint8_t *str_arena;
    size_t str_pos;
    size_t str_cap;
    int32_t *tok_arena;
    size_t tok_pos;
    size_t tok_cap;
} PtCache;

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} TokVec;

static inline int tokvec_ensure(TokVec *v, size_t extra) {
    if (__builtin_expect(v->len + extra <= v->cap, 1)) return 0;
    size_t ncap = (v->cap ? v->cap * 2u : 4096u);
    while (ncap < v->len + extra) ncap *= 2u;
    int32_t *nd = (int32_t *)realloc(v->data, ncap * sizeof(int32_t));
    if (!nd) return -1;
    v->data = nd; v->cap = ncap;
    return 0;
}

NP_INTERNAL int pt_cache_init(PtCache *c);
NP_INTERNAL void pt_cache_free(PtCache *c);
NP_INTERNAL int bpe_encode_long_uncached(const BpeModel *m, const uint8_t *s, size_t len, int32_t **out_buf, size_t *out_cap);
NP_INTERNAL int bpe_resolve_small(const BpeModel *m, const uint8_t *s, uint32_t len, uint64_t h, int32_t *ids);
NP_INTERNAL int32_t *bpe_emit_short_miss(
    const BpeModel *m, PtCache *c, const uint8_t *s, uint32_t len, uint64_t k0, uint64_t k1, Short16Set *set, int32_t *dst
);
NP_INTERNAL int32_t *bpe_emit_pretoken_slow(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst
);
NP_INTERNAL int32_t *encode_qwen3_nonascii_one(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, size_t *p_io,
    int32_t *dst, int *nfc_flag, int max_digits
);
NP_INTERNAL int32_t *encode_segment_qwen3_llama3(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst, int *nfc_flag, int max_digits
);
NP_INTERNAL int32_t *encode_segment_o200k_tekken(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst,
    int *nfc_flag, int has_contr, int max_digits
);
NP_INTERNAL int32_t *encode_segment_gemma4(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst
);
NP_INTERNAL int encode_document(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, TokVec *out, int *nfc_flag
);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3A) || defined(NP_PART_4B)
static inline int32_t raw_utf8_init_syms(const BpeModel *m, const uint8_t *s, size_t len, int32_t *sym) {
    int32_t n = 0;
    size_t pos = 0;
    while (pos < len) {
        uint8_t c0 = s[pos];
        if (__builtin_expect(c0 < 0x80u, 1)) {
            sym[n++] = m->byte_to_id[c0];
            pos++;
            continue;
        }
        size_t step = 1u;
        if ((c0 & 0xE0u) == 0xC0u && pos + 2u <= len && (s[pos + 1u] & 0xC0u) == 0x80u) step = 2u;
        else if ((c0 & 0xF0u) == 0xE0u && pos + 3u <= len && (s[pos + 1u] & 0xC0u) == 0x80u &&
                 (s[pos + 2u] & 0xC0u) == 0x80u) step = 3u;
        else if ((c0 & 0xF8u) == 0xF0u && pos + 4u <= len && (s[pos + 1u] & 0xC0u) == 0x80u &&
                 (s[pos + 2u] & 0xC0u) == 0x80u && (s[pos + 3u] & 0xC0u) == 0x80u) step = 4u;
        int32_t vid = vocab_lookup(m, s + pos, (uint32_t)step, hash_bytes64(s + pos, step));
        if (vid >= 0) {
            sym[n++] = vid;
        } else {
            for (size_t k = 0; k < step; k++) sym[n++] = m->byte_fallback_id[s[pos + k]];
        }
        pos += step;
    }
    return n;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_3A)
typedef struct {
    uint32_t rank;
    int32_t pos;
    uint32_t merged_id;
} HeapNode;

static inline int heap_less(HeapNode a, HeapNode b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.pos < b.pos);
}

static inline void heap_push(HeapNode *h, int *sz, HeapNode v) {
    int i = (*sz)++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (!heap_less(v, h[p])) break;
        h[i] = h[p]; i = p;
    }
    h[i] = v;
}

static inline HeapNode heap_pop(HeapNode *h, int *sz) {
    HeapNode top = h[0];
    HeapNode last = h[--(*sz)];
    int i = 0, n = *sz;
    while (1) {
        int l = (i << 1) + 1;
        if (l >= n) break;
        int r = l + 1;
        int best = (r < n && heap_less(h[r], h[l])) ? r : l;
        if (!heap_less(h[best], last)) break;
        h[i] = h[best]; i = best;
    }
    if (n > 0) h[i] = last;
    return top;
}

NP_INTERNAL int bpe_encode_long_uncached(const BpeModel *m, const uint8_t *s, size_t len, int32_t **out_buf, size_t *out_cap) {
    if (len > (size_t)0x1FFFFFFFu) return -1;
    int32_t max_n = (int32_t)len;
    int32_t *sym = (int32_t *)malloc((size_t)max_n * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc((size_t)max_n * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc((size_t)max_n * sizeof(int32_t));
    size_t hcap = (size_t)max_n * 4u + 64u;
    HeapNode *heap = (HeapNode *)malloc(hcap * sizeof(HeapNode));
    if (!sym || !prev || !next || !heap) { free(sym); free(prev); free(next); free(heap); return -1; }

    int32_t n;
    if (m->is_raw_utf8) {
        n = raw_utf8_init_syms(m, s, len, sym);
    } else {
        n = max_n;
        for (int32_t i = 0; i < n; i++) sym[i] = m->byte_to_id[s[i]];
    }
    for (int32_t i = 0; i < n; i++) {
        prev[i] = i - 1;
        next[i] = (i + 1 < n) ? (i + 1) : -1;
    }
    size_t hsz = 0;
    for (int32_t i = 0; i + 1 < n; i++) {
        uint64_t mv = merge_lookup(m, (uint32_t)sym[i], (uint32_t)sym[i + 1]);
        if (mv != UINT64_MAX) {
            HeapNode hn = { (uint32_t)(mv >> 32), i, (uint32_t)mv };
            int hsz_i = (int)hsz;
            heap_push(heap, &hsz_i, hn);
            hsz = (size_t)hsz_i;
        }
    }
    while (hsz > 0) {
        int hsz_i = (int)hsz;
        HeapNode top = heap_pop(heap, &hsz_i);
        hsz = (size_t)hsz_i;
        int32_t i = top.pos;
        if (sym[i] < 0) continue;
        int32_t j = next[i];
        if (j < 0 || sym[j] < 0) continue;
        uint64_t mv = merge_lookup(m, (uint32_t)sym[i], (uint32_t)sym[j]);
        if (mv == UINT64_MAX || (uint32_t)(mv >> 32) != top.rank) continue;

        sym[i] = (int32_t)top.merged_id;
        sym[j] = -1;
        int32_t nj = next[j];
        next[i] = nj;
        if (nj >= 0) prev[nj] = i;

        int32_t pi = prev[i];
        if (pi >= 0) {
            uint64_t mv2 = merge_lookup(m, (uint32_t)sym[pi], (uint32_t)sym[i]);
            if (mv2 != UINT64_MAX) {
                if (hsz >= hcap) {
                    size_t nhcap = hcap * 2u;
                    HeapNode *nh = (HeapNode *)realloc(heap, nhcap * sizeof(HeapNode));
                    if (!nh) { free(sym); free(prev); free(next); free(heap); return -1; }
                    heap = nh; hcap = nhcap;
                }
                HeapNode hn = { (uint32_t)(mv2 >> 32), pi, (uint32_t)mv2 };
                hsz_i = (int)hsz;
                heap_push(heap, &hsz_i, hn);
                hsz = (size_t)hsz_i;
            }
        }
        if (nj >= 0) {
            uint64_t mv2 = merge_lookup(m, (uint32_t)sym[i], (uint32_t)sym[nj]);
            if (mv2 != UINT64_MAX) {
                if (hsz >= hcap) {
                    size_t nhcap = hcap * 2u;
                    HeapNode *nh = (HeapNode *)realloc(heap, nhcap * sizeof(HeapNode));
                    if (!nh) { free(sym); free(prev); free(next); free(heap); return -1; }
                    heap = nh; hcap = nhcap;
                }
                HeapNode hn = { (uint32_t)(mv2 >> 32), i, (uint32_t)mv2 };
                hsz_i = (int)hsz;
                heap_push(heap, &hsz_i, hn);
                hsz = (size_t)hsz_i;
            }
        }
    }

    int cnt = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) cnt++;
    if ((size_t)cnt > *out_cap) {
        size_t ncap = (size_t)cnt + 64u;
        int32_t *nb = (int32_t *)realloc(*out_buf, ncap * sizeof(int32_t));
        if (!nb) { free(sym); free(prev); free(next); free(heap); return -1; }
        *out_buf = nb;
        *out_cap = ncap;
    }
    int k = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) (*out_buf)[k++] = sym[i];
    free(sym); free(prev); free(next); free(heap);
    return cnt;
}

#if !defined(NP_DIALECT_ONLY) || defined(NP_DIALECT_QWEN3)
NP_INTERNAL int32_t *encode_qwen3_nonascii_one(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, size_t *p_io,
    int32_t *dst, int *nfc_flag, int max_digits
) {
    size_t p = *p_io;
    size_t start = p;
    size_t st0;
    uint8_t cls0 = char_cls_at(s + p, len - p, &st0, nfc_flag);
    if (cls0 >= 1u && cls0 <= 3u) {
        p += st0;
        while (p < len) {
            size_t st;
            uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
            if (!(cc >= 1u && cc <= 3u)) break;
            p += st;
        }
        *p_io = p;
        return bpe_emit_pretoken_slow(m, c, s + start, p - start, dst);
    }
    if (cls0 != 7u && cls0 != 5u && p + st0 < len) {
        size_t st1;
        uint8_t cls1 = char_cls_at(s + p + st0, len - p - st0, &st1, nfc_flag);
        if (cls1 >= 1u && cls1 <= 3u) {
            p += st0 + st1;
            while (p < len) {
                size_t st;
                uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                if (!(cc >= 1u && cc <= 3u)) break;
                p += st;
            }
            *p_io = p;
            return bpe_emit_pretoken_slow(m, c, s + start, p - start, dst);
        }
    }
    if (cls0 == 5u) {
        p += st0;
        int digs = 1;
        while (digs < max_digits && p < len) {
            size_t st;
            uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
            if (cc != 5u) break;
            p += st; digs++;
        }
        *p_io = p;
        return bpe_emit_pretoken_slow(m, c, s + start, p - start, dst);
    }
    if (cls0 == 0u || cls0 == 4u) {
        size_t q = p + st0;
        while (q < len) {
            size_t st;
            uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
            if (cc == 0u || cc == 4u) { q += st; continue; }
            break;
        }
        while (q < len && (s[q] == '\r' || s[q] == '\n')) q++;
        *p_io = q;
        return bpe_emit_pretoken_slow(m, c, s + start, q - start, dst);
    }
    {
        size_t q = p + st0;
        size_t last_nl_end = 0u;
        size_t prev_ws_end = p;
        while (q < len) {
            size_t st;
            uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
            if (cc < 6u) break;
            prev_ws_end = q;
            q += st;
            if (cc == 7u) last_nl_end = q;
        }
        if (last_nl_end > 0u) p = last_nl_end;
        else if (q == len) p = q;
        else if (prev_ws_end > start) p = prev_ws_end;
        else p = q;
        *p_io = p;
        return bpe_emit_pretoken_slow(m, c, s + start, p - start, dst);
    }
}
#endif
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_4A)
NP_INTERNAL int pt_cache_init(PtCache *c) {
    c->s_sets = (Short16Set *)calloc(SHORT16_SET_SIZE, sizeof(Short16Set));
    c->m_sets = (MedSet *)calloc(MED_SET_SIZE, sizeof(MedSet));
    c->str_cap = 256u << 10; /* 256 KB -> fits in 23 bits (only len 16..64 use str_arena) */
    c->str_arena = (uint8_t *)malloc(c->str_cap);
    c->str_pos = 1u;
    c->tok_cap = 64u << 10;  /* 64K tokens (256 KB) -> fits in 22 bits */
    c->tok_arena = (int32_t *)malloc(c->tok_cap * sizeof(int32_t));
    c->tok_pos = 0u;
    if (!c->s_sets || !c->m_sets || !c->str_arena || !c->tok_arena) {
        free(c->s_sets); free(c->m_sets); free(c->str_arena); free(c->tok_arena);
        return -1;
    }
    return 0;
}

NP_INTERNAL void pt_cache_free(PtCache *c) {
    free(c->s_sets); free(c->m_sets); free(c->str_arena); free(c->tok_arena);
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_4B)

/* Exact O(N) cached-pair-update BPE for len <= 64 with L2-hot ASCII initial-pair lookup */
static inline int bpe_merge_small_cached(const BpeModel *m, const uint8_t *s, int len, int32_t *ids) {
    uint64_t pmv[64];
    int n;
    const int32_t *b2id = m->byte_to_id;
    const uint64_t *ap = m->ascii_pair;
    if (__builtin_expect(m->is_raw_utf8, 0)) {
        uint8_t or_all = 0u;
        for (int i = 0; i < len; i++) or_all |= s[i];
        if (__builtin_expect(or_all < 0x80u, 1)) {
            n = len;
            for (int i = 0; i < n; i++) ids[i] = b2id[s[i]];
            for (int i = 0; i + 1 < n; i++) pmv[i] = ap[((uint32_t)s[i] << 7) | s[i + 1]];
        } else {
            n = (int)raw_utf8_init_syms(m, s, (size_t)len, ids);
            for (int i = 0; i + 1 < n; i++) pmv[i] = merge_lookup(m, (uint32_t)ids[i], (uint32_t)ids[i + 1]);
        }
    } else {
        n = len;
        for (int i = 0; i < n; i++) ids[i] = b2id[s[i]];
        for (int i = 0; i + 1 < n; i++) {
            uint8_t a = s[i], b = s[i + 1];
            if (__builtin_expect((a | b) < 0x80u, 1)) {
                pmv[i] = ap[((uint32_t)a << 7) | b];
            } else {
                pmv[i] = merge_lookup(m, (uint32_t)ids[i], (uint32_t)ids[i + 1]);
            }
        }
    }

    while (n > 1) {
        uint64_t best_mv = UINT64_MAX;
        int best_pos = -1;
        for (int i = 0; i + 1 < n; i++) {
            if (pmv[i] < best_mv) {
                best_mv = pmv[i];
                best_pos = i;
            }
        }
        if (best_pos < 0) break;
        ids[best_pos] = (int32_t)(uint32_t)best_mv;
        for (int i = best_pos + 1; i + 1 < n; i++) ids[i] = ids[i + 1];
        for (int i = best_pos; i + 2 < n; i++) pmv[i] = pmv[i + 1];
        n--;
        if (best_pos > 0) {
            pmv[best_pos - 1] = merge_lookup(m, (uint32_t)ids[best_pos - 1], (uint32_t)ids[best_pos]);
        }
        if (best_pos + 1 < n) {
            pmv[best_pos] = merge_lookup(m, (uint32_t)ids[best_pos], (uint32_t)ids[best_pos + 1]);
        }
    }
    return n;
}

/* Resolve pre-token len 2..64 via lazy-verified vocab_ht + wait-free shared OOV cache + exact BPE */
NP_INTERNAL int bpe_resolve_small(const BpeModel *m, const uint8_t *s, uint32_t len, uint64_t h, int32_t *ids) {
    if (!m->is_raw_utf8) {
        int32_t vid = vocab_lookup(m, s, len, h);
        if (vid >= 0) {
            if (m->ignore_merges) {
                ids[0] = vid;
                return 1;
            }
            uint8_t st = __atomic_load_n(&m->vocab_state[vid], __ATOMIC_RELAXED);
            if (__builtin_expect(st == 1u, 1)) {
                ids[0] = vid;
                return 1;
            }
            if (st == 0u) {
                int n = bpe_merge_small_cached(m, s, (int)len, ids);
                __atomic_store_n(&m->vocab_state[vid], (n == 1 && ids[0] == vid) ? 1u : 2u, __ATOMIC_RELAXED);
                return n;
            }
        }
    } else if (len <= 64u) {
        uint8_t or_all = 0u;
        for (uint32_t i = 0; i < len; i++) or_all |= s[i];
        if (__builtin_expect(or_all < 0x80u, 1)) {
            uint8_t sp_buf[196];
            uint32_t sp_len = 0u;
            for (uint32_t i = 0; i < len; i++) {
                if (s[i] == ' ') {
                    sp_buf[sp_len++] = 0xE2u;
                    sp_buf[sp_len++] = 0x96u;
                    sp_buf[sp_len++] = 0x81u;
                } else {
                    sp_buf[sp_len++] = s[i];
                }
            }
            int32_t vid = vocab_lookup(m, sp_buf, sp_len, hash_bytes64(sp_buf, sp_len));
            if (vid >= 0) {
                if (m->ignore_merges) {
                    ids[0] = vid;
                    return 1;
                }
                uint8_t st = __atomic_load_n(&m->vocab_state[vid], __ATOMIC_RELAXED);
                if (__builtin_expect(st == 1u, 1)) {
                    ids[0] = vid;
                    return 1;
                }
                if (st == 0u) {
                    int n = bpe_merge_small_cached(m, s, (int)len, ids);
                    __atomic_store_n(&m->vocab_state[vid], (n == 1 && ids[0] == vid) ? 1u : 2u, __ATOMIC_RELAXED);
                    return n;
                }
            }
        }
    }

    /* Check shared wait-free 512K OOV cache (4 linear probes for ultra-low collision rate) */
    OovSlot *target = NULL;
    uint32_t base_idx = (uint32_t)h & OOV_HT_MASK;
    for (uint32_t probe = 0; probe < 4u; probe++) {
        OovSlot *sl = &m->oov_ht[(base_idx + probe) & OOV_HT_MASK];
        uint64_t sh = __atomic_load_n(&sl->hash, __ATOMIC_ACQUIRE);
        if (sh == h) {
            uint32_t sm = sl->str_meta;
            if ((sm >> 24) == len && memcmp(m->oov_str_arena + (sm & 0xFFFFFFu), s, len) == 0) {
                uint32_t tm = sl->tok_meta;
                int n = (int)(tm >> 22);
                memcpy(ids, m->oov_tok_arena + (tm & 0x3FFFFFu), (size_t)n * sizeof(int32_t));
                return n;
            }
        } else if (sh == 0ULL) {
            if (!target) target = sl;
            break;
        }
    }

    int n = bpe_merge_small_cached(m, s, (int)len, ids);

    /* Publish to first empty slot (write-once lock-free protocol) */
    if (target) {
        uint64_t expected = 0ULL;
        if (__atomic_compare_exchange_n(&target->hash, &expected, 1ULL, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            size_t soff = __atomic_fetch_add(&m->oov_pos[0], (size_t)len, __ATOMIC_RELAXED);
            size_t toff = __atomic_fetch_add(&m->oov_pos[1], (size_t)n, __ATOMIC_RELAXED);
            if (soff + (size_t)len <= OOV_STR_CAP && toff + (size_t)n <= OOV_TOK_CAP) {
                memcpy(m->oov_str_arena + soff, s, len);
                memcpy(m->oov_tok_arena + toff, ids, (size_t)n * sizeof(int32_t));
                target->str_meta = (len << 24) | (uint32_t)soff;
                target->tok_meta = ((uint32_t)n << 22) | (uint32_t)toff;
                __atomic_store_n(&target->hash, h, __ATOMIC_RELEASE);
            } else {
                __atomic_store_n(&target->hash, 0ULL, __ATOMIC_RELEASE);
            }
        }
    }
    return n;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_4A)
static inline int32_t *emit_med_slot(const MedSlot *sl, const PtCache *c, int32_t *dst) {
    uint32_t v = sl->val;
    if (__builtin_expect((v & 0x80000000u) == 0u, 1)) {
        *dst++ = (int32_t)v;
        return dst;
    }
    uint32_t tcnt = (v >> 22) & 0x1FFu;
    uint32_t toff = v & 0x3FFFFFu;
    memcpy(dst, c->tok_arena + toff, (size_t)tcnt * sizeof(int32_t));
    return dst + tcnt;
}

static inline uint64_t hash_short15(uint64_t k0, uint64_t k1, size_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)len;
    if (len >= 8u) {
        h ^= k0;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        if (len > 8u) {
            uint64_t rem = k1 & 0x00FFFFFFFFFFFFFFULL;
            h ^= rem;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
        }
    } else {
        h ^= k0;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (h <= 1ULL) ? 2ULL : h;
}

NP_INTERNAL int32_t *bpe_emit_short_miss(
    const BpeModel *m, PtCache *c, const uint8_t *s, uint32_t len, uint64_t k0, uint64_t k1, Short16Set *set, int32_t *dst
) {
    int32_t ids[16];
    int n = bpe_resolve_small(m, s, len, hash_short15(k0, k1, (size_t)len), ids);
    for (int i = 0; i < n; i++) dst[i] = ids[i];
    if (n == 1) {
        set->w2 = set->w1;
        set->w1 = set->w0;
        set->w0.k0 = k0;
        set->w0.k1 = k1;
        set->w0.val = (uint32_t)ids[0];
    } else if (c->tok_pos + (size_t)n <= c->tok_cap) {
        uint32_t toff = (uint32_t)c->tok_pos;
        memcpy(c->tok_arena + toff, ids, (size_t)n * sizeof(int32_t));
        c->tok_pos += (size_t)n;
        set->w2 = set->w1;
        set->w1 = set->w0;
        set->w0.k0 = k0;
        set->w0.k1 = k1;
        set->w0.val = 0x80000000u | ((uint32_t)n << 22) | toff;
    }
    return dst + n;
}

NP_INTERNAL int32_t *bpe_emit_pretoken_slow(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst
) {
    if (len == 0u) return dst;
    if (len == 1u) {
        *dst++ = m->byte_to_id[s[0]];
        return dst;
    }
    if (__builtin_expect(c == NULL, 0)) {
        if (len <= 64u) {
            int32_t ids[64];
            int n = bpe_resolve_small(m, s, (uint32_t)len, hash_bytes64(s, len), ids);
            memcpy(dst, ids, (size_t)n * sizeof(int32_t));
            return dst + n;
        }
        goto handle_long;
    }

    if (__builtin_expect(len <= 15u, 1)) {
        uint64_t k0 = 0ULL;
        uint64_t k1 = (uint64_t)len << 56;
        size_t n0 = (len < 8u) ? len : 8u;
        for (size_t i = 0; i < n0; i++) k0 |= ((uint64_t)s[i]) << (8u * i);
        for (size_t i = 8u; i < len; i++) k1 |= ((uint64_t)s[i]) << (8u * (i - 8u));
        uint32_t idx = (uint32_t)(((k0 ^ (k1 * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL) >> (64 - SHORT16_SET_BITS));
        return bpe_emit_short_miss(m, c, s, (uint32_t)len, k0, k1, &c->s_sets[idx], dst);
    }

    /* 2-way Medium cache (16 <= len <= 64) */
    if (__builtin_expect(len <= 64u, 1)) {
        uint64_t h = hash_bytes64(s, len);
        uint32_t idx = (uint32_t)h & MED_SET_MASK;
        MedSet *set = &c->m_sets[idx];
        if (__builtin_expect(set->w0.hash == h, 1)) {
            uint32_t ex = set->w0.extra;
            if (__builtin_expect((ex >> 23) == (uint32_t)len && memcmp(c->str_arena + (ex & 0x7FFFFFu), s, len) == 0, 1)) {
                return emit_med_slot(&set->w0, c, dst);
            }
        }
        if (set->w1.hash == h) {
            uint32_t ex = set->w1.extra;
            if ((ex >> 23) == (uint32_t)len && memcmp(c->str_arena + (ex & 0x7FFFFFu), s, len) == 0) {
                MedSlot tmp = set->w1;
                set->w1 = set->w0;
                set->w0 = tmp;
                return emit_med_slot(&set->w0, c, dst);
            }
        }
        int32_t ids[64];
        int n = bpe_resolve_small(m, s, (uint32_t)len, h, ids);
        memcpy(dst, ids, (size_t)n * sizeof(int32_t));
        if (c->str_pos + len <= c->str_cap) {
            if (n == 1) {
                uint32_t soff = (uint32_t)c->str_pos;
                memcpy(c->str_arena + soff, s, len);
                c->str_pos += len;
                set->w1 = set->w0;
                set->w0.hash = h;
                set->w0.extra = ((uint32_t)len << 23) | soff;
                set->w0.val = (uint32_t)ids[0];
            } else if (c->tok_pos + (size_t)n <= c->tok_cap) {
                uint32_t soff = (uint32_t)c->str_pos;
                memcpy(c->str_arena + soff, s, len);
                c->str_pos += len;
                uint32_t toff = (uint32_t)c->tok_pos;
                memcpy(c->tok_arena + toff, ids, (size_t)n * sizeof(int32_t));
                c->tok_pos += (size_t)n;
                set->w1 = set->w0;
                set->w0.hash = h;
                set->w0.extra = ((uint32_t)len << 23) | soff;
                set->w0.val = 0x80000000u | ((uint32_t)n << 22) | toff;
            }
        }
        return dst + n;
    }

handle_long:
    /* Rare long pre-token (> 64 bytes) */
    if (!m->is_raw_utf8 && len <= 255u) {
        int32_t vid = vocab_lookup(m, s, (uint32_t)len, hash_bytes64(s, len));
        if (vid >= 0) {
            if (m->ignore_merges || __atomic_load_n(&m->vocab_state[vid], __ATOMIC_RELAXED) == 1u) {
                *dst++ = vid;
                return dst;
            }
        }
    }
    int32_t *tmp = NULL;
    size_t tcap = 0;
    int cnt = bpe_encode_long_uncached(m, s, len, &tmp, &tcap);
    if (cnt > 0) {
        memcpy(dst, tmp, (size_t)cnt * sizeof(int32_t));
        dst += cnt;
    }
    free(tmp);
    return dst;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5Q) || defined(NP_PART_5O) || defined(NP_PART_5G)
static inline int32_t *emit_short_slot(const Short16Slot *sl, const PtCache *c, int32_t *dst) {
    uint32_t v = sl->val;
    if (__builtin_expect((v & 0x80000000u) == 0u, 1)) {
        *dst++ = (int32_t)v;
        return dst;
    }
    uint32_t tcnt = (v >> 22) & 0x1FFu;
    uint32_t toff = v & 0x3FFFFFu;
    memcpy(dst, c->tok_arena + toff, (size_t)tcnt * sizeof(int32_t));
    return dst + tcnt;
}

typedef struct {
    const uint8_t *s;
    uint64_t k0;
    uint64_t k1;
    uint32_t idx;
    uint32_t len;
} PtPend;

static inline int32_t *flush_pt_batch(
    const BpeModel *m, PtCache *c, const PtPend *q, int nq, int32_t *dst
) {
    for (int i = 0; i < nq; i++) {
        uint32_t len = q[i].len;
        if (len == 1u) {
            *dst++ = m->byte_to_id[q[i].s[0]];
            continue;
        }
        if (__builtin_expect(len <= 15u, 1)) {
            uint64_t k0 = q[i].k0, k1 = q[i].k1;
            Short16Set *set = &c->s_sets[q[i].idx];
            if (__builtin_expect(set->w0.k0 == k0 && set->w0.k1 == k1, 1)) {
                dst = emit_short_slot(&set->w0, c, dst);
                continue;
            }
            if (set->w1.k0 == k0 && set->w1.k1 == k1) {
                Short16Slot tmp = set->w1;
                set->w1 = set->w0;
                set->w0 = tmp;
                dst = emit_short_slot(&set->w0, c, dst);
                continue;
            }
            if (set->w2.k0 == k0 && set->w2.k1 == k1) {
                Short16Slot tmp = set->w2;
                set->w2 = set->w1;
                set->w1 = set->w0;
                set->w0 = tmp;
                dst = emit_short_slot(&set->w0, c, dst);
                continue;
            }
            dst = bpe_emit_short_miss(m, c, q[i].s, len, k0, k1, set, dst);
            continue;
        }
        dst = bpe_emit_pretoken_slow(m, c, q[i].s, len, dst);
    }
    return dst;
}

static inline void enqueue_pt_prefetch(
    const PtCache *c, PtPend *slot, const uint8_t *s, size_t len, const uint8_t *seg_end
) {
    slot->s = s;
    slot->len = (uint32_t)len;
    if (__builtin_expect(len >= 2u && len <= 15u, 1)) {
        uint64_t k0, k1;
        if (__builtin_expect(s + 16 <= seg_end, 1)) {
            uint64_t w0, w1;
            memcpy(&w0, s, 8);
            memcpy(&w1, s + 8, 8);
            k0 = w0 & g_mask0[len];
            k1 = (w1 & g_mask1[len]) | ((uint64_t)len << 56);
        } else {
            k0 = 0ULL;
            k1 = (uint64_t)len << 56;
            size_t n0 = (len < 8u) ? len : 8u;
            for (size_t i = 0; i < n0; i++) k0 |= ((uint64_t)s[i]) << (8u * i);
            for (size_t i = 8u; i < len; i++) k1 |= ((uint64_t)s[i]) << (8u * (i - 8u));
        }
        uint32_t idx = (uint32_t)(((k0 ^ (k1 * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL) >> (64 - SHORT16_SET_BITS));
        slot->k0 = k0;
        slot->k1 = k1;
        slot->idx = idx;
        __builtin_prefetch(&c->s_sets[idx], 0, 3);
    }
}

/* Precondition: dst has at least `len` writable int32 slots (guaranteed by ByteLevel/raw-UTF8 invariant). */
static inline int32_t *bpe_emit_pretoken(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, const uint8_t *seg_end, int32_t *dst
) {
    if (len == 0u) return dst;
    if (len == 1u) {
        *dst++ = m->byte_to_id[s[0]];
        return dst;
    }
    if (__builtin_expect(c != NULL && len <= 15u, 1)) {
        uint64_t k0, k1;
        if (__builtin_expect(s + 16 <= seg_end, 1)) {
            uint64_t w0, w1;
            memcpy(&w0, s, 8);
            memcpy(&w1, s + 8, 8);
            k0 = w0 & g_mask0[len];
            k1 = (w1 & g_mask1[len]) | ((uint64_t)len << 56);
        } else {
            k0 = 0ULL;
            k1 = (uint64_t)len << 56;
            size_t n0 = (len < 8u) ? len : 8u;
            for (size_t i = 0; i < n0; i++) k0 |= ((uint64_t)s[i]) << (8u * i);
            for (size_t i = 8u; i < len; i++) k1 |= ((uint64_t)s[i]) << (8u * (i - 8u));
        }
        uint32_t idx = (uint32_t)(((k0 ^ (k1 * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL) >> (64 - SHORT16_SET_BITS));
        Short16Set *set = &c->s_sets[idx];
        if (__builtin_expect(set->w0.k0 == k0 && set->w0.k1 == k1, 1)) {
            return emit_short_slot(&set->w0, c, dst);
        }
        if (set->w1.k0 == k0 && set->w1.k1 == k1) {
            Short16Slot tmp = set->w1;
            set->w1 = set->w0;
            set->w0 = tmp;
            return emit_short_slot(&set->w0, c, dst);
        }
        if (set->w2.k0 == k0 && set->w2.k1 == k1) {
            Short16Slot tmp = set->w2;
            set->w2 = set->w1;
            set->w1 = set->w0;
            set->w0 = tmp;
            return emit_short_slot(&set->w0, c, dst);
        }
        return bpe_emit_short_miss(m, c, s, (uint32_t)len, k0, k1, set, dst);
    }
    return bpe_emit_pretoken_slow(m, c, s, len, dst);
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5Q) || defined(NP_PART_5O)
static inline int match_contraction_ci(const uint8_t *s, size_t rem) {
    if (rem < 2u || s[0] != '\'') return 0;
    uint8_t c1 = s[1];
    if ((c1 >= 'A' && c1 <= 'Z') || (c1 >= 'a' && c1 <= 'z')) {
        uint8_t l1 = c1 | 0x20u;
        if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') return 2;
        if (rem >= 3u) {
            uint8_t c2 = s[2];
            if ((c2 >= 'A' && c2 <= 'Z') || (c2 >= 'a' && c2 <= 'z')) {
                uint8_t l2 = c2 | 0x20u;
                if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) return 3;
            }
        }
    }
    return 0;
}

static inline int is_L(uint8_t c) { return c >= 1u && c <= 3u; }
static inline int is_N(uint8_t c) { return c == 5u; }
static inline int is_WS_or_NL(uint8_t c) { return c >= 6u; }
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5O)
static inline int is_O2_U(uint8_t c) { return c >= 2u && c <= 4u; }
static inline int is_O2_D(uint8_t c) { return c == 1u || c == 3u || c == 4u; }
static inline int is_O2_P_not_LN_NL(uint8_t c) { return c == 0u || c == 4u || c == 6u; }
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5Q)
static inline size_t scan_ascii_letters(const uint8_t *s, size_t p, size_t len) {
#ifdef NP_HAVE_SSE2_VEC
    const np_v16qi v_case = NP_V16(0x20);
    const np_v16qi v_lo = NP_V16('a' - 1);
    const np_v16qi v_hi = NP_V16('z' + 1);
    while (p + 16u <= len) {
        np_v16qi v;
        memcpy(&v, s + p, 16);
        np_v16qi lc = v | v_case;
        np_v16qi ok = (lc > v_lo) & (v_hi > lc);
        uint32_t non = (uint32_t)(~__builtin_ia32_pmovmskb128(ok)) & 0xFFFFu;
        if (__builtin_expect(non != 0u, 1)) {
            return p + (size_t)__builtin_ctz(non);
        }
        p += 16u;
    }
#endif
    while (p < len && g_is_ascii_letter[s[p]]) p++;
    return p;
}

/* Exact Qwen3 / Llama3 pre-tokenizer + BPE over a segment containing NO added tokens.
 * All ASCII branches converge on a single shared bpe_emit_pretoken tail for tight L1i footprint & fast compile. */
NP_INTERNAL int32_t *encode_segment_qwen3_llama3(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst, int *nfc_flag, int max_digits
) {
    const uint8_t *seg_end = s + len;
    size_t p = 0;
    PtPend qbuf[8];
    int nq = 0;
    while (p < len) {
        size_t start = p;
        uint8_t b0 = s[p];

        if (__builtin_expect(b0 >= 0x80u, 0)) {
            if (nq > 0) { dst = flush_pt_batch(m, c, qbuf, nq, dst); nq = 0; }
            dst = encode_qwen3_nonascii_one(m, c, s, len, &p, dst, nfc_flag, max_digits);
            continue;
        }
        if (__builtin_expect(b0 == ' ' && p + 1u < len && ((uint8_t)((s[p + 1u] | 0x20u) - 'a') < 26u), 1)) {
            p = scan_ascii_letters(s, p + 2u, len);
            if (__builtin_expect(p < len && s[p] >= 0x80u, 0)) {
                while (p < len) {
                    size_t st;
                    uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                    if (!is_L(cc)) break;
                    p += st;
                }
            }
        } else if ((uint8_t)((b0 | 0x20u) - 'a') < 26u) {
            p = scan_ascii_letters(s, p + 1u, len);
            if (__builtin_expect(p < len && s[p] >= 0x80u, 0)) {
                while (p < len) {
                    size_t st;
                    uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                    if (!is_L(cc)) break;
                    p += st;
                }
            }
        } else if (b0 == '\'') {
            int cm = match_contraction_ci(s + p, len - p);
            if (cm > 0) {
                p += (size_t)cm;
                if (c) {
                    enqueue_pt_prefetch(c, &qbuf[nq++], s + start, p - start, seg_end);
                    if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
                } else {
                    dst = bpe_emit_pretoken(m, c, s + start, p - start, seg_end, dst);
                }
                continue;
            }
            goto qwen_fallback_ascii;
        } else {
        qwen_fallback_ascii:;
            uint8_t cls0 = g_ascii_cls[b0];
            int done = 0;
            if ((cls0 == 0u || cls0 == 6u) && p + 1u < len) {
                size_t st1;
                uint8_t cls1 = char_cls_at(s + p + 1u, len - p - 1u, &st1, nfc_flag);
                if (is_L(cls1)) {
                    p += 1u + st1;
                    while (p < len) {
                        if (g_is_ascii_letter[s[p]]) { p = scan_ascii_letters(s, p + 1u, len); continue; }
                        if (s[p] < 0x80u) break;
                        size_t st;
                        uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                        if (is_L(cc)) { p += st; continue; }
                        break;
                    }
                    done = 1;
                }
            }
            if (!done && cls0 == 5u) {
                p++;
                int digs = 1;
                while (digs < max_digits && p < len) {
                    size_t st;
                    uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                    if (!is_N(cc)) break;
                    p += st; digs++;
                }
                done = 1;
            }
            if (!done && (cls0 == 0u || (b0 == ' ' && p + 1u < len))) {
                size_t q = p;
                int matched = 0;
                if (cls0 == 0u) { q++; matched = 1; }
                else {
                    size_t st1;
                    uint8_t cls1 = char_cls_at(s + p + 1u, len - p - 1u, &st1, nfc_flag);
                    if (cls1 == 0u || cls1 == 4u) { q = p + 1u + st1; matched = 1; }
                }
                if (matched) {
                    while (q < len) {
                        size_t st;
                        uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
                        if (cc == 0u || cc == 4u) { q += st; continue; }
                        break;
                    }
                    while (q < len && (s[q] == '\r' || s[q] == '\n')) q++;
                    p = q;
                    done = 1;
                }
            }
            if (!done) {
                size_t q = p + 1u;
                size_t last_nl_end = (cls0 == 7u) ? q : 0u;
                size_t prev_ws_end = p;
                while (q < len) {
                    size_t st;
                    uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
                    if (!is_WS_or_NL(cc)) break;
                    prev_ws_end = q;
                    q += st;
                    if (cc == 7u) last_nl_end = q;
                }
                if (last_nl_end > 0u) p = last_nl_end;
                else if (q == len) p = q;
                else if (prev_ws_end > start) p = prev_ws_end;
                else p = q;
            }
        }
        if (c) {
            enqueue_pt_prefetch(c, &qbuf[nq++], s + start, p - start, seg_end);
            if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
        } else {
            dst = bpe_emit_pretoken(m, c, s + start, p - start, seg_end, dst);
        }
    }
    if (nq > 0) dst = flush_pt_batch(m, c, qbuf, nq, dst);
    return dst;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5O)
static inline size_t scan_ascii_lower(const uint8_t *s, size_t p, size_t len) {
#ifdef NP_HAVE_SSE2_VEC
    const np_v16qi v_lo = NP_V16('a' - 1);
    const np_v16qi v_hi = NP_V16('z' + 1);
    while (p + 16u <= len) {
        np_v16qi v;
        memcpy(&v, s + p, 16);
        np_v16qi ok = (v > v_lo) & (v_hi > v);
        uint32_t non = (uint32_t)(~__builtin_ia32_pmovmskb128(ok)) & 0xFFFFu;
        if (__builtin_expect(non != 0u, 1)) {
            return p + (size_t)__builtin_ctz(non);
        }
        p += 16u;
    }
#endif
    while (p < len && g_is_ascii_lower[s[p]]) p++;
    return p;
}

static size_t match_o2_b1_body(const uint8_t *s, size_t len, size_t q, int *nfc_flag) {
    size_t p = q;
    size_t last_d_end = 0u;
    while (p < len) {
        size_t st;
        uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
        if (!is_O2_U(cc)) break;
        p += st;
        if (is_O2_D(cc)) last_d_end = p;
    }
    if (p < len) {
        size_t st;
        uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
        if (is_O2_D(cc)) {
            p += st;
            while (p < len) {
                size_t st2;
                uint8_t cc2 = char_cls_at(s + p, len - p, &st2, nfc_flag);
                if (!is_O2_D(cc2)) break;
                p += st2;
            }
            return p;
        }
    }
    return last_d_end;
}

static size_t match_o2_b2_body(const uint8_t *s, size_t len, size_t q, int *nfc_flag) {
    if (q >= len) return 0u;
    size_t st0;
    uint8_t c0 = char_cls_at(s + q, len - q, &st0, nfc_flag);
    if (!is_O2_U(c0)) return 0u;
    size_t p = q + st0;
    while (p < len) {
        size_t st;
        uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
        if (!is_O2_U(cc)) break;
        p += st;
    }
    while (p < len) {
        size_t st;
        uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
        if (!is_O2_D(cc)) break;
        p += st;
    }
    return p;
}

NP_INTERNAL int32_t *encode_segment_o200k_tekken(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst,
    int *nfc_flag, int has_contr, int max_digits
) {
    const uint8_t *seg_end = s + len;
    size_t p = 0;
    PtPend qbuf[8];
    int nq = 0;
    while (p < len) {
        size_t start = p;
        uint8_t b0 = s[p];
        /* Ultra-fast ASCII prose shortcuts: ' ' + [a-z]+, ' ' + [A-Z]+[a-z]*, bare [A-Za-z]+ */
        if (__builtin_expect(b0 == ' ' && p + 1u < len && ((uint8_t)((s[p + 1u] | 0x20u) - 'a') < 26u), 1)) {
            size_t q = p + 1u;
            while (q < len && (uint8_t)(s[q] - 'A') < 26u) q++;
            q = scan_ascii_lower(s, q, len);
            if (__builtin_expect(q == len || s[q] < 0x80u, 1)) {
                if (has_contr && q < len && s[q] == '\'') q += (size_t)match_contraction_ci(s + q, len - q);
                if (c) {
                    enqueue_pt_prefetch(c, &qbuf[nq++], s + start, q - start, seg_end);
                    if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
                } else {
                    dst = bpe_emit_pretoken(m, c, s + start, q - start, seg_end, dst);
                }
                p = q;
                continue;
            }
        } else if ((uint8_t)((b0 | 0x20u) - 'a') < 26u) {
            size_t q = p;
            while (q < len && (uint8_t)(s[q] - 'A') < 26u) q++;
            q = scan_ascii_lower(s, q, len);
            if (__builtin_expect(q == len || s[q] < 0x80u, 1)) {
                if (has_contr && q < len && s[q] == '\'') q += (size_t)match_contraction_ci(s + q, len - q);
                if (c) {
                    enqueue_pt_prefetch(c, &qbuf[nq++], s + start, q - start, seg_end);
                    if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
                } else {
                    dst = bpe_emit_pretoken(m, c, s + start, q - start, seg_end, dst);
                }
                p = q;
                continue;
            }
        }
        if (nq > 0) { dst = flush_pt_batch(m, c, qbuf, nq, dst); nq = 0; }
        size_t st0;
        uint8_t cls0 = char_cls_at(s + p, len - p, &st0, nfc_flag);

        size_t end1 = 0u;
        if (is_O2_P_not_LN_NL(cls0) && p + st0 < len) end1 = match_o2_b1_body(s, len, p + st0, nfc_flag);
        if (end1 == 0u) end1 = match_o2_b1_body(s, len, p, nfc_flag);
        if (end1 > 0u) {
            if (has_contr) end1 += (size_t)match_contraction_ci(s + end1, len - end1);
            dst = bpe_emit_pretoken(m, c, s + start, end1 - start, seg_end, dst);
            p = end1;
            continue;
        }

        size_t end2 = 0u;
        if (is_O2_P_not_LN_NL(cls0) && p + st0 < len) end2 = match_o2_b2_body(s, len, p + st0, nfc_flag);
        if (end2 == 0u) end2 = match_o2_b2_body(s, len, p, nfc_flag);
        if (end2 > 0u) {
            if (has_contr) end2 += (size_t)match_contraction_ci(s + end2, len - end2);
            dst = bpe_emit_pretoken(m, c, s + start, end2 - start, seg_end, dst);
            p = end2;
            continue;
        }

        if (is_N(cls0)) {
            p += st0;
            int digs = 1;
            while (digs < max_digits && p < len) {
                size_t st;
                uint8_t cc = char_cls_at(s + p, len - p, &st, nfc_flag);
                if (!is_N(cc)) break;
                p += st; digs++;
            }
            dst = bpe_emit_pretoken(m, c, s + start, p - start, seg_end, dst);
            continue;
        }

        if (cls0 == 0u || cls0 == 4u || (s[p] == ' ' && p + 1u < len)) {
            size_t q = p;
            int matched = 0;
            if (cls0 == 0u || cls0 == 4u) { q = p + st0; matched = 1; }
            else {
                size_t st1;
                uint8_t cls1 = char_cls_at(s + p + 1u, len - p - 1u, &st1, nfc_flag);
                if (cls1 == 0u || cls1 == 4u) { q = p + 1u + st1; matched = 1; }
            }
            if (matched) {
                while (q < len) {
                    size_t st;
                    uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
                    if (cc == 0u || cc == 4u) { q += st; continue; }
                    break;
                }
                while (q < len && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                dst = bpe_emit_pretoken(m, c, s + start, q - start, seg_end, dst);
                p = q;
                continue;
            }
        }

        {
            size_t q = p + st0;
            size_t last_nl_end = (cls0 == 7u) ? q : 0u;
            size_t prev_ws_end = p;
            while (q < len) {
                size_t st;
                uint8_t cc = char_cls_at(s + q, len - q, &st, nfc_flag);
                if (!is_WS_or_NL(cc)) break;
                prev_ws_end = q;
                q += st;
                if (cc == 7u) last_nl_end = q;
            }
            if (last_nl_end > 0u) p = last_nl_end;
            else if (q == len) p = q;
            else if (prev_ws_end > start) p = prev_ws_end;
            else p = q;
            dst = bpe_emit_pretoken(m, c, s + start, p - start, seg_end, dst);
        }
    }
    if (nq > 0) dst = flush_pt_batch(m, c, qbuf, nq, dst);
    return dst;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_5G)
/* Exact Gemma-4 space-barrier segment splitter using inline AVX2/SSE2 space-bitmask scanning + 8-way prefetch */
NP_INTERNAL int32_t *encode_segment_gemma4(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst
) {
    const uint8_t *seg_end = s + len;
    const uint8_t *no_split = m->sp_no_split;
    size_t start = 0u;
    size_t pos = 1u;
    PtPend qbuf[8];
    int nq = 0;
#if defined(__AVX2__)
    const __m256i vsp32 = _mm256_set1_epi8(' ');
    while (pos + 32u <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vsp32));
        while (mask) {
            uint32_t bit = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            size_t idx = pos + bit;
            if (!no_split[s[idx - 1u]]) {
                if (c) {
                    enqueue_pt_prefetch(c, &qbuf[nq++], s + start, idx - start, seg_end);
                    if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
                } else {
                    dst = bpe_emit_pretoken(m, c, s + start, idx - start, seg_end, dst);
                }
                start = idx;
            }
        }
        pos += 32u;
    }
#elif defined(NP_HAVE_SSE2_VEC)
    const np_v16qi vsp16 = NP_V16(' ');
    while (pos + 16u <= len) {
        np_v16qi v;
        memcpy(&v, s + pos, 16);
        uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128(v == vsp16) & 0xFFFFu;
        while (mask) {
            uint32_t bit = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            size_t idx = pos + bit;
            if (!no_split[s[idx - 1u]]) {
                if (c) {
                    enqueue_pt_prefetch(c, &qbuf[nq++], s + start, idx - start, seg_end);
                    if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
                } else {
                    dst = bpe_emit_pretoken(m, c, s + start, idx - start, seg_end, dst);
                }
                start = idx;
            }
        }
        pos += 16u;
    }
#endif
    while (pos < len) {
        if (s[pos] == ' ' && !no_split[s[pos - 1u]]) {
            if (c) {
                enqueue_pt_prefetch(c, &qbuf[nq++], s + start, pos - start, seg_end);
                if (nq == 8) { dst = flush_pt_batch(m, c, qbuf, 8, dst); nq = 0; }
            } else {
                dst = bpe_emit_pretoken(m, c, s + start, pos - start, seg_end, dst);
            }
            start = pos;
        }
        pos++;
    }
    if (start < len) {
        if (c) {
            enqueue_pt_prefetch(c, &qbuf[nq++], s + start, len - start, seg_end);
        } else {
            dst = bpe_emit_pretoken(m, c, s + start, len - start, seg_end, dst);
        }
    }
    if (nq > 0) dst = flush_pt_batch(m, c, qbuf, nq, dst);
    return dst;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_6)
static inline int32_t *encode_segment(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, int32_t *dst, int *nfc_flag
) {
    (void)nfc_flag;
    if (len == 0u) return dst;
#if !defined(NP_DIALECT_ONLY) || defined(NP_DIALECT_QWEN3)
    if (m->pretok_kind == PRETOK_QWEN3) return encode_segment_qwen3_llama3(m, c, s, len, dst, nfc_flag, 1);
    if (m->pretok_kind == PRETOK_LLAMA3) return encode_segment_qwen3_llama3(m, c, s, len, dst, nfc_flag, 3);
#endif
#if !defined(NP_DIALECT_ONLY) || defined(NP_DIALECT_O200K)
    if (m->pretok_kind == PRETOK_O200K) return encode_segment_o200k_tekken(m, c, s, len, dst, nfc_flag, 1, 3);
    if (m->pretok_kind == PRETOK_TEKKEN) return encode_segment_o200k_tekken(m, c, s, len, dst, nfc_flag, 0, 1);
#endif
#if !defined(NP_DIALECT_ONLY) || defined(NP_DIALECT_GEMMA4)
    if (m->pretok_kind == PRETOK_GEMMA4) return encode_segment_gemma4(m, c, s, len, dst);
#endif
    return dst;
}

static inline size_t find_added_first_byte(const BpeModel *m, const uint8_t *s, size_t pos, size_t len) {
    int n_fb = m->added_n_fb;
    if (n_fb == 1) {
        const uint8_t *hit = (const uint8_t *)memchr(s + pos, m->single_added_fb, len - pos);
        return hit ? (size_t)(hit - s) : len;
    }
    if (n_fb == 2) {
        uint8_t b0 = m->added_fbs[0], b1 = m->added_fbs[1];
#if defined(__AVX2__)
        const __m256i v0 = _mm256_set1_epi8((char)b0);
        const __m256i v1 = _mm256_set1_epi8((char)b1);
        while (pos + 32u <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1))
            );
            if (__builtin_expect(mask != 0u, 0)) return pos + (size_t)__builtin_ctz(mask);
            pos += 32u;
        }
#elif defined(NP_HAVE_SSE2_VEC)
        const np_v16qi v0 = NP_V16(b0);
        const np_v16qi v1 = NP_V16(b1);
        while (pos + 16u <= len) {
            np_v16qi v;
            memcpy(&v, s + pos, 16);
            uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128((v == v0) | (v == v1)) & 0xFFFFu;
            if (__builtin_expect(mask != 0u, 0)) return pos + (size_t)__builtin_ctz(mask);
            pos += 16u;
        }
#endif
        while (pos < len && s[pos] != b0 && s[pos] != b1) pos++;
        return pos;
    }
    if (n_fb > 2 && n_fb <= 4) {
#if defined(__AVX2__)
        uint8_t b0 = m->added_fbs[0], b1 = m->added_fbs[1], b2 = m->added_fbs[2];
        uint8_t b3 = (n_fb == 4) ? m->added_fbs[3] : b2;
        const __m256i v0 = _mm256_set1_epi8((char)b0);
        const __m256i v1 = _mm256_set1_epi8((char)b1);
        const __m256i v2 = _mm256_set1_epi8((char)b2);
        const __m256i v3 = _mm256_set1_epi8((char)b3);
        while (pos + 32u <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
            __m256i eq = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v2), _mm256_cmpeq_epi8(v, v3))
            );
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
            if (__builtin_expect(mask != 0u, 0)) return pos + (size_t)__builtin_ctz(mask);
            pos += 32u;
        }
#elif defined(NP_HAVE_SSE2_VEC)
        uint8_t b0 = m->added_fbs[0], b1 = m->added_fbs[1], b2 = m->added_fbs[2];
        uint8_t b3 = (n_fb == 4) ? m->added_fbs[3] : b2;
        const np_v16qi v0 = NP_V16(b0), v1 = NP_V16(b1), v2 = NP_V16(b2), v3 = NP_V16(b3);
        while (pos + 16u <= len) {
            np_v16qi v;
            memcpy(&v, s + pos, 16);
            uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128(
                (v == v0) | (v == v1) | (v == v2) | (v == v3)
            ) & 0xFFFFu;
            if (__builtin_expect(mask != 0u, 0)) return pos + (size_t)__builtin_ctz(mask);
            pos += 16u;
        }
#endif
        while (pos < len && !m->added_first[s[pos]]) pos++;
        return pos;
    }
    while (pos < len && !m->added_first[s[pos]]) pos++;
    return pos;
}

/* Precondition: out has at least `len` writable int32 slots (ByteLevel invariant: <= 1 tok/byte). */
NP_INTERNAL int encode_document(
    const BpeModel *m, PtCache *c, const uint8_t *s, size_t len, TokVec *out, int *nfc_flag
) {
    if (len == 0u) return 0;
    if (len > (size_t)0x1FFFFFFFu) return -1;
    if (tokvec_ensure(out, len) != 0) return -1;
    int32_t *dst = out->data + out->len;

    if (m->n_added == 0) {
        dst = encode_segment(m, c, s, len, dst, nfc_flag);
        out->len = (size_t)(dst - out->data);
        return 0;
    }

    size_t seg_start = 0;
    size_t pos = 0;

    while (pos < len) {
        pos = find_added_first_byte(m, s, pos, len);
        if (pos >= len) break;
        uint8_t fb = s[pos];
        int32_t st = m->added_bkt_start[fb];
        int32_t cnt = m->added_bkt_count[fb];
        size_t rem = len - pos;
        int matched = 0;
        for (int32_t i = 0; i < cnt; i++) {
            AddedTok at = m->added_toks[st + i];
            if (at.len <= rem && memcmp(s + pos, m->added_arena + at.off, at.len) == 0) {
                if (pos > seg_start) dst = encode_segment(m, c, s + seg_start, pos - seg_start, dst, nfc_flag);
                *dst++ = (int32_t)at.id;
                pos += at.len;
                seg_start = pos;
                matched = 1;
                break;
            }
        }
        if (!matched) pos++;
    }
    if (seg_start < len) dst = encode_segment(m, c, s + seg_start, len - seg_start, dst, nfc_flag);
    out->len = (size_t)(dst - out->data);
    return 0;
}
#endif

/* =========================================================================
 * 5. Entry Point B: Tokenize Arrow String Chunks -> Arrow (input_ids) Chunks
 * ========================================================================= */

typedef struct TokSlab {
    int32_t *data;
    size_t used;
    size_t cap;
    struct TokSlab *next;
} TokSlab;

typedef struct {
    int32_t *tok_offs;
    int32_t *tok_vals;
    int32_t n_valid;
    int32_t n_orig;
    int32_t err;
    int32_t owns_tok_vals;
    /* Suspect full docs for exact NFC verification / patching */
    int32_t *sus_local_idx;
    uint8_t *sus_bytes;
    int32_t *sus_offs;
    int32_t n_sus;
} TokPage;

typedef struct {
    TokPage *pages;
    int32_t n_data_pages;
    int64_t total_valid;
    int64_t total_orig;
    int64_t *page_valid_prefix;
    TokSlab *slabs;
} FusedTokHandle;

void fused_tok_free(void *ptr);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_6)
int32_t bpe_encode_single(void *model_ptr, const uint8_t *s, int32_t slen, int32_t **out_ids, int32_t *out_len) {
    if (!model_ptr || slen < 0) return -1;
    const BpeModel *m = (const BpeModel *)model_ptr;
    TokVec tv = { NULL, 0, 0 };
    if (slen > 0) {
        tv.cap = (size_t)slen;
        tv.data = (int32_t *)malloc(tv.cap * sizeof(int32_t));
        if (!tv.data) return -2;
    }
    int dummy_nfc = 0;
    if (encode_document(m, NULL, s, (size_t)slen, &tv, &dummy_nfc) != 0 || tv.len > (size_t)0x7FFFFFFFu) {
        free(tv.data);
        return -3;
    }
    *out_ids = tv.data;
    *out_len = (int32_t)tv.len;
    return 0;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_10)

typedef struct {
    const void *offs_ptr;
    const uint8_t *data_ptr;
    int64_t n_rows;
    int64_t row_offset;
    int32_t is_large;
} ArrowStrChunkIn;

typedef struct {
    int32_t *offs_ptr;
    int32_t *vals_ptr;
    int64_t n_rows;
    int64_t n_toks;
    int64_t *suspect_rows;
    int64_t n_suspect;
    uint8_t *sus_win_bytes;
    int32_t *sus_win_offs;
    int64_t sus_win_total;
    int64_t r_start;
    int64_t r_end;
    int32_t err;
} TokChunkOut;

typedef struct {
    const BpeModel *model;
    const ArrowStrChunkIn *in_chunks;
    int32_t n_in_chunks;
    int64_t r_start;
    int64_t r_end;
    int32_t eos_id;
    int32_t add_eos;
    int32_t truncate;
    int32_t max_length;
    TokChunkOut *out;
} TokWorkerArgs;

static void *tokenize_arrow_worker(void *arg) {
    TokWorkerArgs *a = (TokWorkerArgs *)arg;
    TokChunkOut *out = a->out;
    memset(out, 0, sizeof(*out));
    out->r_start = a->r_start;
    out->r_end = a->r_end;
    int64_t my_rows = a->r_end - a->r_start;
    if (my_rows <= 0) return NULL;

    PtCache cache;
    if (pt_cache_init(&cache) != 0) { out->err = -1; return NULL; }

    int32_t *out_offs = (int32_t *)malloc((size_t)(my_rows + 1) * sizeof(int32_t));
    /* Pre-compute exact byte span of [r_start, r_end) so tv.data never triggers realloc storms. */
    size_t span_bytes = 0;
    {
        int32_t sci = 0;
        int64_t scb = 0;
        while (sci < a->n_in_chunks && scb + a->in_chunks[sci].n_rows <= a->r_start) {
            scb += a->in_chunks[sci].n_rows;
            sci++;
        }
        int64_t cur_r = a->r_start;
        while (cur_r < a->r_end && sci < a->n_in_chunks) {
            const ArrowStrChunkIn *ch = &a->in_chunks[sci];
            int64_t ch_end = scb + ch->n_rows;
            int64_t take_end = (a->r_end < ch_end) ? a->r_end : ch_end;
            int64_t lr0 = (cur_r - scb) + ch->row_offset;
            int64_t lr1 = (take_end - scb) + ch->row_offset;
            if (ch->is_large) {
                const int64_t *o64 = (const int64_t *)ch->offs_ptr;
                span_bytes += (size_t)(o64[lr1] - o64[lr0]);
            } else {
                const int32_t *o32 = (const int32_t *)ch->offs_ptr;
                span_bytes += (size_t)(o32[lr1] - o32[lr0]);
            }
            cur_r = take_end;
            scb = ch_end;
            sci++;
        }
    }
    TokVec tv;
    tv.cap = (span_bytes / 3u) + (size_t)my_rows + 4096u;
    tv.data = (int32_t *)np_alloc_huge(tv.cap * sizeof(int32_t));
    tv.len = 0u;
    size_t sus_cap = 0u;
    int64_t *sus = NULL;
    int32_t *sus_woffs = NULL;
    uint8_t *sus_wbytes = NULL;
    size_t sus_wpos = 0u, sus_wcap = 0u;
    int64_t n_sus = 0;

    if (!out_offs || !tv.data) {
        free(out_offs); free(tv.data); pt_cache_free(&cache);
        out->err = -2; return NULL;
    }
    out_offs[0] = 0;
    int64_t kept = 0;
    int32_t cap_len = a->truncate
        ? (a->max_length > 0 ? (a->add_eos ? (a->max_length - 1) : a->max_length) : 0)
        : -1;
    int check_nfc = (a->model->norm_kind == NORM_NFC);

    int32_t ci = 0;
    int64_t chunk_base = 0;
    while (ci < a->n_in_chunks && chunk_base + a->in_chunks[ci].n_rows <= a->r_start) {
        chunk_base += a->in_chunks[ci].n_rows;
        ci++;
    }

    for (int64_t gr = a->r_start; gr < a->r_end; gr++) {
        while (gr >= chunk_base + a->in_chunks[ci].n_rows) {
            chunk_base += a->in_chunks[ci].n_rows;
            ci++;
        }
        const ArrowStrChunkIn *ch = &a->in_chunks[ci];
        int64_t lr = (gr - chunk_base) + ch->row_offset;
        int64_t s0, s1;
        if (ch->is_large) {
            const int64_t *o64 = (const int64_t *)ch->offs_ptr;
            s0 = o64[lr]; s1 = o64[lr + 1];
        } else {
            const int32_t *o32 = (const int32_t *)ch->offs_ptr;
            s0 = o32[lr]; s1 = o32[lr + 1];
        }
        size_t slen = (size_t)(s1 - s0);
        if (slen == 0u) continue;

        size_t before = tv.len;
        int nfc_flag = 0;
        if (encode_document(a->model, &cache, ch->data_ptr + s0, slen, &tv, &nfc_flag) != 0) {
            out->err = -3; break;
        }
        if (__builtin_expect(check_nfc && nfc_flag, 0)) {
            if ((size_t)n_sus >= sus_cap) {
                size_t ncap = sus_cap ? (sus_cap * 2u) : 32u;
                int64_t *ns = (int64_t *)realloc(sus, ncap * sizeof(int64_t));
                if (!ns) { out->err = -5; break; }
                sus = ns;
                int32_t *nw = (int32_t *)realloc(sus_woffs, (ncap + 1u) * sizeof(int32_t));
                if (!nw) { out->err = -5; break; }
                sus_woffs = nw;
                sus_cap = ncap;
                if (n_sus == 0) sus_woffs[0] = 0;
            }
            if (append_non_ascii_window(ch->data_ptr + s0, slen, &sus_wbytes, &sus_wpos, &sus_wcap) != 0 ||
                sus_wpos >= 0x7FFFFFFFu) {
                out->err = -6; break;
            }
            sus[n_sus++] = gr;
            sus_woffs[n_sus] = (int32_t)sus_wpos;
        }
        if (cap_len >= 0 && (int64_t)(tv.len - before) > (int64_t)cap_len) tv.len = before + (size_t)cap_len;
        if (a->add_eos) {
            if (tokvec_ensure(&tv, 1u) != 0) { out->err = -3; break; }
            tv.data[tv.len++] = a->eos_id;
        }
        if (tv.len == before) continue;
        if (tv.len >= 0x7FFFFFFFu) { out->err = -4; break; }
        kept++;
        out_offs[kept] = (int32_t)tv.len;
    }

    pt_cache_free(&cache);
    if (out->err != 0) {
        free(out_offs); free(tv.data); free(sus); free(sus_woffs); free(sus_wbytes);
        return NULL;
    }
    out->offs_ptr = out_offs; out->vals_ptr = tv.data;
    out->n_rows = kept; out->n_toks = (int64_t)tv.len;
    out->suspect_rows = sus; out->n_suspect = n_sus;
    out->sus_win_bytes = sus_wbytes; out->sus_win_offs = sus_woffs; out->sus_win_total = (int64_t)sus_wpos;
    return NULL;
}

static inline int64_t chunk_byte_at(const ArrowStrChunkIn *ch, int64_t local_row) {
    if (ch->is_large) {
        const int64_t *o64 = (const int64_t *)ch->offs_ptr;
        return o64[ch->row_offset + local_row] - o64[ch->row_offset];
    } else {
        const int32_t *o32 = (const int32_t *)ch->offs_ptr;
        return (int64_t)(o32[ch->row_offset + local_row] - o32[ch->row_offset]);
    }
}

int32_t bpe_tokenize_arrow_chunks(
    void *model_ptr,
    const ArrowStrChunkIn *in_chunks,
    int32_t n_in_chunks,
    int64_t total_rows,
    int32_t eos_id,
    int32_t add_eos,
    int32_t truncate,
    int32_t max_length,
    int32_t n_threads,
    TokChunkOut *out_chunks,
    int32_t *out_n_chunks
) {
    if (!model_ptr || total_rows <= 0 || n_in_chunks <= 0) { *out_n_chunks = 0; return 0; }
    const BpeModel *m = (const BpeModel *)model_ptr;
    int32_t nw = (n_threads < total_rows) ? n_threads : (int32_t)total_rows;
    if (nw < 1) nw = 1;
    if (nw > 128) nw = 128;

    /* Compute byte-balanced row boundaries via binary search over Arrow offsets (O(nw * log N)). */
    int64_t *ch_byte_prefix = (int64_t *)malloc((size_t)(n_in_chunks + 1) * sizeof(int64_t));
    int64_t *ch_row_prefix = (int64_t *)malloc((size_t)(n_in_chunks + 1) * sizeof(int64_t));
    if (!ch_byte_prefix || !ch_row_prefix) { free(ch_byte_prefix); free(ch_row_prefix); return -1; }
    ch_byte_prefix[0] = 0;
    ch_row_prefix[0] = 0;
    for (int32_t c = 0; c < n_in_chunks; c++) {
        ch_byte_prefix[c + 1] = ch_byte_prefix[c] + chunk_byte_at(&in_chunks[c], in_chunks[c].n_rows);
        ch_row_prefix[c + 1] = ch_row_prefix[c] + in_chunks[c].n_rows;
    }
    int64_t total_bytes = ch_byte_prefix[n_in_chunks];

    int64_t splits[129];
    splits[0] = 0;
    splits[nw] = total_rows;
    if (total_bytes > 0) {
        int32_t ci = 0;
        for (int32_t w = 1; w < nw; w++) {
            int64_t target = (int64_t)(((uint64_t)total_bytes * (uint64_t)w) / (uint64_t)nw);
            while (ci + 1 < n_in_chunks && ch_byte_prefix[ci + 1] < target) ci++;
            int64_t rem_b = target - ch_byte_prefix[ci];
            int64_t lo = 0, hi = in_chunks[ci].n_rows;
            while (lo < hi) {
                int64_t mid = lo + ((hi - lo) >> 1);
                if (chunk_byte_at(&in_chunks[ci], mid) < rem_b) lo = mid + 1;
                else hi = mid;
            }
            int64_t gr = ch_row_prefix[ci] + lo;
            if (gr < splits[w - 1]) gr = splits[w - 1];
            if (gr > total_rows) gr = total_rows;
            splits[w] = gr;
        }
    } else {
        int64_t base = total_rows / nw, rem = total_rows % nw, cur = 0;
        for (int32_t w = 0; w < nw; w++) {
            splits[w] = cur;
            cur += base + (w < rem ? 1 : 0);
        }
    }
    free(ch_byte_prefix);
    free(ch_row_prefix);

    pthread_t tids[128];
    TokWorkerArgs wargs[128];
    int32_t active = 0;
    for (int32_t w = 0; w < nw; w++) {
        if (splits[w + 1] <= splits[w]) continue;
        wargs[active].model = m; wargs[active].in_chunks = in_chunks; wargs[active].n_in_chunks = n_in_chunks;
        wargs[active].r_start = splits[w]; wargs[active].r_end = splits[w + 1];
        wargs[active].eos_id = eos_id; wargs[active].add_eos = add_eos;
        wargs[active].truncate = truncate; wargs[active].max_length = max_length;
        wargs[active].out = &out_chunks[active];
        active++;
    }
    if (active == 0) { *out_n_chunks = 0; return 0; }
    int32_t created = 0;
    for (int32_t w = 0; w < active; w++) {
        if (active == 1) tokenize_arrow_worker(&wargs[w]);
        else {
            if (pthread_create(&tids[w], NULL, tokenize_arrow_worker, &wargs[w]) != 0) {
                NP_CHK_THREAD_JOIN(tids, created);
                for (int32_t j = 0; j < active; j++) {
                    free(out_chunks[j].offs_ptr); free(out_chunks[j].vals_ptr);
                    free(out_chunks[j].suspect_rows); free(out_chunks[j].sus_win_bytes); free(out_chunks[j].sus_win_offs);
                    memset(&out_chunks[j], 0, sizeof(TokChunkOut));
                }
                *out_n_chunks = 0;
                return -2;
            }
            created++;
        }
    }
    if (active > 1) NP_CHK_THREAD_JOIN(tids, created);

    int32_t err = 0;
    for (int32_t w = 0; w < active; w++) if (out_chunks[w].err != 0) err = out_chunks[w].err;
    if (err != 0) {
        for (int32_t w = 0; w < active; w++) {
            free(out_chunks[w].offs_ptr); free(out_chunks[w].vals_ptr);
            free(out_chunks[w].suspect_rows); free(out_chunks[w].sus_win_bytes); free(out_chunks[w].sus_win_offs);
            memset(&out_chunks[w], 0, sizeof(TokChunkOut));
        }
    }
    *out_n_chunks = active;
    return err;
}
#endif

/* =========================================================================
 * 6. Exact Hardware-Bitmask BFD Packer (Counting Sort + 64-bit ctzll)
 * ========================================================================= */
typedef struct {
    int32_t *ids_offs;
    int32_t *ids_vals;
    int32_t *lens_offs;
    int32_t *lens_vals;
    int64_t n_bins;
    int64_t n_toks;
    int64_t n_pieces;
    int32_t err;
} PackedShardOut;

typedef struct {
    int32_t *count;
    int32_t *q_head;
    int32_t *q_tail;
    uint64_t *avail;
    int32_t max_words;
    int32_t seq_length;
} BfdScratch;

typedef struct {
    const int32_t *src;
    int32_t copy_len;
    int32_t add_eos;
    int32_t total_len;
} PackPiece;

NP_INTERNAL int bfd_scratch_init(BfdScratch *bs, int32_t seq_length);
NP_INTERNAL void bfd_scratch_free(BfdScratch *bs);
NP_INTERNAL int bfd_pack_pieces_into_shard(
    BfdScratch *bs,
    const PackPiece *pieces,
    int32_t m_pieces,
    int32_t eos_id,
    int32_t **ids_offs_p, size_t *bins_len_p, size_t *bins_cap_p,
    int32_t **ids_vals_p, size_t *toks_len_p, size_t *toks_cap_p,
    int32_t **lens_offs_p,
    int32_t **lens_vals_p, size_t *pcs_len_p, size_t *pcs_cap_p
);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_8A)

NP_INTERNAL int bfd_scratch_init(BfdScratch *bs, int32_t seq_length) {
    bs->seq_length = seq_length;
    bs->max_words = (seq_length >> 6) + 1;
    bs->count = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    bs->q_head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    bs->q_tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    bs->avail = (uint64_t *)malloc((size_t)bs->max_words * sizeof(uint64_t));
    if (!bs->count || !bs->q_head || !bs->q_tail || !bs->avail) {
        free(bs->count); free(bs->q_head); free(bs->q_tail); free(bs->avail);
        return -1;
    }
    return 0;
}

NP_INTERNAL void bfd_scratch_free(BfdScratch *bs) {
    free(bs->count); free(bs->q_head); free(bs->q_tail); free(bs->avail);
}

NP_INTERNAL int bfd_pack_pieces_into_shard(
    BfdScratch *bs,
    const PackPiece *pieces,
    int32_t m_pieces,
    int32_t eos_id,
    int32_t **ids_offs_p, size_t *bins_len_p, size_t *bins_cap_p,
    int32_t **ids_vals_p, size_t *toks_len_p, size_t *toks_cap_p,
    int32_t **lens_offs_p,
    int32_t **lens_vals_p, size_t *pcs_len_p, size_t *pcs_cap_p
) {
    if (m_pieces <= 0) return 0;
    int32_t S = bs->seq_length;
    int32_t *order = (int32_t *)malloc((size_t)m_pieces * sizeof(int32_t));
    int32_t *bin_next = (int32_t *)malloc((size_t)m_pieces * sizeof(int32_t));
    int32_t *item_head = (int32_t *)malloc((size_t)m_pieces * sizeof(int32_t));
    int32_t *item_tail = (int32_t *)malloc((size_t)m_pieces * sizeof(int32_t));
    int32_t *item_next = (int32_t *)malloc((size_t)m_pieces * sizeof(int32_t));
    if (!order || !bin_next || !item_head || !item_tail || !item_next) {
        free(order); free(bin_next); free(item_head); free(item_tail); free(item_next);
        return -1;
    }

    memset(bs->count, 0, (size_t)(S + 1) * sizeof(int32_t));
    size_t batch_toks = 0;
    for (int32_t i = 0; i < m_pieces; i++) {
        int32_t L = pieces[i].total_len;
        bs->count[L]++;
        batch_toks += (size_t)L;
    }
    int32_t pos = 0;
    for (int32_t L = S; L >= 1; L--) {
        int32_t c = bs->count[L];
        bs->count[L] = pos;
        pos += c;
    }
    for (int32_t i = 0; i < m_pieces; i++) {
        int32_t L = pieces[i].total_len;
        order[bs->count[L]++] = i;
    }

    memset(bs->avail, 0, (size_t)bs->max_words * sizeof(uint64_t));
    int32_t n_bins = 0;
    int32_t max_w = bs->max_words - 1;

    for (int32_t oi = 0; oi < m_pieces; oi++) {
        int32_t idx = order[oi];
        int32_t L = pieces[idx].total_len;
        int32_t w = L >> 6;
        uint64_t mask = bs->avail[w] & (~0ULL << (L & 63));
        while (!mask && w < max_w) { w++; mask = bs->avail[w]; }
        int32_t space, b;
        if (mask) {
            space = (w << 6) + __builtin_ctzll(mask);
            b = bs->q_head[space];
            int32_t nxt = bin_next[b];
            bs->q_head[space] = nxt;
            if (nxt < 0) bs->avail[w] &= ~(1ULL << (space & 63));
            item_next[item_tail[b]] = idx;
            item_tail[b] = idx;
            item_next[idx] = -1;
        } else {
            space = S;
            b = n_bins++;
            item_head[b] = idx;
            item_tail[b] = idx;
            item_next[idx] = -1;
        }
        int32_t rem = space - L;
        if (rem > 0) {
            bin_next[b] = -1;
            int32_t rw = rem >> 6;
            uint64_t rbit = 1ULL << (rem & 63);
            if (!(bs->avail[rw] & rbit)) {
                bs->avail[rw] |= rbit;
                bs->q_head[rem] = b;
                bs->q_tail[rem] = b;
            } else {
                bin_next[bs->q_tail[rem]] = b;
                bs->q_tail[rem] = b;
            }
        }
    }

    size_t blen = *bins_len_p, tlen = *toks_len_p, plen = *pcs_len_p;
    if (blen + (size_t)n_bins + 1u > *bins_cap_p) {
        size_t nc = (*bins_cap_p ? *bins_cap_p * 2u : 2048u);
        while (nc < blen + (size_t)n_bins + 1u) nc *= 2u;
        int32_t *nio = (int32_t *)realloc(*ids_offs_p, nc * sizeof(int32_t));
        if (!nio) { free(order); free(bin_next); free(item_head); free(item_tail); free(item_next); return -1; }
        *ids_offs_p = nio;
        int32_t *nlo = (int32_t *)realloc(*lens_offs_p, nc * sizeof(int32_t));
        if (!nlo) { free(order); free(bin_next); free(item_head); free(item_tail); free(item_next); return -1; }
        *lens_offs_p = nlo;
        *bins_cap_p = nc;
    }
    if (tlen + batch_toks > *toks_cap_p) {
        size_t nc = (*toks_cap_p ? *toks_cap_p * 2u : (batch_toks * 4u + 65536u));
        while (nc < tlen + batch_toks) nc *= 2u;
        int32_t *niv = (int32_t *)realloc(*ids_vals_p, nc * sizeof(int32_t));
        if (!niv) { free(order); free(bin_next); free(item_head); free(item_tail); free(item_next); return -1; }
        *ids_vals_p = niv;
        *toks_cap_p = nc;
    }
    if (plen + (size_t)m_pieces > *pcs_cap_p) {
        size_t nc = (*pcs_cap_p ? *pcs_cap_p * 2u : 8192u);
        while (nc < plen + (size_t)m_pieces) nc *= 2u;
        int32_t *nlv = (int32_t *)realloc(*lens_vals_p, nc * sizeof(int32_t));
        if (!nlv) { free(order); free(bin_next); free(item_head); free(item_tail); free(item_next); return -1; }
        *lens_vals_p = nlv;
        *pcs_cap_p = nc;
    }

    int32_t *io = *ids_offs_p, *iv = *ids_vals_p, *lo = *lens_offs_p, *lv = *lens_vals_p;
    for (int32_t b = 0; b < n_bins; b++) {
        for (int32_t idx = item_head[b]; idx >= 0; idx = item_next[idx]) {
            const PackPiece *pc = &pieces[idx];
            if (pc->copy_len > 0) {
                memcpy(iv + tlen, pc->src, (size_t)pc->copy_len * sizeof(int32_t));
                tlen += (size_t)pc->copy_len;
            }
            if (pc->add_eos) iv[tlen++] = eos_id;
            lv[plen++] = pc->total_len;
        }
        blen++;
        io[blen] = (int32_t)tlen;
        lo[blen] = (int32_t)plen;
    }

    *bins_len_p = blen; *toks_len_p = tlen; *pcs_len_p = plen;
    free(order); free(bin_next); free(item_head); free(item_tail); free(item_next);
    return 0;
}
#endif

/* =========================================================================
 * 7. Entry Point A: FUSED Parquet -> L3-Hot Tokenize -> 16-Shard BFD Pack
 * ========================================================================= */

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_6)
void fused_tok_free(void *ptr) {
    if (!ptr) return;
    FusedTokHandle *h = (FusedTokHandle *)ptr;
    for (int32_t i = 0; i < h->n_data_pages; i++) {
        free(h->pages[i].tok_offs);
        if (h->pages[i].owns_tok_vals) free(h->pages[i].tok_vals);
        free(h->pages[i].sus_local_idx); free(h->pages[i].sus_bytes); free(h->pages[i].sus_offs);
    }
    TokSlab *sl = h->slabs;
    while (sl) {
        TokSlab *nxt = sl->next;
        free(sl->data);
        free(sl);
        sl = nxt;
    }
    free(h->pages); free(h->page_valid_prefix); free(h);
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_7)

typedef struct {
    const uint8_t *file_data;
    const PqPageDesc *pages;
    const int32_t *data_page_idx;
    int32_t n_data_pages;
    const PqDict *dicts;
    int32_t n_rgs;
    const BpeModel *model;
    TokPage *out_pages;
    int32_t *next_page_atomic;
    TokSlab *slab_head;
} FusedPhase1Args;

static int record_suspect_doc(
    const uint8_t *s, uint32_t sl, int32_t valid_row_idx,
    int32_t **sus_lidx, int32_t **sus_offs, uint8_t **sus_bytes,
    int32_t *n_sus, int32_t *sus_cap, size_t *sus_bpos, size_t *sus_bcap
) {
    if (*n_sus >= *sus_cap) {
        int32_t ncap = *sus_cap ? (*sus_cap * 2) : 16;
        int32_t *nl = (int32_t *)realloc(*sus_lidx, (size_t)ncap * sizeof(int32_t));
        if (!nl) return -1;
        *sus_lidx = nl;
        int32_t *no = (int32_t *)realloc(*sus_offs, (size_t)(ncap + 1) * sizeof(int32_t));
        if (!no) return -1;
        *sus_offs = no;
        *sus_cap = ncap;
        if (*n_sus == 0) (*sus_offs)[0] = 0;
    }
    if (*sus_bpos + sl > (size_t)0x7FFFFFFFu) return -1;
    if (*sus_bpos + sl > *sus_bcap) {
        size_t nbcap = (*sus_bpos + sl) * 2u + 4096u;
        uint8_t *nb = (uint8_t *)realloc(*sus_bytes, nbcap);
        if (!nb) return -1;
        *sus_bytes = nb;
        *sus_bcap = nbcap;
    }
    memcpy(*sus_bytes + *sus_bpos, s, sl);
    *sus_bpos += sl;
    (*sus_lidx)[*n_sus] = valid_row_idx;
    (*n_sus)++;
    (*sus_offs)[*n_sus] = (int32_t)(*sus_bpos);
    return 0;
}

static TokSlab *slab_ensure(TokSlab **head_p, size_t need) {
    TokSlab *cur = *head_p;
    if (cur && cur->cap - cur->used >= need) return cur;
    size_t cap = (7u << 20); /* 28 MB per thread -> 1 THP slab covers ~6.5M tokens on 16-core 100k bake */
    if (need > cap) cap = need + 4096u;
    TokSlab *ns = (TokSlab *)malloc(sizeof(TokSlab));
    if (!ns) return NULL;
    ns->data = (int32_t *)np_alloc_huge(cap * sizeof(int32_t));
    if (!ns->data) { free(ns); return NULL; }
    ns->used = 0u;
    ns->cap = cap;
    ns->next = cur;
    *head_p = ns;
    return ns;
}

static void *fused_phase1_worker(void *arg) {
    FusedPhase1Args *a = (FusedPhase1Args *)arg;
    PtCache cache;
    if (pt_cache_init(&cache) != 0) return NULL;
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;
    uint32_t *idx_buf = NULL;
    int32_t idx_cap = 0;
    int check_nfc = (a->model->norm_kind == NORM_NFC);
    TokSlab *slab_head = NULL;

    while (1) {
        int32_t dp = __atomic_fetch_add(a->next_page_atomic, 1, __ATOMIC_RELAXED);
        if (dp >= a->n_data_pages) break;
        const PqPageDesc *pg = &a->pages[a->data_page_idx[dp]];
        TokPage *tp = &a->out_pages[dp];
        memset(tp, 0, sizeof(*tp));
        tp->n_orig = pg->n_vals;

        if ((size_t)pg->usz + 64u > scratch_cap) {
            scratch_cap = (size_t)pg->usz + 4096u;
            scratch = (uint8_t *)realloc(scratch, scratch_cap);
            if (!scratch) { tp->err = -1; continue; }
        }
        const uint8_t *raw;
        if (pg->codec == 0) {
            if (pg->csz != pg->usz) { tp->err = -2; continue; }
            raw = a->file_data + pg->dpos;
        } else if (pg->codec == 1) {
            if (snappy_decompress_buf(a->file_data + pg->dpos, (size_t)pg->csz, scratch, (size_t)pg->usz) != 0) {
                tp->err = -3; continue;
            }
            raw = scratch;
        } else {
            tp->err = -4; continue;
        }

        size_t raw_len = (size_t)pg->usz;
        size_t body_off = 0;
        if (pg->is_opt) {
            if (raw_len < 4u) { tp->err = -5; continue; }
            body_off = 4u + (size_t)read_u32_le(raw);
            if (body_off > raw_len) { tp->err = -6; continue; }
        }

        int32_t *toffs = (int32_t *)malloc((size_t)(pg->n_vals + 1) * sizeof(int32_t));
        if (!toffs) { tp->err = -7; continue; }
        toffs[0] = 0;

        int32_t n_valid = 0;
        int32_t *sus_lidx = NULL, *sus_offs = NULL;
        uint8_t *sus_bytes = NULL;
        int32_t n_sus = 0, sus_cap = 0;
        size_t sus_bpos = 0, sus_bcap = 0;
        TokVec tv = { NULL, 0u, 0u };
        TokSlab *used_slab = NULL;

        if (pg->enc == 0) {
            used_slab = slab_ensure(&slab_head, raw_len + 64u);
            if (!used_slab) { free(toffs); tp->err = -7; continue; }
            tv.data = used_slab->data + used_slab->used;
            tv.cap = used_slab->cap - used_slab->used;
            size_t pos = body_off;
            for (int32_t i = 0; i < pg->n_vals; i++) {
                if (pos + 4u > raw_len) { tp->err = -8; break; }
                uint32_t sl = read_u32_le(raw + pos);
                pos += 4u;
                if (sl > raw_len - pos) { tp->err = -9; break; }
                if (sl > 0u) {
                    int nfc_flag = 0;
                    if (encode_document(a->model, &cache, raw + pos, sl, &tv, &nfc_flag) != 0) {
                        tp->err = -13; break;
                    }
                    if (__builtin_expect(check_nfc && nfc_flag, 0)) {
                        if (record_suspect_doc(
                                raw + pos, sl, n_valid, &sus_lidx, &sus_offs, &sus_bytes, &n_sus, &sus_cap, &sus_bpos, &sus_bcap
                            ) != 0) {
                            tp->err = -14; break;
                        }
                    }
                    n_valid++;
                    toffs[n_valid] = (int32_t)tv.len;
                }
                pos += sl;
            }
            if (tp->err == 0 && pos != raw_len) tp->err = -10;
        } else {
            if (pg->rg_idx < 0 || pg->rg_idx >= a->n_rgs || !a->dicts[pg->rg_idx].raw || body_off >= raw_len) {
                tp->err = -11;
            } else {
                const PqDict *d = &a->dicts[pg->rg_idx];
                if (pg->n_vals > idx_cap) {
                    int32_t ncap = pg->n_vals + 256;
                    uint32_t *nib = (uint32_t *)realloc(idx_buf, (size_t)ncap * sizeof(uint32_t));
                    if (!nib) { tp->err = -7; goto done_page_dict; }
                    idx_buf = nib; idx_cap = ncap;
                }
                int bw = raw[body_off];
                if (decode_rle_bitpacked_u32(
                        raw + body_off + 1u, raw_len - body_off - 1u, bw, pg->n_vals, idx_buf, (uint32_t)d->n_vals
                    ) != 0) {
                    tp->err = -12;
                } else {
                    size_t sum_sl = 0;
                    for (int32_t i = 0; i < pg->n_vals; i++) sum_sl += d->lens[idx_buf[i]];
                    used_slab = slab_ensure(&slab_head, sum_sl + 64u);
                    if (!used_slab) { tp->err = -7; }
                    else {
                        tv.data = used_slab->data + used_slab->used;
                        tv.cap = used_slab->cap - used_slab->used;
                        for (int32_t i = 0; i < pg->n_vals; i++) {
                            uint32_t di = idx_buf[i];
                            uint32_t sl = d->lens[di];
                            if (sl > 0u) {
                                const uint8_t *sp = d->raw + d->offs[di];
                                int nfc_flag = 0;
                                if (encode_document(a->model, &cache, sp, sl, &tv, &nfc_flag) != 0) {
                                    tp->err = -13; break;
                                }
                                if (__builtin_expect(check_nfc && nfc_flag, 0)) {
                                    if (record_suspect_doc(
                                            sp, sl, n_valid, &sus_lidx, &sus_offs, &sus_bytes, &n_sus, &sus_cap, &sus_bpos, &sus_bcap
                                        ) != 0) {
                                        tp->err = -14; break;
                                    }
                                }
                                n_valid++;
                                toffs[n_valid] = (int32_t)tv.len;
                            }
                        }
                    }
                }
                done_page_dict:;
            }
        }

        if (tp->err != 0) {
            free(toffs); free(sus_lidx); free(sus_offs); free(sus_bytes);
        } else {
            used_slab->used += tv.len;
            tp->tok_offs = toffs; tp->tok_vals = tv.data; tp->n_valid = n_valid;
            tp->owns_tok_vals = 0;
            tp->sus_local_idx = sus_lidx; tp->sus_bytes = sus_bytes; tp->sus_offs = sus_offs; tp->n_sus = n_sus;
        }
    }

    a->slab_head = slab_head;
    free(scratch); free(idx_buf); pt_cache_free(&cache);
    return NULL;
}

void *pq_fused_tokenize_phase1(
    const uint8_t *file_data,
    const PqPageDesc *pages,
    int32_t n_pages,
    int32_t n_rgs,
    void *model_ptr,
    int32_t n_threads,
    int64_t *out_total_valid,
    int64_t *out_total_orig,
    int64_t *out_n_suspect
) {
    if (!model_ptr || n_pages <= 0 || n_rgs <= 0) return NULL;
    PqDict *dicts = (PqDict *)calloc((size_t)n_rgs, sizeof(PqDict));
    if (!dicts) return NULL;

    int32_t n_dp = 0;
    for (int32_t p = 0; p < n_pages; p++) {
        if (pages[p].ptype == 2) {
            int32_t rg = pages[p].rg_idx;
            if (rg < 0 || rg >= n_rgs || dicts[rg].raw != NULL) goto fail_d;
            if (decode_dict_page(file_data, &pages[p], &dicts[rg]) != 0) goto fail_d;
        } else if (pages[p].ptype == 0) n_dp++;
    }
    if (n_dp == 0) goto fail_d;

    int32_t *dp_idx = (int32_t *)malloc((size_t)n_dp * sizeof(int32_t));
    TokPage *out_pages = (TokPage *)calloc((size_t)n_dp, sizeof(TokPage));
    if (!dp_idx || !out_pages) { free(dp_idx); free(out_pages); goto fail_d; }
    int32_t k = 0;
    for (int32_t p = 0; p < n_pages; p++) if (pages[p].ptype == 0) dp_idx[k++] = p;

    int32_t nw = (n_threads < n_dp) ? n_threads : n_dp;
    if (nw < 1) nw = 1;
    if (nw > 128) nw = 128;

    int32_t next_pg = 0;
    FusedPhase1Args wargs[128];
    pthread_t tids[128];
    for (int32_t w = 0; w < nw; w++) {
        wargs[w].file_data = file_data; wargs[w].pages = pages;
        wargs[w].data_page_idx = dp_idx; wargs[w].n_data_pages = n_dp;
        wargs[w].dicts = dicts; wargs[w].n_rgs = n_rgs;
        wargs[w].model = (const BpeModel *)model_ptr;
        wargs[w].out_pages = out_pages; wargs[w].next_page_atomic = &next_pg;
        wargs[w].slab_head = NULL;
    }
    if (nw == 1) fused_phase1_worker(&wargs[0]);
    else {
        int32_t created = 0;
        for (int32_t w = 0; w < nw; w++) {
            if (pthread_create(&tids[w], NULL, fused_phase1_worker, &wargs[w]) != 0) {
                NP_CHK_THREAD_JOIN(tids, created);
                free(dp_idx);
                for (int32_t i = 0; i < n_dp; i++) {
                    free(out_pages[i].tok_offs);
                    if (out_pages[i].owns_tok_vals) free(out_pages[i].tok_vals);
                    free(out_pages[i].sus_local_idx); free(out_pages[i].sus_bytes); free(out_pages[i].sus_offs);
                }
                free(out_pages);
                for (int32_t j = 0; j < nw; j++) {
                    TokSlab *sl = wargs[j].slab_head;
                    while (sl) { TokSlab *nxt = sl->next; free(sl->data); free(sl); sl = nxt; }
                }
                goto fail_d;
            }
            created++;
        }
        NP_CHK_THREAD_JOIN(tids, created);
    }

    free(dp_idx);
    for (int32_t r = 0; r < n_rgs; r++) { free(dicts[r].raw); free(dicts[r].offs); free(dicts[r].lens); }
    free(dicts);

    FusedTokHandle *h = (FusedTokHandle *)calloc(1, sizeof(FusedTokHandle));
    if (!h) {
        for (int32_t i = 0; i < n_dp; i++) {
            free(out_pages[i].tok_offs);
            if (out_pages[i].owns_tok_vals) free(out_pages[i].tok_vals);
            free(out_pages[i].sus_local_idx); free(out_pages[i].sus_bytes); free(out_pages[i].sus_offs);
        }
        free(out_pages);
        for (int32_t w = 0; w < nw; w++) {
            TokSlab *sl = wargs[w].slab_head;
            while (sl) { TokSlab *nxt = sl->next; free(sl->data); free(sl); sl = nxt; }
        }
        return NULL;
    }
    h->pages = out_pages; h->n_data_pages = n_dp;
    for (int32_t w = 0; w < nw; w++) {
        TokSlab *sl = wargs[w].slab_head;
        while (sl) {
            TokSlab *nxt = sl->next;
            sl->next = h->slabs;
            h->slabs = sl;
            sl = nxt;
        }
    }
    h->page_valid_prefix = (int64_t *)malloc((size_t)(n_dp + 1) * sizeof(int64_t));
    if (!h->page_valid_prefix) { fused_tok_free(h); return NULL; }
    h->page_valid_prefix[0] = 0;
    int64_t tot_v = 0, tot_o = 0, tot_s = 0;
    for (int32_t i = 0; i < n_dp; i++) {
        if (out_pages[i].err != 0) { fused_tok_free(h); return NULL; }
        tot_v += out_pages[i].n_valid; tot_o += out_pages[i].n_orig; tot_s += out_pages[i].n_sus;
        h->page_valid_prefix[i + 1] = tot_v;
    }
    h->total_valid = tot_v; h->total_orig = tot_o;
    *out_total_valid = tot_v; *out_total_orig = tot_o; *out_n_suspect = tot_s;
    return h;

fail_d:
    for (int32_t r = 0; r < n_rgs; r++) { free(dicts[r].raw); free(dicts[r].offs); free(dicts[r].lens); }
    free(dicts);
    return NULL;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_6)
/* Extract ONLY non-ASCII runs + 1 preceding ASCII byte per suspect doc, '\n'-terminated per doc for 1-call NFC check! */
int32_t fused_tok_get_suspect_windows(
    void *handle_ptr, int64_t *out_global_idx, int32_t *out_offs, uint8_t **out_bytes, int64_t *out_total_bytes
) {
    FusedTokHandle *h = (FusedTokHandle *)handle_ptr;
    size_t cap = 4096u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return -1;
    out_offs[0] = 0;
    int64_t k = 0;
    size_t bpos = 0;

    for (int32_t p = 0; p < h->n_data_pages; p++) {
        TokPage *tp = &h->pages[p];
        int64_t base = h->page_valid_prefix[p];
        for (int32_t i = 0; i < tp->n_sus; i++) {
            const uint8_t *s = tp->sus_bytes + tp->sus_offs[i];
            int32_t sl = tp->sus_offs[i + 1] - tp->sus_offs[i];
            if (append_non_ascii_window(s, (size_t)sl, &buf, &bpos, &cap) != 0 || bpos >= 0x7FFFFFFFu) {
                free(buf);
                return -2;
            }
            out_global_idx[k++] = base + tp->sus_local_idx[i];
            out_offs[k] = (int32_t)bpos;
        }
    }
    *out_bytes = buf;
    *out_total_bytes = (int64_t)bpos;
    return 0;
}

/* Fetch full raw UTF-8 bytes of suspect index `sus_k` (only called when window check detects non-NFC!) */
int32_t fused_tok_get_suspect_doc(void *handle_ptr, int64_t sus_k, const uint8_t **out_ptr, int32_t *out_len) {
    FusedTokHandle *h = (FusedTokHandle *)handle_ptr;
    int64_t rem = sus_k;
    for (int32_t p = 0; p < h->n_data_pages; p++) {
        TokPage *tp = &h->pages[p];
        if (rem < tp->n_sus) {
            int32_t i = (int32_t)rem;
            *out_ptr = tp->sus_bytes + tp->sus_offs[i];
            *out_len = tp->sus_offs[i + 1] - tp->sus_offs[i];
            return 0;
        }
        rem -= tp->n_sus;
    }
    return -1;
}

int32_t fused_tok_patch_row(void *handle_ptr, void *model_ptr, int64_t global_row, const uint8_t *nfc_utf8, int32_t len) {
    FusedTokHandle *h = (FusedTokHandle *)handle_ptr;
    int32_t lo = 0, hi = h->n_data_pages - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (h->page_valid_prefix[mid + 1] <= global_row) lo = mid + 1;
        else hi = mid;
    }
    TokPage *tp = &h->pages[lo];
    int32_t lr = (int32_t)(global_row - h->page_valid_prefix[lo]);
    int32_t *new_ids = NULL, new_len = 0;
    if (bpe_encode_single(model_ptr, nfc_utf8, len, &new_ids, &new_len) != 0) return -1;

    int32_t old_s = tp->tok_offs[lr], old_e = tp->tok_offs[lr + 1];
    int32_t tot_old = tp->tok_offs[tp->n_valid];
    int32_t delta = new_len - (old_e - old_s);
    int32_t tot_new = tot_old + delta;
    int32_t *nv = (int32_t *)malloc((size_t)(tot_new > 0 ? tot_new : 1) * sizeof(int32_t));
    if (!nv) { free(new_ids); return -2; }
    if (old_s > 0) memcpy(nv, tp->tok_vals, (size_t)old_s * sizeof(int32_t));
    if (new_len > 0) memcpy(nv + old_s, new_ids, (size_t)new_len * sizeof(int32_t));
    if (tot_old - old_e > 0) memcpy(nv + old_s + new_len, tp->tok_vals + old_e, (size_t)(tot_old - old_e) * sizeof(int32_t));
    if (tp->owns_tok_vals) free(tp->tok_vals);
    free(new_ids);
    tp->tok_vals = nv;
    tp->owns_tok_vals = 1;
    for (int32_t i = lr + 1; i <= tp->n_valid; i++) tp->tok_offs[i] += delta;
    return 0;
}
#endif

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_8A)
typedef struct {
    const FusedTokHandle *handle;
    int32_t b_start;
    int32_t b_end;
    int32_t pack_batch_rows;
    int32_t eos_id;
    int32_t seq_length;
    int32_t strategy;
    PackedShardOut *out;
} FusedPhase2Args;

static void *fused_phase2_worker(void *arg) {
    FusedPhase2Args *a = (FusedPhase2Args *)arg;
    const FusedTokHandle *h = a->handle;
    PackedShardOut *out = a->out;
    memset(out, 0, sizeof(*out));

    BfdScratch bs;
    if (bfd_scratch_init(&bs, a->seq_length) != 0) { out->err = -1; return NULL; }

    int64_t shard_r_start = (int64_t)a->b_start * (int64_t)a->pack_batch_rows;
    int64_t shard_r_end = (int64_t)a->b_end * (int64_t)a->pack_batch_rows;
    if (shard_r_end > h->total_valid) shard_r_end = h->total_valid;
    int64_t shard_rows = (shard_r_end > shard_r_start) ? (shard_r_end - shard_r_start) : 0;
    size_t shard_toks = 0u;
    int32_t pi_scan = 0;
    while (pi_scan + 1 < h->n_data_pages && h->page_valid_prefix[pi_scan + 1] <= shard_r_start) pi_scan++;
    for (int64_t r = shard_r_start; r < shard_r_end; r++) {
        while (r >= h->page_valid_prefix[pi_scan + 1]) pi_scan++;
        const TokPage *tp = &h->pages[pi_scan];
        int32_t lr = (int32_t)(r - h->page_valid_prefix[pi_scan]);
        int32_t rl = tp->tok_offs[lr + 1] - tp->tok_offs[lr];
        if (a->strategy == 0) {
            shard_toks += (size_t)((rl >= a->seq_length) ? a->seq_length : (rl + 1));
        } else {
            shard_toks += (size_t)(rl + 1);
        }
    }
    size_t toks_cap = shard_toks + 256u;
    size_t bins_cap = (shard_toks / (size_t)a->seq_length) + (size_t)(a->b_end - a->b_start) * 2u + 256u;
    size_t pcs_cap = (size_t)shard_rows + (shard_toks / (size_t)a->seq_length) + 256u;
    int32_t *ids_offs = (int32_t *)malloc(bins_cap * sizeof(int32_t));
    int32_t *lens_offs = (int32_t *)malloc(bins_cap * sizeof(int32_t));
    int32_t *ids_vals = (int32_t *)np_alloc_huge(toks_cap * sizeof(int32_t));
    int32_t *lens_vals = (int32_t *)malloc(pcs_cap * sizeof(int32_t));
    size_t max_batch_rows = (shard_rows < (int64_t)a->pack_batch_rows) ? (size_t)shard_rows : (size_t)a->pack_batch_rows;
    size_t pbuf_cap = max_batch_rows + 64u;
    PackPiece *pbuf = (PackPiece *)malloc(pbuf_cap * sizeof(PackPiece));
    if (!ids_offs || !lens_offs || !ids_vals || !lens_vals || !pbuf) {
        free(ids_offs); free(lens_offs); free(ids_vals); free(lens_vals); free(pbuf);
        bfd_scratch_free(&bs); out->err = -2; return NULL;
    }
    ids_offs[0] = 0; lens_offs[0] = 0;
    size_t blen = 0, tlen = 0, plen = 0;

    int64_t first_row = (int64_t)a->b_start * (int64_t)a->pack_batch_rows;
    int32_t pi = 0;
    while (pi + 1 < h->n_data_pages && h->page_valid_prefix[pi + 1] <= first_row) pi++;

    for (int32_t b = a->b_start; b < a->b_end; b++) {
        int64_t rs = (int64_t)b * (int64_t)a->pack_batch_rows;
        int64_t re = rs + (int64_t)a->pack_batch_rows;
        if (re > h->total_valid) re = h->total_valid;
        int32_t n_pcs = 0;

        for (int64_t r = rs; r < re; r++) {
            while (r >= h->page_valid_prefix[pi + 1]) pi++;
            const TokPage *tp = &h->pages[pi];
            int32_t lr = (int32_t)(r - h->page_valid_prefix[pi]);
            int32_t s0 = tp->tok_offs[lr], s1 = tp->tok_offs[lr + 1];
            int32_t rl = s1 - s0;
            const int32_t *src = tp->tok_vals + s0;

            if (a->strategy == 0) {
                if ((size_t)n_pcs >= pbuf_cap) {
                    size_t ncap = pbuf_cap * 2u;
                    PackPiece *np = (PackPiece *)realloc(pbuf, ncap * sizeof(PackPiece));
                    if (!np) { out->err = -6; goto fail; }
                    pbuf = np; pbuf_cap = ncap;
                }
                if (rl >= a->seq_length) {
                    pbuf[n_pcs].src = src; pbuf[n_pcs].copy_len = a->seq_length;
                    pbuf[n_pcs].add_eos = 0; pbuf[n_pcs].total_len = a->seq_length;
                } else {
                    pbuf[n_pcs].src = src; pbuf[n_pcs].copy_len = rl;
                    pbuf[n_pcs].add_eos = 1; pbuf[n_pcs].total_len = rl + 1;
                }
                n_pcs++;
            } else {
                int32_t total = rl + 1, pos = 0;
                while (pos < total) {
                    int32_t chunk = (total - pos < a->seq_length) ? (total - pos) : a->seq_length;
                    int32_t has_eos = ((pos + chunk) == total);
                    if ((size_t)n_pcs >= pbuf_cap) {
                        size_t ncap = pbuf_cap * 2u;
                        PackPiece *np = (PackPiece *)realloc(pbuf, ncap * sizeof(PackPiece));
                        if (!np) { out->err = -6; goto fail; }
                        pbuf = np; pbuf_cap = ncap;
                    }
                    pbuf[n_pcs].src = src + pos;
                    pbuf[n_pcs].copy_len = has_eos ? (chunk - 1) : chunk;
                    pbuf[n_pcs].add_eos = has_eos;
                    pbuf[n_pcs].total_len = chunk;
                    n_pcs++; pos += chunk;
                }
            }
        }
        if (bfd_pack_pieces_into_shard(
                &bs, pbuf, n_pcs, a->eos_id,
                &ids_offs, &blen, &bins_cap, &ids_vals, &tlen, &toks_cap,
                &lens_offs, &lens_vals, &plen, &pcs_cap
            ) != 0) { out->err = -4; goto fail; }
        if (tlen >= 0x7FFFFFFFu) { out->err = -5; goto fail; }
    }

    free(pbuf); bfd_scratch_free(&bs);
    out->ids_offs = ids_offs; out->ids_vals = ids_vals;
    out->lens_offs = lens_offs; out->lens_vals = lens_vals;
    out->n_bins = (int64_t)blen; out->n_toks = (int64_t)tlen; out->n_pieces = (int64_t)plen;
    return NULL;

fail:
    free(pbuf); free(ids_offs); free(lens_offs); free(ids_vals); free(lens_vals);
    bfd_scratch_free(&bs);
    return NULL;
}

int32_t pq_fused_pack_phase2(
    void *handle_ptr,
    int32_t eos_id,
    int32_t seq_length,
    int32_t strategy,
    int32_t pack_batch_rows,
    int32_t n_threads,
    PackedShardOut *shards_out,
    int32_t *out_n_shards
) {
    const FusedTokHandle *h = (const FusedTokHandle *)handle_ptr;
    if (!h || h->total_valid <= 0 || seq_length <= 0 || pack_batch_rows <= 0) { *out_n_shards = 0; return 0; }
    int32_t n_batches = (int32_t)((h->total_valid + pack_batch_rows - 1) / pack_batch_rows);
    int32_t ns = (n_threads < n_batches) ? n_threads : n_batches;
    if (ns < 1) ns = 1;
    if (ns > 128) ns = 128;

    pthread_t tids[128];
    FusedPhase2Args wargs[128];
    int32_t base = n_batches / ns, rem = n_batches % ns, cur = 0;
    int32_t created = 0;
    for (int32_t s = 0; s < ns; s++) {
        int32_t cnt = base + (s < rem ? 1 : 0);
        wargs[s].handle = h; wargs[s].b_start = cur; wargs[s].b_end = cur + cnt;
        wargs[s].pack_batch_rows = pack_batch_rows; wargs[s].eos_id = eos_id;
        wargs[s].seq_length = seq_length; wargs[s].strategy = strategy; wargs[s].out = &shards_out[s];
        cur += cnt;
        if (ns == 1) fused_phase2_worker(&wargs[s]);
        else {
            if (pthread_create(&tids[s], NULL, fused_phase2_worker, &wargs[s]) != 0) {
                NP_CHK_THREAD_JOIN(tids, created);
                for (int32_t j = 0; j < ns; j++) {
                    free(shards_out[j].ids_offs); free(shards_out[j].ids_vals);
                    free(shards_out[j].lens_offs); free(shards_out[j].lens_vals);
                    memset(&shards_out[j], 0, sizeof(PackedShardOut));
                }
                *out_n_shards = 0;
                return -7;
            }
            created++;
        }
    }
    if (ns > 1) NP_CHK_THREAD_JOIN(tids, created);
    int32_t err = 0;
    for (int32_t s = 0; s < ns; s++) if (shards_out[s].err != 0) err = shards_out[s].err;
    if (err != 0) {
        for (int32_t s = 0; s < ns; s++) {
            free(shards_out[s].ids_offs); free(shards_out[s].ids_vals);
            free(shards_out[s].lens_offs); free(shards_out[s].lens_vals);
            memset(&shards_out[s], 0, sizeof(PackedShardOut));
        }
    }
    *out_n_shards = ns;
    return err;
}
#endif

/* =========================================================================
 * 7B. Direct C99 Arrow IPC Stream Writer (writev, zero Python copy)
 * ========================================================================= */
int32_t pq_fused_pack_phase2(
    void *handle_ptr,
    int32_t eos_id,
    int32_t seq_length,
    int32_t strategy,
    int32_t pack_batch_rows,
    int32_t n_threads,
    PackedShardOut *shards_out,
    int32_t *out_n_shards
);

#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_8B)

typedef struct {
    const uint8_t *schema_msg;
    const uint8_t *rb_hdr_tmpl;
    int32_t schema_msg_len;
    int32_t rb_hdr_len;
    int32_t body_align;
    int32_t off_body_length;
    int32_t off_rb_length;
    int32_t pad0;
    int32_t off_node_len[4];
    int32_t off_buf_off[4];
    int32_t off_buf_len[4];
    int32_t off_null_buf_off[3]; /* Buffers[2,4,6] zero-length validity offsets (= o1, o2, o3) */
    int32_t pad1;
} ArrowIpcTemplate;

typedef struct {
    int64_t n_bins;
    int64_t n_toks;
    int64_t n_pieces;
    int32_t n_io_head;
    int32_t n_io_tail;
    int32_t n_lo_head;
    int32_t n_lo_tail;
    int32_t n_iv_head;
    int32_t n_iv_tail;
    int32_t n_iv_stride;
    int32_t n_lv_head;
    int32_t n_lv_tail;
    int32_t n_lv_stride;
    int32_t io_head[32];
    int32_t io_tail[32];
    int32_t lo_head[32];
    int32_t lo_tail[32];
    int32_t iv_head[64];
    int32_t iv_tail[64];
    int32_t iv_stride[65];
    int32_t lv_head[64];
    int32_t lv_tail[64];
    int32_t lv_stride[65];
} ShardFpSample;

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t pos = 0u;
    while (pos < len) {
        size_t chunk = len - pos;
        if (chunk > (1u << 30)) chunk = (1u << 30);
        ssize_t n = write(fd, buf + pos, chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -2;
        pos += (size_t)n;
    }
    return 0;
}

static int writev_all_fd(int fd, struct iovec *iov, int iovcnt) {
    size_t total = 0u;
    for (int i = 0; i < iovcnt; i++) total += iov[i].iov_len;
    if (total > (1u << 30)) {
        for (int i = 0; i < iovcnt; i++) {
            if (iov[i].iov_len > 0u && write_all_fd(fd, (const uint8_t *)iov[i].iov_base, iov[i].iov_len) != 0) {
                return -1;
            }
        }
        return 0;
    }
    int idx = 0;
    while (idx < iovcnt) {
        ssize_t n = writev(fd, iov + idx, iovcnt - idx);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -2;
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (idx < iovcnt && rem > 0u) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return 0;
}

static void fill_shard_fp_sample(const PackedShardOut *sh, ShardFpSample *fp) {
    memset(fp, 0, sizeof(*fp));
    fp->n_bins = sh->n_bins;
    fp->n_toks = sh->n_toks;
    fp->n_pieces = sh->n_pieces;
    int64_t n_off = sh->n_bins + 1;
    int32_t oh = (n_off < 32) ? (int32_t)n_off : 32;
    fp->n_io_head = oh; fp->n_io_tail = oh;
    fp->n_lo_head = oh; fp->n_lo_tail = oh;
    memcpy(fp->io_head, sh->ids_offs, (size_t)oh * sizeof(int32_t));
    memcpy(fp->io_tail, sh->ids_offs + (n_off - oh), (size_t)oh * sizeof(int32_t));
    memcpy(fp->lo_head, sh->lens_offs, (size_t)oh * sizeof(int32_t));
    memcpy(fp->lo_tail, sh->lens_offs + (n_off - oh), (size_t)oh * sizeof(int32_t));

    if (sh->n_toks > 0) {
        int32_t vh = (sh->n_toks < 64) ? (int32_t)sh->n_toks : 64;
        fp->n_iv_head = vh; fp->n_iv_tail = vh;
        memcpy(fp->iv_head, sh->ids_vals, (size_t)vh * sizeof(int32_t));
        memcpy(fp->iv_tail, sh->ids_vals + (sh->n_toks - vh), (size_t)vh * sizeof(int32_t));
        if (sh->n_toks > 128) {
            int64_t stride = sh->n_toks / 64;
            if (stride < 1) stride = 1;
            int32_t k = 0;
            for (int64_t i = 0; i < sh->n_toks && k < 65; i += stride) fp->iv_stride[k++] = sh->ids_vals[i];
            fp->n_iv_stride = k;
        }
    }
    if (sh->n_pieces > 0) {
        int32_t lh = (sh->n_pieces < 64) ? (int32_t)sh->n_pieces : 64;
        fp->n_lv_head = lh; fp->n_lv_tail = lh;
        memcpy(fp->lv_head, sh->lens_vals, (size_t)lh * sizeof(int32_t));
        memcpy(fp->lv_tail, sh->lens_vals + (sh->n_pieces - lh), (size_t)lh * sizeof(int32_t));
        if (sh->n_pieces > 128) {
            int64_t stride = sh->n_pieces / 64;
            if (stride < 1) stride = 1;
            int32_t k = 0;
            for (int64_t i = 0; i < sh->n_pieces && k < 65; i += stride) fp->lv_stride[k++] = sh->lens_vals[i];
            fp->n_lv_stride = k;
        }
    }
}

static inline void put_i64_le(uint8_t *buf, int32_t off, int64_t val) {
    memcpy(buf + off, &val, 8u);
}

typedef struct {
    const char *path;
    const ArrowIpcTemplate *tmpl;
    PackedShardOut *shards;
    ShardFpSample *fps;
    int32_t s_start;
    int32_t s_end;
    int32_t err;
} ArrowFileWriterArgs;

static void *arrow_file_writer_worker(void *arg) {
    ArrowFileWriterArgs *a = (ArrowFileWriterArgs *)arg;
    const ArrowIpcTemplate *t = a->tmpl;
    static const uint8_t zero64[64] = {0};
    static const uint8_t eos8[8] = { 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u };

    if (t->rb_hdr_len <= 0 || t->rb_hdr_len > 1024 || (t->body_align != 8 && t->body_align != 64)) {
        a->err = -1;
        return NULL;
    }
    int fd = open(a->path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { a->err = -2; return NULL; }

    if (write_all_fd(fd, t->schema_msg, (size_t)t->schema_msg_len) != 0) {
        close(fd); a->err = -3; return NULL;
    }

    size_t align = (size_t)t->body_align;
    uint8_t hdr[1024];

    for (int32_t s = a->s_start; s < a->s_end; s++) {
        PackedShardOut *sh = &a->shards[s];
        if (sh->n_bins <= 0) continue;
        fill_shard_fp_sample(sh, &a->fps[s]);

        size_t l0 = (size_t)(sh->n_bins + 1) * sizeof(int32_t);
        size_t p0 = (align - (l0 & (align - 1u))) & (align - 1u);
        size_t o0 = 0u;

        size_t l1 = (size_t)sh->n_toks * sizeof(int32_t);
        size_t p1 = (align - (l1 & (align - 1u))) & (align - 1u);
        size_t o1 = o0 + l0 + p0;

        size_t l2 = (size_t)(sh->n_bins + 1) * sizeof(int32_t);
        size_t p2 = (align - (l2 & (align - 1u))) & (align - 1u);
        size_t o2 = o1 + l1 + p1;

        size_t l3 = (size_t)sh->n_pieces * sizeof(int32_t);
        size_t p3 = (align - (l3 & (align - 1u))) & (align - 1u);
        size_t o3 = o2 + l2 + p2;

        int64_t body_len = (int64_t)(o3 + l3 + p3);
        memcpy(hdr, t->rb_hdr_tmpl, (size_t)t->rb_hdr_len);
        put_i64_le(hdr, t->off_body_length, body_len);
        put_i64_le(hdr, t->off_rb_length, sh->n_bins);
        put_i64_le(hdr, t->off_node_len[0], sh->n_bins);
        put_i64_le(hdr, t->off_node_len[1], sh->n_toks);
        put_i64_le(hdr, t->off_node_len[2], sh->n_bins);
        put_i64_le(hdr, t->off_node_len[3], sh->n_pieces);
        put_i64_le(hdr, t->off_buf_off[0], (int64_t)o0);
        put_i64_le(hdr, t->off_buf_len[0], (int64_t)l0);
        put_i64_le(hdr, t->off_buf_off[1], (int64_t)o1);
        put_i64_le(hdr, t->off_buf_len[1], (int64_t)l1);
        put_i64_le(hdr, t->off_buf_off[2], (int64_t)o2);
        put_i64_le(hdr, t->off_buf_len[2], (int64_t)l2);
        put_i64_le(hdr, t->off_buf_off[3], (int64_t)o3);
        put_i64_le(hdr, t->off_buf_len[3], (int64_t)l3);
        if (t->off_null_buf_off[0] > 0) put_i64_le(hdr, t->off_null_buf_off[0], (int64_t)o1);
        if (t->off_null_buf_off[1] > 0) put_i64_le(hdr, t->off_null_buf_off[1], (int64_t)o2);
        if (t->off_null_buf_off[2] > 0) put_i64_le(hdr, t->off_null_buf_off[2], (int64_t)o3);

        struct iovec iov[9];
        int niov = 0;
        iov[niov].iov_base = hdr; iov[niov].iov_len = (size_t)t->rb_hdr_len; niov++;
        if (l0) { iov[niov].iov_base = sh->ids_offs; iov[niov].iov_len = l0; niov++; }
        if (p0) { iov[niov].iov_base = (void *)zero64; iov[niov].iov_len = p0; niov++; }
        if (l1) { iov[niov].iov_base = sh->ids_vals; iov[niov].iov_len = l1; niov++; }
        if (p1) { iov[niov].iov_base = (void *)zero64; iov[niov].iov_len = p1; niov++; }
        if (l2) { iov[niov].iov_base = sh->lens_offs; iov[niov].iov_len = l2; niov++; }
        if (p2) { iov[niov].iov_base = (void *)zero64; iov[niov].iov_len = p2; niov++; }
        if (l3) { iov[niov].iov_base = sh->lens_vals; iov[niov].iov_len = l3; niov++; }
        if (p3) { iov[niov].iov_base = (void *)zero64; iov[niov].iov_len = p3; niov++; }

        if (writev_all_fd(fd, iov, niov) != 0) {
            close(fd); a->err = -4; return NULL;
        }
        free(sh->ids_offs); sh->ids_offs = NULL;
        free(sh->ids_vals); sh->ids_vals = NULL;
        free(sh->lens_offs); sh->lens_offs = NULL;
        free(sh->lens_vals); sh->lens_vals = NULL;
    }

    if (write_all_fd(fd, eos8, sizeof(eos8)) != 0) {
        close(fd); a->err = -5; return NULL;
    }
    if (close(fd) != 0) { a->err = -6; return NULL; }
    a->err = 0;
    return NULL;
}

int32_t pq_fused_pack_and_write_arrow(
    void *handle_ptr,
    int32_t eos_id,
    int32_t seq_length,
    int32_t strategy,
    int32_t pack_batch_rows,
    int32_t n_threads,
    int32_t n_files,
    const char *const *file_paths,
    const ArrowIpcTemplate *tmpl,
    ShardFpSample *out_fps,
    int32_t *out_n_shards,
    int32_t *out_n_files,
    int64_t *out_total_bins
) {
    PackedShardOut shards[128];
    memset(shards, 0, sizeof(shards));
    int32_t ns = 0;
    int32_t rc = pq_fused_pack_phase2(
        handle_ptr, eos_id, seq_length, strategy, pack_batch_rows, n_threads, shards, &ns
    );
    if (rc != 0 || ns <= 0) {
        *out_n_shards = 0; *out_n_files = 0; *out_total_bins = 0;
        return rc;
    }
    /* Compact non-empty shards */
    int32_t kept = 0;
    int64_t total_bins = 0;
    for (int32_t i = 0; i < ns; i++) {
        if (shards[i].n_bins > 0) {
            if (kept != i) shards[kept] = shards[i];
            total_bins += shards[kept].n_bins;
            kept++;
        } else {
            free(shards[i].ids_offs); free(shards[i].ids_vals);
            free(shards[i].lens_offs); free(shards[i].lens_vals);
        }
    }
    if (kept == 0) {
        *out_n_shards = 0; *out_n_files = 0; *out_total_bins = 0;
        return 0;
    }
    int32_t nf = n_files;
    if (nf < 1) nf = 1;
    if (nf > kept) nf = kept;
    if (nf > 128) nf = 128;

    ArrowFileWriterArgs wargs[128];
    pthread_t wtids[128];
    int32_t base = kept / nf, rem = kept % nf, cur = 0;
    int32_t created = 0;
    for (int32_t f = 0; f < nf; f++) {
        int32_t cnt = base + (f < rem ? 1 : 0);
        wargs[f].path = file_paths[f];
        wargs[f].tmpl = tmpl;
        wargs[f].shards = shards;
        wargs[f].fps = out_fps;
        wargs[f].s_start = cur;
        wargs[f].s_end = cur + cnt;
        wargs[f].err = 0;
        cur += cnt;
        if (nf == 1) arrow_file_writer_worker(&wargs[f]);
        else {
            if (pthread_create(&wtids[f], NULL, arrow_file_writer_worker, &wargs[f]) != 0) {
                NP_CHK_THREAD_JOIN(wtids, created);
                for (int32_t i = 0; i < kept; i++) {
                    free(shards[i].ids_offs); free(shards[i].ids_vals);
                    free(shards[i].lens_offs); free(shards[i].lens_vals);
                }
                *out_n_shards = 0; *out_n_files = 0; *out_total_bins = 0;
                return -7;
            }
            created++;
        }
    }
    if (nf > 1) NP_CHK_THREAD_JOIN(wtids, created);

    int32_t werr = 0;
    for (int32_t f = 0; f < nf; f++) if (wargs[f].err != 0) werr = wargs[f].err;
    for (int32_t i = 0; i < kept; i++) {
        free(shards[i].ids_offs); free(shards[i].ids_vals);
        free(shards[i].lens_offs); free(shards[i].lens_vals);
    }
    *out_n_shards = kept;
    *out_n_files = nf;
    *out_total_bins = total_bins;
    return werr;
}
#endif

/* =========================================================================
 * 8. Standalone Parallel BFD Packer over Flat (tok_offsets[int64], tok_values[int32])
 * ========================================================================= */
#if !defined(NP_SPLIT_BUILD) || defined(NP_PART_11)

typedef struct {
    const int64_t *tok_offs;
    const int32_t *tok_vals;
    int64_t n_rows;
    int32_t b_start;
    int32_t b_end;
    int32_t pack_batch_rows;
    int32_t eos_id;
    int32_t seq_length;
    int32_t strategy;
    PackedShardOut *out;
} FlatPackArgs;

static void *flat_pack_worker(void *arg) {
    FlatPackArgs *a = (FlatPackArgs *)arg;
    PackedShardOut *out = a->out;
    memset(out, 0, sizeof(*out));
    BfdScratch bs;
    if (bfd_scratch_init(&bs, a->seq_length) != 0) { out->err = -1; return NULL; }

    int64_t shard_r_start = (int64_t)a->b_start * (int64_t)a->pack_batch_rows;
    int64_t shard_r_end = (int64_t)a->b_end * (int64_t)a->pack_batch_rows;
    if (shard_r_end > a->n_rows) shard_r_end = a->n_rows;
    int64_t shard_rows = (shard_r_end > shard_r_start) ? (shard_r_end - shard_r_start) : 0;
    size_t shard_toks = (shard_rows > 0)
        ? (size_t)(a->tok_offs[shard_r_end] - a->tok_offs[shard_r_start]) + (size_t)shard_rows
        : 0u;
    size_t toks_cap = shard_toks + 256u;
    size_t bins_cap = (shard_toks / (size_t)a->seq_length) + (size_t)(a->b_end - a->b_start) * 2u + 256u;
    size_t pcs_cap = (size_t)shard_rows + (shard_toks / (size_t)a->seq_length) + 256u;
    int32_t *ids_offs = (int32_t *)malloc(bins_cap * sizeof(int32_t));
    int32_t *lens_offs = (int32_t *)malloc(bins_cap * sizeof(int32_t));
    int32_t *ids_vals = (int32_t *)np_alloc_huge(toks_cap * sizeof(int32_t));
    int32_t *lens_vals = (int32_t *)malloc(pcs_cap * sizeof(int32_t));
    size_t max_batch_rows = (shard_rows < (int64_t)a->pack_batch_rows) ? (size_t)shard_rows : (size_t)a->pack_batch_rows;
    size_t pbuf_cap = max_batch_rows + 64u;
    PackPiece *pbuf = (PackPiece *)malloc(pbuf_cap * sizeof(PackPiece));
    if (!ids_offs || !lens_offs || !ids_vals || !lens_vals || !pbuf) {
        free(ids_offs); free(lens_offs); free(ids_vals); free(lens_vals); free(pbuf);
        bfd_scratch_free(&bs); out->err = -2; return NULL;
    }
    ids_offs[0] = 0; lens_offs[0] = 0;
    size_t blen = 0, tlen = 0, plen = 0;

    for (int32_t b = a->b_start; b < a->b_end; b++) {
        int64_t rs = (int64_t)b * (int64_t)a->pack_batch_rows;
        int64_t re = rs + (int64_t)a->pack_batch_rows;
        if (re > a->n_rows) re = a->n_rows;
        int32_t n_pcs = 0;
        for (int64_t r = rs; r < re; r++) {
            int64_t s0 = a->tok_offs[r], s1 = a->tok_offs[r + 1];
            int32_t rl = (int32_t)(s1 - s0);
            const int32_t *src = a->tok_vals + s0;
            if (a->strategy == 0) {
                if ((size_t)n_pcs >= pbuf_cap) {
                    size_t ncap = pbuf_cap * 2u;
                    PackPiece *np = (PackPiece *)realloc(pbuf, ncap * sizeof(PackPiece));
                    if (!np) { out->err = -5; goto fail; }
                    pbuf = np; pbuf_cap = ncap;
                }
                if (rl >= a->seq_length) {
                    pbuf[n_pcs].src = src; pbuf[n_pcs].copy_len = a->seq_length;
                    pbuf[n_pcs].add_eos = 0; pbuf[n_pcs].total_len = a->seq_length;
                } else {
                    pbuf[n_pcs].src = src; pbuf[n_pcs].copy_len = rl;
                    pbuf[n_pcs].add_eos = 1; pbuf[n_pcs].total_len = rl + 1;
                }
                n_pcs++;
            } else {
                int32_t total = rl + 1, pos = 0;
                while (pos < total) {
                    int32_t chunk = (total - pos < a->seq_length) ? (total - pos) : a->seq_length;
                    int32_t has_eos = ((pos + chunk) == total);
                    if ((size_t)n_pcs >= pbuf_cap) {
                        size_t ncap = pbuf_cap * 2u;
                        PackPiece *np = (PackPiece *)realloc(pbuf, ncap * sizeof(PackPiece));
                        if (!np) { out->err = -5; goto fail; }
                        pbuf = np; pbuf_cap = ncap;
                    }
                    pbuf[n_pcs].src = src + pos;
                    pbuf[n_pcs].copy_len = has_eos ? (chunk - 1) : chunk;
                    pbuf[n_pcs].add_eos = has_eos;
                    pbuf[n_pcs].total_len = chunk;
                    n_pcs++; pos += chunk;
                }
            }
        }
        if (bfd_pack_pieces_into_shard(
                &bs, pbuf, n_pcs, a->eos_id,
                &ids_offs, &blen, &bins_cap, &ids_vals, &tlen, &toks_cap,
                &lens_offs, &lens_vals, &plen, &pcs_cap
            ) != 0) { out->err = -3; goto fail; }
        if (tlen >= 0x7FFFFFFFu) { out->err = -4; goto fail; }
    }

    free(pbuf); bfd_scratch_free(&bs);
    out->ids_offs = ids_offs; out->ids_vals = ids_vals;
    out->lens_offs = lens_offs; out->lens_vals = lens_vals;
    out->n_bins = (int64_t)blen; out->n_toks = (int64_t)tlen; out->n_pieces = (int64_t)plen;
    return NULL;

fail:
    free(pbuf); free(ids_offs); free(lens_offs); free(ids_vals); free(lens_vals);
    bfd_scratch_free(&bs);
    return NULL;
}

int32_t bfd_pack_flat_shards(
    const int64_t *tok_offs,
    const int32_t *tok_vals,
    int64_t n_rows,
    int32_t eos_id,
    int32_t seq_length,
    int32_t strategy,
    int32_t pack_batch_rows,
    int32_t n_threads,
    PackedShardOut *shards_out,
    int32_t *out_n_shards
) {
    if (n_rows <= 0 || seq_length <= 0 || pack_batch_rows <= 0) { *out_n_shards = 0; return 0; }
    int32_t n_batches = (int32_t)((n_rows + pack_batch_rows - 1) / pack_batch_rows);
    int32_t ns = (n_threads < n_batches) ? n_threads : n_batches;
    if (ns < 1) ns = 1;
    if (ns > 128) ns = 128;

    pthread_t tids[128];
    FlatPackArgs wargs[128];
    int32_t base = n_batches / ns, rem = n_batches % ns, cur = 0;
    int32_t created = 0;
    for (int32_t s = 0; s < ns; s++) {
        int32_t cnt = base + (s < rem ? 1 : 0);
        wargs[s].tok_offs = tok_offs; wargs[s].tok_vals = tok_vals; wargs[s].n_rows = n_rows;
        wargs[s].b_start = cur; wargs[s].b_end = cur + cnt;
        wargs[s].pack_batch_rows = pack_batch_rows; wargs[s].eos_id = eos_id;
        wargs[s].seq_length = seq_length; wargs[s].strategy = strategy; wargs[s].out = &shards_out[s];
        cur += cnt;
        if (ns == 1) flat_pack_worker(&wargs[s]);
        else {
            if (pthread_create(&tids[s], NULL, flat_pack_worker, &wargs[s]) != 0) {
                NP_CHK_THREAD_JOIN(tids, created);
                for (int32_t j = 0; j < ns; j++) {
                    free(shards_out[j].ids_offs); free(shards_out[j].ids_vals);
                    free(shards_out[j].lens_offs); free(shards_out[j].lens_vals);
                    memset(&shards_out[j], 0, sizeof(PackedShardOut));
                }
                *out_n_shards = 0;
                return -5;
            }
            created++;
        }
    }
    if (ns > 1) NP_CHK_THREAD_JOIN(tids, created);
    int32_t err = 0;
    for (int32_t s = 0; s < ns; s++) if (shards_out[s].err != 0) err = shards_out[s].err;
    if (err != 0) {
        for (int32_t s = 0; s < ns; s++) {
            free(shards_out[s].ids_offs); free(shards_out[s].ids_vals);
            free(shards_out[s].lens_offs); free(shards_out[s].lens_vals);
            memset(&shards_out[s], 0, sizeof(PackedShardOut));
        }
    }
    *out_n_shards = ns;
    return err;
}
#endif
