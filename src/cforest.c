// cforest.c: compact, exact serving of scikit-learn tree ensembles. Only internal nodes are stored, 8 bytes each:
//   w: feature (fbits) | threshold rank in that feature's codebook (cbits) | type (2) | swap (1) | nan_left (1)
//   r: type 0 (both children internal): right child is at i + r, left child at i + 1
//      type 1 (one leaf): the internal child is at i + 1, r is the leaf's value code; swap = leaf is on the left
//      type 2 (both leaves): leaf codes; pack16 ? (left | right << 16) : left = r, right = r + 1
// Thresholds are floored to float32: for float32 x, x <= t (double) iff x <= floor32(t), so nothing changes.
// Outputs are accumulated tree by tree in order, then divided by the number of trees, as scikit-learn does.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { uint32_t w, r; } node_t;

#define QNAN 0xffffffffu

// Replace each value by the number of codebook entries below it: x <= cb[k] iff rank(x) <= k. NaN gets QNAN.
static void quantise(const float* X, int64_t rows, int nf, const float* cb, const int64_t* cboff, uint32_t* q) {
  for (int f = 0; f < nf; f++) {
    const float* base0 = cb + cboff[f];
    const int64_t n = cboff[f + 1] - cboff[f];
    if (n == 0) continue;  // no node looks at this feature
    for (int64_t r = 0; r < rows; r++) {
      const float v = X[r * nf + f];
      const float* lo = base0;
      int64_t len = n;
      while (len > 1) {  // branch-free lower bound
        const int64_t half = len / 2;
        lo += (lo[half - 1] < v) * half;
        len -= half;
      }
      q[r * nf + f] = v != v ? QNAN : (uint32_t)(lo - base0) + (*lo < v);
    }
  }
}

// go_left for one node, from either the raw value (compare with the codebook entry) or its precomputed rank
#define GO_LEFT(w, rank_code, row)                                                                      \
  ({                                                                                                    \
    int gl_;                                                                                            \
    if (quant) {                                                                                        \
      const uint32_t qv = q[((row)-r0) * nf + f];                                                       \
      gl_ = (qv <= (rank_code)) | ((int)NANL(w) & (qv == QNAN));                                        \
    } else {                                                                                            \
      const float v = X[(row)*nf + f];                                                                  \
      gl_ = (v <= cb[cboff[f] + (rank_code)]) | ((int)NANL(w) & (v != v));                              \
    }                                                                                                   \
    gl_;                                                                                                \
  })

#define TYPE(w) (((w) >> 28) & 3u)
#define SWAP(w) (((w) >> 30) & 1u)
#define NANL(w) (((w) >> 31) & 1u)

// Emit one tree in preorder, internal child first. code[u] = codebook rank of node u's threshold,
// leafcode[u] = value code of leaf u (pack16) or ignored. Returns number of internal nodes written, and the root
// (index, or -(leaf code + 1) if the tree is a single leaf). In append mode (!pack16) leaf codes are assigned here:
// *next_code is the next free value slot and order[] records which original leaf goes into each slot.
int64_t emit_tree(int64_t n, const int64_t* left, const int64_t* right, const int64_t* feature, const uint32_t* code,
                  const uint8_t* nanleft, const int64_t* leafcode, int fbits, int pack16, node_t* out, int64_t base,
                  int64_t* root, int64_t* next_code, int64_t* order, int64_t node_offset) {
  (void)n;
  if (left[0] < 0) {
    if (pack16) *root = -(leafcode[0] + 1);
    else { order[*next_code] = node_offset; *root = -(*next_code + 1); (*next_code)++; }
    return 0;
  }
  // explicit stack: (node, patch slot for the right offset or -1)
  int64_t cap = 1024, top = 0, count = 0;
  int64_t* st = malloc(2 * cap * sizeof *st);
  st[0] = 0, st[1] = -1, top = 1;
  *root = base;
  while (top > 0) {
    top--;
    int64_t u = st[2 * top], patch = st[2 * top + 1];
    int64_t i = base + count++;
    if (patch >= 0) out[patch].r = (uint32_t)(i - patch);
    int64_t a = left[u], b = right[u];
    uint32_t w = (uint32_t)feature[u] | (code[u] << fbits) | ((uint32_t)(nanleft[u] != 0) << 31);
    int al = left[a] < 0, bl = left[b] < 0;
    if (!al && !bl) {
      out[i].w = w;  // type 0; right offset patched when b is emitted
      if (top + 2 > cap) { cap *= 2; st = realloc(st, 2 * cap * sizeof *st); }
      st[2 * top] = b, st[2 * top + 1] = i, top++;
      st[2 * top] = a, st[2 * top + 1] = -1, top++;
    } else if (al && bl) {
      out[i].w = w | (2u << 28);
      if (pack16) out[i].r = (uint32_t)leafcode[a] | ((uint32_t)leafcode[b] << 16);
      else {
        out[i].r = (uint32_t)*next_code;
        order[(*next_code)++] = node_offset + a;
        order[(*next_code)++] = node_offset + b;
      }
    } else {
      int64_t leaf = al ? a : b, inner = al ? b : a;
      out[i].w = w | (1u << 28) | ((uint32_t)al << 30);
      if (pack16) out[i].r = (uint32_t)leafcode[leaf];
      else { out[i].r = (uint32_t)*next_code; order[(*next_code)++] = node_offset + leaf; }
      st[2 * top] = inner, st[2 * top + 1] = -1, top++;
    }
  }
  free(st);
  return count;
}

// X: rows x nf float32. out: rows x C doubles, zeroed by the caller. cb/cboff: codebooks. values: codes x C.
// Rows of a block are traversed K at a time (one step each in turn) so that node loads overlap instead of
// waiting on each other. All rows finish a tree before the next tree starts, so sums keep tree order.
#ifndef K
#define K 32
#endif
static inline __attribute__((always_inline)) void predict_impl(
    const node_t* nodes, const int64_t* roots, int64_t ntrees, const float* cb, const int64_t* cboff,
    const double* values, const int C, const int fbits, const uint32_t cmask, const int pack16, const float* X,
    int64_t rows, int nf, double* out, const int quant, uint32_t* q) {
  const uint32_t fmask = (1u << fbits) - 1;
  enum { BLOCK = 1024 };
#define ADD(row_, code_)                               \
  do {                                                 \
    const double* val = values + (int64_t)(code_)*C;   \
    double* o = out + (row_)*C;                        \
    for (int k = 0; k < C; k++) o[k] += val[k];        \
  } while (0)
  for (int64_t r0 = 0; r0 < rows; r0 += BLOCK) {
    int64_t r1 = r0 + BLOCK < rows ? r0 + BLOCK : rows;
    if (quant) quantise(X + r0 * nf, r1 - r0, nf, cb, cboff, q);
    for (int64_t t = 0; t < ntrees; t++) {
      const int64_t root = roots[t];
      if (root < 0) {
        for (int64_t row = r0; row < r1; row++) ADD(row, -root - 1);
        continue;
      }
      int64_t idx[K], row_[K], next = r0;
      int active = 0;
      while (active < K && next < r1) idx[active] = root, row_[active] = next++, active++;
      while (active > 0) {
        for (int c = 0; c < active; c++) {
          const int64_t i = idx[c];
          const node_t nd = nodes[i];
          const uint32_t f = nd.w & fmask;
          const int go_left = GO_LEFT(nd.w, (nd.w >> fbits) & cmask, row_[c]);
          const uint32_t type = TYPE(nd.w);
          int64_t code;
          if (type == 0) {
            idx[c] = i + (go_left ? 1 : (int64_t)nd.r);
            __builtin_prefetch(nodes + idx[c]);
            continue;
          } else if (type == 1) {
            if (go_left != (int)SWAP(nd.w)) {
              idx[c] = i + 1;
              continue;
            }
            code = nd.r;
          } else {
            if (pack16) code = go_left ? (nd.r & 0xffffu) : (nd.r >> 16);
            else code = (int64_t)nd.r + !go_left;
          }
          ADD(row_[c], code);
          if (next < r1) idx[c] = root, row_[c] = next++;
          else {  // retire this cursor: move the last one into its place and process it now
            active--;
            idx[c] = idx[active], row_[c] = row_[active];
            c--;
          }
        }
      }
    }
  }
  for (int64_t j = 0; j < rows * C; j++) out[j] /= (double)ntrees;
#undef ADD
}

#define DISPATCH(call)                                                      \
  do {                                                                      \
    uint32_t* q = quant ? malloc((size_t)(rows < 1024 ? rows : 1024) * nf * sizeof *q + 4) : NULL; \
    if (C == 1) call(1);                                                    \
    else if (C == 2) call(2);                                               \
    else call(C);                                                           \
    free(q);                                                                \
  } while (0)

// constant class counts and the quant flag let the compiler specialise the common cases
void predict(const node_t* nodes, const int64_t* roots, int64_t ntrees, const float* cb, const int64_t* cboff,
             const double* values, int C, int fbits, int cbits, int pack16, const float* X, int64_t rows, int nf,
             double* out, int quant) {
  const uint32_t cmask = (1u << cbits) - 1;
#define CALL(C_)                                                                                               \
  (quant ? predict_impl(nodes, roots, ntrees, cb, cboff, values, C_, fbits, cmask, pack16, X, rows, nf, out, 1, q) \
         : predict_impl(nodes, roots, ntrees, cb, cboff, values, C_, fbits, cmask, pack16, X, rows, nf, out, 0, q))
  DISPATCH(CALL);
#undef CALL
}

// ---- packed layout: 4-byte nodes, one extra word only when something does not fit ----------------------------
//   w: feature (fbits) | rank (cbits) | payload (s = 28 - fbits - cbits) | type (2) | swap (1) | nan_left (1)
//   swap: the child stored first (at the next word) is the right child. Type 0 stores the larger subtree first if the offset fits, else the smaller.
//   type 0 (both internal): payload = offset to the second child; all ones = the offset is in the next word
//   type 1 (one leaf):      payload = the leaf's code; all ones = the code is in the next word
//   type 2 (two leaves):    payload = left code | right code << s/2
//   type 3 (two leaves, codes too big): next word = left | right << 16, or two words if there are > 65536 codes
// Leaf codes are numbered by frequency, so common values stay inline.

// First pass, children before parents (scikit-learn numbers children after their parent): words per subtree.
static void sizes_packed(int64_t n, const int64_t* left, const int64_t* right, const int64_t* leafcode, int s,
                         int wide, int64_t* size) {
  const int64_t esc = (1LL << s) - 1, half = 1LL << (s / 2);
  for (int64_t u = n - 1; u >= 0; u--) {
    if (left[u] < 0) { size[u] = 0; continue; }
    int64_t a = left[u], b = right[u];
    if (left[a] < 0 && left[b] < 0) size[u] = (leafcode[a] < half && leafcode[b] < half) ? 1 : (wide ? 3 : 2);
    else if (left[a] < 0) size[u] = (leafcode[a] < esc ? 1 : 2) + size[b];
    else if (left[b] < 0) size[u] = (leafcode[b] < esc ? 1 : 2) + size[a];
    else {
      int64_t small = size[a] <= size[b] ? size[a] : size[b];
      size[u] = (1 + small < esc ? 1 : 2) + size[a] + size[b];
    }
  }
}

// Returns the words used by the tree; with out == NULL only measures.
int64_t emit_packed(int64_t n, const int64_t* left, const int64_t* right, const int64_t* feature, const uint32_t* code,
                    const uint8_t* nanleft, const int64_t* leafcode, int fbits, int cbits, int wide, uint32_t* out,
                    int64_t base, int64_t* root) {
  const int s = 28 - fbits - cbits;
  const int64_t esc = (1LL << s) - 1, half = 1LL << (s / 2);
  if (left[0] < 0) { *root = -(leafcode[0] + 1); return 0; }
  int64_t* size = calloc(n, sizeof *size);
  sizes_packed(n, left, right, leafcode, s, wide, size);
  const int64_t total = size[0];
  *root = base;
  if (out) {
    int64_t* pos = malloc(n * sizeof *pos);
    pos[0] = base;
    for (int64_t u = 0; u < n; u++) {  // parents come before children, so pos[u] is already known
      if (left[u] < 0) continue;
      int64_t a = left[u], b = right[u], i = pos[u];
      uint32_t w = (uint32_t)feature[u] | (code[u] << fbits) | ((uint32_t)(nanleft[u] != 0) << 31);
      uint32_t type, swap = 0;
      int64_t payload;
      const int al = left[a] < 0, bl = left[b] < 0;
      if (al && bl) {
        if (leafcode[a] < half && leafcode[b] < half) type = 2, payload = leafcode[a] | (leafcode[b] << (s / 2));
        else {
          type = 3, payload = 0;
          if (wide) out[i + 1] = (uint32_t)leafcode[a], out[i + 2] = (uint32_t)leafcode[b];
          else out[i + 1] = (uint32_t)leafcode[a] | ((uint32_t)leafcode[b] << 16);
        }
      } else if (al || bl) {
        const int64_t leaf = al ? a : b, inner = al ? b : a;
        type = 1, swap = al;
        if (leafcode[leaf] < esc) payload = leafcode[leaf], pos[inner] = i + 1;
        else payload = esc, out[i + 1] = (uint32_t)leafcode[leaf], pos[inner] = i + 2;
      } else {
        // the larger (more visited) subtree goes next to its parent when its size fits, else the smaller one does
        const int64_t big = size[a] >= size[b] ? a : b, small = big == a ? b : a;
        const int64_t first = 1 + size[big] < esc ? big : small, second = first == a ? b : a;
        swap = first == b;
        const int64_t hdr = 1 + size[first] < esc ? 1 : 2;
        const int64_t off = hdr + size[first];
        type = 0;
        if (hdr == 1) payload = off;
        else payload = esc, out[i + 1] = (uint32_t)off;
        pos[first] = i + hdr, pos[second] = i + off;
      }
      out[i] = w | ((uint32_t)payload << (fbits + cbits)) | (type << 28) | (swap << 30);
    }
    free(pos);
  }
  free(size);
  return total;
}

static inline __attribute__((always_inline)) void packed_impl(
    const uint32_t* nodes, const int64_t* roots, int64_t ntrees, const float* cb, const int64_t* cboff,
    const double* values, const int C, const int fbits, const int cbits, const int wide, const float* X,
    int64_t rows, int nf, double* out, const int quant, uint32_t* q) {
  const uint32_t fmask = (1u << fbits) - 1, cmask = (1u << cbits) - 1;
  const int s = 28 - fbits - cbits, pshift = fbits + cbits, half = s / 2;
  const uint32_t esc = (1u << s) - 1, hmask = (1u << half) - 1;
  enum { BLOCK = 1024 };
#define ADD(row_, code_)                             \
  do {                                               \
    const double* val = values + (int64_t)(code_)*C; \
    double* o = out + (row_)*C;                      \
    for (int k = 0; k < C; k++) o[k] += val[k];      \
  } while (0)
  for (int64_t r0 = 0; r0 < rows; r0 += BLOCK) {
    int64_t r1 = r0 + BLOCK < rows ? r0 + BLOCK : rows;
    if (quant) quantise(X + r0 * nf, r1 - r0, nf, cb, cboff, q);
    for (int64_t t = 0; t < ntrees; t++) {
      const int64_t root = roots[t];
      if (root < 0) {
        for (int64_t row = r0; row < r1; row++) ADD(row, -root - 1);
        continue;
      }
      int64_t idx[K], row_[K], next = r0;
      int active = 0;
      while (active < K && next < r1) idx[active] = root, row_[active] = next++, active++;
      while (active > 0) {
        for (int c = 0; c < active; c++) {
          const int64_t i = idx[c];
          const uint32_t w = nodes[i];
          const uint32_t f = w & fmask;
          const int go_left = GO_LEFT(w, (w >> fbits) & cmask, row_[c]);
          const uint32_t type = TYPE(w), payload = (w >> pshift) & esc;
          uint32_t code;
          if (type <= 1) {
            const int go_first = go_left ^ (int)SWAP(w);
            const int ext = payload == esc;
            if (type == 0) {
              int64_t off = payload;
              if (__builtin_expect(ext, 0)) off = nodes[i + 1];
              idx[c] = i + (go_first ? 1 + ext : off);
              __builtin_prefetch(nodes + idx[c]);
              continue;
            }
            if (go_first) {
              idx[c] = i + 1 + ext;
              continue;
            }
            code = ext ? nodes[i + 1] : payload;
          } else if (type == 2) {
            code = go_left ? (payload & hmask) : (payload >> half);
          } else {
            if (wide) code = nodes[i + 1 + !go_left];
            else code = go_left ? (nodes[i + 1] & 0xffffu) : (nodes[i + 1] >> 16);
          }
          ADD(row_[c], code);
          if (next < r1) idx[c] = root, row_[c] = next++;
          else {
            active--;
            idx[c] = idx[active], row_[c] = row_[active];
            c--;
          }
        }
      }
    }
  }
  for (int64_t j = 0; j < rows * C; j++) out[j] /= (double)ntrees;
#undef ADD
}

void predict_packed(const uint32_t* nodes, const int64_t* roots, int64_t ntrees, const float* cb,
                    const int64_t* cboff, const double* values, int C, int fbits, int cbits, int wide, const float* X,
                    int64_t rows, int nf, double* out, int quant) {
#define CALL(C_)                                                                                         \
  (quant ? packed_impl(nodes, roots, ntrees, cb, cboff, values, C_, fbits, cbits, wide, X, rows, nf, out, 1, q) \
         : packed_impl(nodes, roots, ntrees, cb, cboff, values, C_, fbits, cbits, wide, X, rows, nf, out, 0, q))
  DISPATCH(CALL);
#undef CALL
}
