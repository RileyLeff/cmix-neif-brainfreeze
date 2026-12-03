/* x86t.h - exact x86-64 address transform.
 * Converts relative 32-bit fields to absolute virtual addresses:
 *   XT_RIP  disp32 of RIP-relative ModRM operands (mod=00, rm=101, no SIB)
 *   XT_REL  rel32 of E8/E9 and 0F 80..8F
 * Walks the code ranges with the length decoder of x86p.h.  The parse never
 * depends on disp/imm VALUES, so the same walk over the transformed bytes
 * finds exactly the same fields: the inverse is the same loop with -1.
 * Fields that would run past the range end are left alone. */
#ifndef X86T_H
#define X86T_H
#include "x86p.h"
#define XT_RIP 1
#define XT_REL 2
#define XT_JCC 4

static void x86t_range(unsigned char *b, long lo, long hi, long vadj, int what, int dir) {
  long i = lo;
  x86_init();
  while (i < hi) {
    int op, rip = 0, rel = 0; long f = -1, end;
    x86_step(b[i]); i++;
    if (xr_role == XR_DISP && xr_fsz == 4 && xr_idx == 0 && (xr_mrm & 0x1c7) == 0x105) rip = 1;
    if (xr_role == XR_IMM && xr_fsz == 4 && xr_idx == 0) {
      op = xr_op;
      if (op == 0xe8 || op == 0xe9) rel = 1;
      if (op >= 0x180 && op < 0x190) rel = 2;
    }
    if ((rip && (what & XT_RIP)) || (rel == 1 && (what & XT_REL)) || (rel == 2 && (what & XT_JCC))) {
      f = i;
      end = i + 4 + (rip ? xr_ilen : 0);
      if (end <= hi) {
#ifndef EXP_BE
#define EXP_BE 0
#endif
        int be = (rel == 1 && (EXP_BE & 1) && xr_op == 0xe8) || (rip && (EXP_BE & 2));
        uint32_t v = (uint32_t)b[f] | (uint32_t)b[f + 1] << 8 | (uint32_t)b[f + 2] << 16 | (uint32_t)b[f + 3] << 24;
        if (be && dir < 0) v = v >> 24 | (v >> 8 & 0xff00) | (v << 8 & 0xff0000) | v << 24;
        uint32_t a = (uint32_t)(end + vadj);
        v = dir > 0 ? v + a : v - a;
        if (be && dir > 0) v = v >> 24 | (v >> 8 & 0xff00) | (v << 8 & 0xff0000) | v << 24;
        b[f] = (unsigned char)v; b[f + 1] = (unsigned char)(v >> 8);
        b[f + 2] = (unsigned char)(v >> 16); b[f + 3] = (unsigned char)(v >> 24);
      }
    }
#if EXP_BE & 28
    { int sw = 0;   /* EXP: other 32-bit fields stored high byte first (no address added) */
      if (xr_role == XR_IMM && xr_fsz == 4 && xr_idx == 0) { if (xr_op >= 0xb8 && xr_op <= 0xbf) sw = EXP_BE & 4; else if (!rel) sw = EXP_BE & 8; }
      if (xr_role == XR_DISP && xr_fsz == 4 && xr_idx == 0 && !rip) sw = EXP_BE & 16;
      if (sw && i + 4 <= hi) { unsigned char t = b[i]; b[i] = b[i + 3]; b[i + 3] = t; t = b[i + 1]; b[i + 1] = b[i + 2]; b[i + 2] = t; } }
#endif
  }
}
#endif
