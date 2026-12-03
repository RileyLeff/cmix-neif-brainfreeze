#ifndef BANK_FW_PRIOR_H_
#define BANK_FW_PRIOR_H_
#define BANK_FW_PRIOR_COEF 1
__attribute__((noinline)) inline void BankFwPriorAdd(float* gxn, const float* w,
    const float* p, const float* k, float gate, int y) {
  float dg = 0.0f;
  for (int o = 0; o < 208; o++) dg += (p[o] - (o == y ? 1.0f : 0.0f)) * k[o];
  dg *= gate;
  for (int i = 0; i < 192; i++) gxn[i] += w[i] * dg;
}
#endif
