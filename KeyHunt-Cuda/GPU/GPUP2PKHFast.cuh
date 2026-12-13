/*
 * High-Throughput Single-Target Compressed BTC P2PKH CUDA Fast Path
 *
 * Architecture:
 * - Native 32-bit PTX secp256k1 modular arithmetic (8 x uint32_t limbs mod p = 2^256 - 2^32 - 977)
 * - Warp-cooperative Montgomery batch inversion (__shfl_up_sync / __shfl_down_sync prefix tree)
 *   with L2-resident SoA prefix staging (uint4 vectorized) and odd symmetric group G = 2*FAST_H + 1
 * - Lane-0 SMEM-staged ctz-safegcd modular inversion (160 B SMEM/warp, zero warp divergence)
 * - Specialized fixed-length 33B SHA-256 + 32B RIPEMD-160 with PTX lop3.b32, funnelshift, __byte_perm,
 *   IADD3 fusion, constant-folded Round 0, and exact 7-round RIPEMD-160 early-exit
 * - GPU-side starting-point generation via 24-entry power-of-2 generator table in __constant__ memory
 * - Zero-branch fast kernel for safe waves + exact guarded fallback kernel near 0 / curve order n
 */

#ifndef GPUP2PKHFAST_CUH
#define GPUP2PKHFAST_CUH

#include <cuda_runtime.h>
#include <stdint.h>

#define FAST_H 383
#define FAST_G (2 * FAST_H + 1)
#define FAST_POW2_BITS 24
#define FAST_MAX_MATCHES 64

#ifndef FAST_MIN_BLOCKS
#define FAST_MIN_BLOCKS 4
#endif

struct FastMatch {
	uint32_t tid;
	uint32_t waveOffset;
	uint32_t localIdx;
	uint32_t pad;
};

struct FastMatchBuffer {
	volatile uint32_t count;
	uint32_t pad[3];
	FastMatch items[FAST_MAX_MATCHES];
};

// Generator tables & target Hash160 in warp-broadcast __constant__ memory
__constant__ uint4 c_FastGx[FAST_H][2];
__constant__ uint4 c_FastGy[FAST_H][2];
__constant__ uint32_t c_FastWaveGx[8];
__constant__ uint32_t c_FastWaveGy[8];
__constant__ uint32_t c_FastPow2Gx[FAST_POW2_BITS][8];
__constant__ uint32_t c_FastPow2Gy[FAST_POW2_BITS][8];
__constant__ uint32_t c_FastTargetH160[5];
__constant__ uint32_t c_FastTargetH2Adj;

__constant__ uint32_t c_FastSHA_K[64] = {
	0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
	0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
	0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
	0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
	0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
	0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
	0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
	0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
};

// ---------------------------------------------------------------------------
// 1. Native 32-bit PTX Field Arithmetic mod p = 2^256 - 2^32 - 977
// ---------------------------------------------------------------------------

__device__ __forceinline__ void copy256_u32(uint32_t d[8], const uint32_t s[8]) {
#pragma unroll
	for (int i = 0; i < 8; i++) d[i] = s[i];
}

__device__ __forceinline__ void load_const_u256(uint32_t dst[8], const uint4 src[2]) {
	uint4 v0 = src[0];
	uint4 v1 = src[1];
	dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
	dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

__device__ __forceinline__ uint32_t field_ge_p_u32(const uint32_t a[8]) {
	return (uint32_t)(((a[7] & a[6] & a[5] & a[4] & a[3] & a[2]) == 0xFFFFFFFFu) &&
		((a[1] == 0xFFFFFFFFu) || ((a[1] == 0xFFFFFFFEu) && (a[0] >= 0xFFFFFC2Fu))));
}

__device__ __forceinline__ void field_normalize_u32(uint32_t r[8]) {
	uint32_t q0, q1, q2, q3, q4, q5, q6, q7, c;
	asm(
		"add.cc.u32  %0, %9,  977;\n\t"
		"addc.cc.u32 %1, %10, 1;\n\t"
		"addc.cc.u32 %2, %11, 0;\n\t"
		"addc.cc.u32 %3, %12, 0;\n\t"
		"addc.cc.u32 %4, %13, 0;\n\t"
		"addc.cc.u32 %5, %14, 0;\n\t"
		"addc.cc.u32 %6, %15, 0;\n\t"
		"addc.cc.u32 %7, %16, 0;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(q0), "=&r"(q1), "=&r"(q2), "=&r"(q3), "=&r"(q4), "=&r"(q5), "=&r"(q6), "=&r"(q7), "=&r"(c)
		: "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
	);
	if (c) {
		r[0] = q0; r[1] = q1; r[2] = q2; r[3] = q3;
		r[4] = q4; r[5] = q5; r[6] = q6; r[7] = q7;
	}
}

// Fast-path canonicalization: skips the 8-limb addc chain except when top 6 limbs are 0xFFFFFFFF (~2^-192 probability)
__device__ __forceinline__ void field_normalize_fast_u32(uint32_t r[8]) {
	if (__builtin_expect((r[7] & r[6] & r[5] & r[4] & r[3] & r[2]) == 0xFFFFFFFFu, 0)) {
		field_normalize_u32(r);
	}
}

__device__ __forceinline__ bool field_is_zero_u32(const uint32_t a[8]) {
	if ((a[0] | a[1] | a[2] | a[3] | a[4] | a[5] | a[6] | a[7]) == 0u) return true;
	return ((a[7] & a[6] & a[5] & a[4] & a[3] & a[2]) == 0xFFFFFFFFu) &&
		(a[1] == 0xFFFFFFFEu) && (a[0] == 0xFFFFFC2Fu);
}

// Exact modular subtraction for all a, b in [0, 2^256 - 1]
__device__ __forceinline__ void field_sub_u32(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t t0, t1, t2, t3, t4, t5, t6, t7, borrow;
	asm(
		"sub.cc.u32  %0, %9,  %17;\n\t"
		"subc.cc.u32 %1, %10, %18;\n\t"
		"subc.cc.u32 %2, %11, %19;\n\t"
		"subc.cc.u32 %3, %12, %20;\n\t"
		"subc.cc.u32 %4, %13, %21;\n\t"
		"subc.cc.u32 %5, %14, %22;\n\t"
		"subc.cc.u32 %6, %15, %23;\n\t"
		"subc.cc.u32 %7, %16, %24;\n\t"
		"subc.u32    %8, 0, 0;\n\t"
		: "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(borrow)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t c0 = borrow & 977u;
	uint32_t c1 = borrow & 1u;
	uint32_t borrow2;
	asm(
		"sub.cc.u32  %0, %9,  %17;\n\t"
		"subc.cc.u32 %1, %10, %18;\n\t"
		"subc.cc.u32 %2, %11, 0;\n\t"
		"subc.cc.u32 %3, %12, 0;\n\t"
		"subc.cc.u32 %4, %13, 0;\n\t"
		"subc.cc.u32 %5, %14, 0;\n\t"
		"subc.cc.u32 %6, %15, 0;\n\t"
		"subc.cc.u32 %7, %16, 0;\n\t"
		"subc.u32    %8, 0, 0;\n\t"
		: "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3]), "=&r"(r[4]), "=&r"(r[5]), "=&r"(r[6]), "=&r"(r[7]), "=&r"(borrow2)
		: "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7), "r"(c0), "r"(c1)
	);
	if (borrow2) {
		asm(
			"sub.cc.u32  %0, %0, 977;\n\t"
			"subc.cc.u32 %1, %1, 1;\n\t"
			"subc.cc.u32 %2, %2, 0;\n\t"
			"subc.cc.u32 %3, %3, 0;\n\t"
			"subc.cc.u32 %4, %4, 0;\n\t"
			"subc.cc.u32 %5, %5, 0;\n\t"
			"subc.cc.u32 %6, %6, 0;\n\t"
			"subc.u32    %7, %7, 0;\n\t"
			: "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7])
		);
	}
}

// Exact modular addition for all a, b in [0, 2^256 - 1]
__device__ __forceinline__ void field_add_u32(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t s0, s1, s2, s3, s4, s5, s6, s7, c1;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t"
		"addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t"
		"addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t"
		"addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7), "=&r"(c1)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t q0, q1, q2, q3, q4, q5, q6, q7, c2;
	asm(
		"add.cc.u32  %0, %9,  977;\n\t"
		"addc.cc.u32 %1, %10, 1;\n\t"
		"addc.cc.u32 %2, %11, 0;\n\t"
		"addc.cc.u32 %3, %12, 0;\n\t"
		"addc.cc.u32 %4, %13, 0;\n\t"
		"addc.cc.u32 %5, %14, 0;\n\t"
		"addc.cc.u32 %6, %15, 0;\n\t"
		"addc.cc.u32 %7, %16, 0;\n\t"
		"addc.u32    %8, %17, 0;\n\t"
		: "=&r"(q0), "=&r"(q1), "=&r"(q2), "=&r"(q3), "=&r"(q4), "=&r"(q5), "=&r"(q6), "=&r"(q7), "=&r"(c2)
		: "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(s7), "r"(c1)
	);
	if (c2) {
		if (c2 > 1u) {
			asm(
				"add.cc.u32  %0, %0, 977;\n\t"
				"addc.cc.u32 %1, %1, 1;\n\t"
				"addc.cc.u32 %2, %2, 0;\n\t"
				"addc.cc.u32 %3, %3, 0;\n\t"
				"addc.cc.u32 %4, %4, 0;\n\t"
				"addc.cc.u32 %5, %5, 0;\n\t"
				"addc.cc.u32 %6, %6, 0;\n\t"
				"addc.u32    %7, %7, 0;\n\t"
				: "+r"(q0), "+r"(q1), "+r"(q2), "+r"(q3), "+r"(q4), "+r"(q5), "+r"(q6), "+r"(q7)
			);
		}
		r[0] = q0; r[1] = q1; r[2] = q2; r[3] = q3;
		r[4] = q4; r[5] = q5; r[6] = q6; r[7] = q7;
	} else {
		r[0] = s0; r[1] = s1; r[2] = s2; r[3] = s3;
		r[4] = s4; r[5] = s5; r[6] = s6; r[7] = s7;
	}
}

// Fast modular addition when output only needs to fit in 256 bits (< 2^256, congruent mod p)
__device__ __forceinline__ void field_add_u32_lazy(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t s0, s1, s2, s3, s4, s5, s6, s7, c1;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t"
		"addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t"
		"addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t"
		"addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7), "=&r"(c1)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t c0 = (0u - c1) & 977u, c2;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, 0;\n\t"
		"addc.cc.u32 %3, %12, 0;\n\t"
		"addc.cc.u32 %4, %13, 0;\n\t"
		"addc.cc.u32 %5, %14, 0;\n\t"
		"addc.cc.u32 %6, %15, 0;\n\t"
		"addc.cc.u32 %7, %16, 0;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3]), "=&r"(r[4]), "=&r"(r[5]), "=&r"(r[6]), "=&r"(r[7]), "=&r"(c2)
		: "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(s7), "r"(c0), "r"(c1)
	);
	if (c2) {
		asm(
			"add.cc.u32  %0, %0, 977;\n\t"
			"addc.cc.u32 %1, %1, 1;\n\t"
			"addc.cc.u32 %2, %2, 0;\n\t"
			"addc.cc.u32 %3, %3, 0;\n\t"
			"addc.cc.u32 %4, %4, 0;\n\t"
			"addc.cc.u32 %5, %5, 0;\n\t"
			"addc.cc.u32 %6, %6, 0;\n\t"
			"addc.u32    %7, %7, 0;\n\t"
			: "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7])
		);
	}
}

// Single-borrow subtraction for a < 2^256, canonical b < p -> r < 2^256 (and canonical r < p when a < p)
__device__ __forceinline__ void field_sub_canon_u32(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t t0, t1, t2, t3, t4, t5, t6, t7, borrow;
	asm(
		"sub.cc.u32  %0, %9,  %17;\n\t"
		"subc.cc.u32 %1, %10, %18;\n\t"
		"subc.cc.u32 %2, %11, %19;\n\t"
		"subc.cc.u32 %3, %12, %20;\n\t"
		"subc.cc.u32 %4, %13, %21;\n\t"
		"subc.cc.u32 %5, %14, %22;\n\t"
		"subc.cc.u32 %6, %15, %23;\n\t"
		"subc.cc.u32 %7, %16, %24;\n\t"
		"subc.u32    %8, 0,   0;\n\t"
		: "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(borrow)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t c0 = borrow & 977u;
	uint32_t c1 = borrow & 1u;
	asm(
		"sub.cc.u32  %0, %8,  %16;\n\t"
		"subc.cc.u32 %1, %9,  %17;\n\t"
		"subc.cc.u32 %2, %10, 0;\n\t"
		"subc.cc.u32 %3, %11, 0;\n\t"
		"subc.cc.u32 %4, %12, 0;\n\t"
		"subc.cc.u32 %5, %13, 0;\n\t"
		"subc.cc.u32 %6, %14, 0;\n\t"
		"subc.u32    %7, %15, 0;\n\t"
		: "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3]), "=&r"(r[4]), "=&r"(r[5]), "=&r"(r[6]), "=&r"(r[7])
		: "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7), "r"(c0), "r"(c1)
	);
}

// Fast canonical modular addition for a, b < p -> r in [0, 2^256 - 1] (single carry pass, branchless)
__device__ __forceinline__ void field_add_canon_lazy_u32(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t s0, s1, s2, s3, s4, s5, s6, s7, c1;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t"
		"addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t"
		"addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t"
		"addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7), "=&r"(c1)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t c0 = (0u - c1) & 977u;
	asm(
		"add.cc.u32  %0, %8,  %16;\n\t"
		"addc.cc.u32 %1, %9,  %17;\n\t"
		"addc.cc.u32 %2, %10, 0;\n\t"
		"addc.cc.u32 %3, %11, 0;\n\t"
		"addc.cc.u32 %4, %12, 0;\n\t"
		"addc.cc.u32 %5, %13, 0;\n\t"
		"addc.cc.u32 %6, %14, 0;\n\t"
		"addc.u32    %7, %15, 0;\n\t"
		: "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3]), "=&r"(r[4]), "=&r"(r[5]), "=&r"(r[6]), "=&r"(r[7])
		: "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(s7), "r"(c0), "r"(c1)
	);
}

// Fast exact LSB parity of ((t - b) mod p) where t < 2^256 and canonical b < p
__device__ __forceinline__ uint32_t field_sub_parity_u32(const uint32_t t[8], const uint32_t b[8]) {
	uint32_t d0, d1, d2, d3, d4, d5, d6, d7, borrow;
	asm(
		"sub.cc.u32  %0, %9,  %17;\n\t"
		"subc.cc.u32 %1, %10, %18;\n\t"
		"subc.cc.u32 %2, %11, %19;\n\t"
		"subc.cc.u32 %3, %12, %20;\n\t"
		"subc.cc.u32 %4, %13, %21;\n\t"
		"subc.cc.u32 %5, %14, %22;\n\t"
		"subc.cc.u32 %6, %15, %23;\n\t"
		"subc.cc.u32 %7, %16, %24;\n\t"
		"subc.u32    %8, 0,   0;\n\t"
		: "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7), "=&r"(borrow)
		: "r"(t[0]), "r"(t[1]), "r"(t[2]), "r"(t[3]), "r"(t[4]), "r"(t[5]), "r"(t[6]), "r"(t[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t flip = borrow & 1u;
	if (__builtin_expect((borrow == 0u) && ((d7 & d6 & d5 & d4 & d3 & d2) == 0xFFFFFFFFu), 0)) {
		if (d1 == 0xFFFFFFFFu || (d1 == 0xFFFFFFFEu && d0 >= 0xFFFFFC2Fu)) flip = 1u;
	}
	return (d0 ^ flip) & 1u;
}

// 1-pass exact LSB parity of ((t + b) mod p) where t < 2^256 and canonical b < p
__device__ __forceinline__ uint32_t field_add_parity_u32(const uint32_t t[8], const uint32_t b[8]) {
	uint32_t s0, s1, s2, s3, s4, s5, s6, s7, c1;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t"
		"addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t"
		"addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t"
		"addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7), "=&r"(c1)
		: "r"(t[0]), "r"(t[1]), "r"(t[2]), "r"(t[3]), "r"(t[4]), "r"(t[5]), "r"(t[6]), "r"(t[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	uint32_t flip = c1;
	if (__builtin_expect((s7 & s6 & s5 & s4 & s3 & s2) == 0xFFFFFFFFu, 0)) {
		if (c1 == 0u) {
			if (s1 == 0xFFFFFFFFu || (s1 == 0xFFFFFFFEu && s0 >= 0xFFFFFC2Fu)) flip ^= 1u;
		} else {
			if (s1 >= 0xFFFFFFFEu || (s1 == 0xFFFFFFFDu && s0 >= 0xFFFFF85Eu)) flip ^= 1u;
		}
	}
	return (s0 ^ flip) & 1u;
}

__device__ __forceinline__ void field_neg_u32(uint32_t r[8], const uint32_t a[8]) {
	const uint32_t z[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
	field_sub_u32(r, z, a);
}

__device__ __forceinline__ bool field_eq_u32(const uint32_t a[8], const uint32_t b[8]) {
	uint32_t diff[8];
	field_sub_u32(diff, a, b);
	return field_is_zero_u32(diff);
}

__device__ __forceinline__ void wide_reduce_secp256k1(uint32_t r[8], const uint32_t s[16]) {
	uint32_t lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, lo8;
	uint32_t hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, hi8;
	asm(
		"{\n\t"
		".reg .u64 u0, u1, u2, u3, u4, u5, u6, u7;\n\t"
		".reg .u32 l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
		"mul.wide.u32 u0, %26, 977;\n\t mul.wide.u32 u1, %27, 977;\n\t"
		"mul.wide.u32 u2, %28, 977;\n\t mul.wide.u32 u3, %29, 977;\n\t"
		"mul.wide.u32 u4, %30, 977;\n\t mul.wide.u32 u5, %31, 977;\n\t"
		"mul.wide.u32 u6, %32, 977;\n\t mul.wide.u32 u7, %33, 977;\n\t"
		"mov.b64 {l0, h0}, u0;\n\t mov.b64 {l1, h1}, u1;\n\t"
		"mov.b64 {l2, h2}, u2;\n\t mov.b64 {l3, h3}, u3;\n\t"
		"mov.b64 {l4, h4}, u4;\n\t mov.b64 {l5, h5}, u5;\n\t"
		"mov.b64 {l6, h6}, u6;\n\t mov.b64 {l7, h7}, u7;\n\t"
		"add.cc.u32  %0, l0, %18;\n\t addc.cc.u32 %1, l1, %19;\n\t"
		"addc.cc.u32 %2, l2, %20;\n\t addc.cc.u32 %3, l3, %21;\n\t"
		"addc.cc.u32 %4, l4, %22;\n\t addc.cc.u32 %5, l5, %23;\n\t"
		"addc.cc.u32 %6, l6, %24;\n\t addc.cc.u32 %7, l7, %25;\n\t"
		"addc.u32    %8, 0,  0;\n\t"
		"add.cc.u32  %9,  h0, %26;\n\t addc.cc.u32 %10, h1, %27;\n\t"
		"addc.cc.u32 %11, h2, %28;\n\t addc.cc.u32 %12, h3, %29;\n\t"
		"addc.cc.u32 %13, h4, %30;\n\t addc.cc.u32 %14, h5, %31;\n\t"
		"addc.cc.u32 %15, h6, %32;\n\t addc.cc.u32 %16, h7, %33;\n\t"
		"addc.u32    %17, 0,  0;\n\t"
		"}"
		: "=&r"(lo0), "=&r"(lo1), "=&r"(lo2), "=&r"(lo3), "=&r"(lo4), "=&r"(lo5), "=&r"(lo6), "=&r"(lo7), "=&r"(lo8),
		  "=&r"(hi0), "=&r"(hi1), "=&r"(hi2), "=&r"(hi3), "=&r"(hi4), "=&r"(hi5), "=&r"(hi6), "=&r"(hi7), "=&r"(hi8)
		: "r"(s[0]), "r"(s[1]), "r"(s[2]), "r"(s[3]), "r"(s[4]), "r"(s[5]), "r"(s[6]), "r"(s[7]),
		  "r"(s[8]), "r"(s[9]), "r"(s[10]), "r"(s[11]), "r"(s[12]), "r"(s[13]), "r"(s[14]), "r"(s[15])
	);
	uint32_t t0 = lo0, t1, t2, t3, t4, t5, t6, t7, t8, t9;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, %25, 0;\n\t"
		: "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(t8), "=&r"(t9)
		: "r"(lo1), "r"(lo2), "r"(lo3), "r"(lo4), "r"(lo5), "r"(lo6), "r"(lo7), "r"(lo8),
		  "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(hi4), "r"(hi5), "r"(hi6), "r"(hi7), "r"(hi8)
	);
	uint64_t f0 = (uint64_t)t8 * 977ULL;
	uint64_t s12 = (f0 >> 32) + (uint64_t)t8 + (uint64_t)t9 * 977ULL;
	uint32_t a0 = (uint32_t)f0;
	uint32_t a1 = (uint32_t)s12;
	uint32_t a2 = (uint32_t)(s12 >> 32) + t9;
	uint32_t c;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t addc.cc.u32 %3, %12, 0;\n\t"
		"addc.cc.u32 %4, %13, 0;\n\t   addc.cc.u32 %5, %14, 0;\n\t"
		"addc.cc.u32 %6, %15, 0;\n\t   addc.cc.u32 %7, %16, 0;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3]), "=&r"(r[4]), "=&r"(r[5]), "=&r"(r[6]), "=&r"(r[7]), "=&r"(c)
		: "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7), "r"(a0), "r"(a1), "r"(a2)
	);
	if (__builtin_expect(c != 0u, 0)) {
		asm(
			"add.cc.u32  %0, %0, 977;\n\t addc.cc.u32 %1, %1, 1;\n\t"
			"addc.cc.u32 %2, %2, 0;\n\t   addc.cc.u32 %3, %3, 0;\n\t"
			"addc.cc.u32 %4, %4, 0;\n\t   addc.cc.u32 %5, %5, 0;\n\t"
			"addc.cc.u32 %6, %6, 0;\n\t   addc.u32    %7, %7, 0;\n\t"
			: "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7])
		);
	}
}

__device__ __forceinline__ void mul128_ptx_u32(uint32_t out[8], const uint32_t x[4], const uint32_t y[4]) {
	asm(
		"{\n\t"
		".reg .u64 p0, p1, p2, p3;\n\t .reg .u32 l0, l1, l2, l3, h0, h1, h2, h3;\n\t"
		"mul.wide.u32 p0,%5,%9;\n\t mul.wide.u32 p1,%6,%9;\n\t mul.wide.u32 p2,%7,%9;\n\t mul.wide.u32 p3,%8,%9;\n\t"
		"mov.b64 {l0,h0},p0;\n\t mov.b64 {l1,h1},p1;\n\t mov.b64 {l2,h2},p2;\n\t mov.b64 {l3,h3},p3;\n\t"
		"mov.u32 %0,l0;\n\t add.cc.u32 %1,h0,l1;\n\t addc.cc.u32 %2,h1,l2;\n\t addc.cc.u32 %3,h2,l3;\n\t addc.u32 %4,h3,0;\n\t"
		"}"
		: "=&r"(out[0]), "=&r"(out[1]), "=&r"(out[2]), "=&r"(out[3]), "=&r"(out[4])
		: "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[0])
	);
#pragma unroll
	for (int j = 1; j < 4; j++) {
		asm(
			"{\n\t"
			".reg .u64 p0, p1, p2, p3;\n\t .reg .u32 l0, l1, l2, l3, h0, h1, h2, h3;\n\t"
			"mul.wide.u32 p0,%5,%9;\n\t mul.wide.u32 p1,%6,%9;\n\t mul.wide.u32 p2,%7,%9;\n\t mul.wide.u32 p3,%8,%9;\n\t"
			"mov.b64 {l0,h0},p0;\n\t mov.b64 {l1,h1},p1;\n\t mov.b64 {l2,h2},p2;\n\t mov.b64 {l3,h3},p3;\n\t"
			"add.cc.u32 %0,%0,l0;\n\t addc.cc.u32 %1,%1,l1;\n\t addc.cc.u32 %2,%2,l2;\n\t addc.cc.u32 %3,%3,l3;\n\t addc.u32 %4,0,0;\n\t"
			"add.cc.u32 %1,%1,h0;\n\t addc.cc.u32 %2,%2,h1;\n\t addc.cc.u32 %3,%3,h2;\n\t addc.u32 %4,%4,h3;\n\t"
			"}"
			: "+r"(out[j + 0]), "+r"(out[j + 1]), "+r"(out[j + 2]), "+r"(out[j + 3]), "=r"(out[j + 4])
			: "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[j])
		);
	}
}

__device__ __forceinline__ uint32_t absdiff128_ptx_u32(uint32_t d[4], const uint32_t u[4], const uint32_t v[4]) {
	uint32_t d0[4], d1[4], b;
	asm(
		"sub.cc.u32  %0, %5, %9;\n\t subc.cc.u32 %1, %6, %10;\n\t subc.cc.u32 %2, %7, %11;\n\t subc.cc.u32 %3, %8, %12;\n\t subc.u32 %4, 0, 0;\n\t"
		: "=&r"(d0[0]), "=&r"(d0[1]), "=&r"(d0[2]), "=&r"(d0[3]), "=&r"(b)
		: "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
	);
	asm(
		"sub.cc.u32  %0, %4, %8;\n\t subc.cc.u32 %1, %5, %9;\n\t subc.cc.u32 %2, %6, %10;\n\t subc.u32 %3, %7, %11;\n\t"
		: "=&r"(d1[0]), "=&r"(d1[1]), "=&r"(d1[2]), "=&r"(d1[3])
		: "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3])
	);
	for (int i = 0; i < 4; i++) d[i] = b ? d1[i] : d0[i];
	return b & 1u;
}

// Pure-PTX 4x4 subtractive Karatsuba modular multiply (48 mul.wide + 128/clk IADD.X carry chains)
__device__ __forceinline__ void field_mul_cached_b_u32(
	uint32_t r[8], const uint32_t a[8], const uint32_t b[8], const uint32_t dB[4], uint32_t sB)
{
	uint32_t L[8], H[8], M[8], dA[4];
	mul128_ptx_u32(L, &a[0], &b[0]);
	mul128_ptx_u32(H, &a[4], &b[4]);
	uint32_t sA = absdiff128_ptx_u32(dA, &a[0], &a[4]);
	mul128_ptx_u32(M, dA, dB);

	uint32_t lh[9], mid[9];
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t addc.cc.u32 %1, %10, %18;\n\t addc.cc.u32 %2, %11, %19;\n\t addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t addc.cc.u32 %5, %14, %22;\n\t addc.cc.u32 %6, %15, %23;\n\t addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=&r"(lh[0]), "=&r"(lh[1]), "=&r"(lh[2]), "=&r"(lh[3]), "=&r"(lh[4]), "=&r"(lh[5]), "=&r"(lh[6]), "=&r"(lh[7]), "=&r"(lh[8])
		: "r"(L[0]), "r"(L[1]), "r"(L[2]), "r"(L[3]), "r"(L[4]), "r"(L[5]), "r"(L[6]), "r"(L[7]),
		  "r"(H[0]), "r"(H[1]), "r"(H[2]), "r"(H[3]), "r"(H[4]), "r"(H[5]), "r"(H[6]), "r"(H[7])
	);

	if (sA == sB) {
		asm(
			"sub.cc.u32  %0, %9,  %18;\n\t subc.cc.u32 %1, %10, %19;\n\t subc.cc.u32 %2, %11, %20;\n\t subc.cc.u32 %3, %12, %21;\n\t"
			"subc.cc.u32 %4, %13, %22;\n\t subc.cc.u32 %5, %14, %23;\n\t subc.cc.u32 %6, %15, %24;\n\t subc.cc.u32 %7, %16, %25;\n\t"
			"subc.u32    %8, %17, 0;\n\t"
			: "=&r"(mid[0]), "=&r"(mid[1]), "=&r"(mid[2]), "=&r"(mid[3]), "=&r"(mid[4]), "=&r"(mid[5]), "=&r"(mid[6]), "=&r"(mid[7]), "=&r"(mid[8])
			: "r"(lh[0]), "r"(lh[1]), "r"(lh[2]), "r"(lh[3]), "r"(lh[4]), "r"(lh[5]), "r"(lh[6]), "r"(lh[7]), "r"(lh[8]),
			  "r"(M[0]), "r"(M[1]), "r"(M[2]), "r"(M[3]), "r"(M[4]), "r"(M[5]), "r"(M[6]), "r"(M[7])
		);
	} else {
		asm(
			"add.cc.u32  %0, %9,  %18;\n\t addc.cc.u32 %1, %10, %19;\n\t addc.cc.u32 %2, %11, %20;\n\t addc.cc.u32 %3, %12, %21;\n\t"
			"addc.cc.u32 %4, %13, %22;\n\t addc.cc.u32 %5, %14, %23;\n\t addc.cc.u32 %6, %15, %24;\n\t addc.cc.u32 %7, %16, %25;\n\t"
			"addc.u32    %8, %17, 0;\n\t"
			: "=&r"(mid[0]), "=&r"(mid[1]), "=&r"(mid[2]), "=&r"(mid[3]), "=&r"(mid[4]), "=&r"(mid[5]), "=&r"(mid[6]), "=&r"(mid[7]), "=&r"(mid[8])
			: "r"(lh[0]), "r"(lh[1]), "r"(lh[2]), "r"(lh[3]), "r"(lh[4]), "r"(lh[5]), "r"(lh[6]), "r"(lh[7]), "r"(lh[8]),
			  "r"(M[0]), "r"(M[1]), "r"(M[2]), "r"(M[3]), "r"(M[4]), "r"(M[5]), "r"(M[6]), "r"(M[7])
		);
	}

	uint32_t s[16];
	for (int i = 0; i < 4; i++) s[i] = L[i];
	asm(
		"add.cc.u32  %0,  %12, %24;\n\t addc.cc.u32 %1,  %13, %25;\n\t addc.cc.u32 %2,  %14, %26;\n\t addc.cc.u32 %3,  %15, %27;\n\t"
		"addc.cc.u32 %4,  %16, %28;\n\t addc.cc.u32 %5,  %17, %29;\n\t addc.cc.u32 %6,  %18, %30;\n\t addc.cc.u32 %7,  %19, %31;\n\t"
		"addc.cc.u32 %8,  %20, %32;\n\t addc.cc.u32 %9,  %21, 0;\n\t   addc.cc.u32 %10, %22, 0;\n\t   addc.u32    %11, %23, 0;\n\t"
		: "=&r"(s[4]), "=&r"(s[5]), "=&r"(s[6]), "=&r"(s[7]), "=&r"(s[8]), "=&r"(s[9]), "=&r"(s[10]), "=&r"(s[11]), "=&r"(s[12]), "=&r"(s[13]), "=&r"(s[14]), "=&r"(s[15])
		: "r"(L[4]), "r"(L[5]), "r"(L[6]), "r"(L[7]),
		  "r"(H[0]), "r"(H[1]), "r"(H[2]), "r"(H[3]), "r"(H[4]), "r"(H[5]), "r"(H[6]), "r"(H[7]),
		  "r"(mid[0]), "r"(mid[1]), "r"(mid[2]), "r"(mid[3]), "r"(mid[4]), "r"(mid[5]), "r"(mid[6]), "r"(mid[7]), "r"(mid[8])
	);
	wide_reduce_secp256k1(r, s);
}

__device__ __forceinline__ void field_mul_u32(uint32_t r[8], const uint32_t a[8], const uint32_t b[8]) {
	uint32_t dB[4];
	uint32_t sB = absdiff128_ptx_u32(dB, &b[0], &b[4]);
	field_mul_cached_b_u32(r, a, b, dB, sB);
}

struct FastU256 { uint32_t v[8]; };
struct FastPt   { FastU256 x, y; };

__device__ __forceinline__ void fast_store_prefix_v4(uint4* p, uint4 v) {
	asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 fast_load_prefix_v4(const uint4* p) {
	uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
	asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
	             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
	asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
	             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
	return v;
}

__device__ __noinline__ FastU256 field_mul_noinline_val(FastU256 a, FastU256 b) {
	FastU256 r;
	field_mul_u32(r.v, a.v, b.v);
	return r;
}

__device__ __forceinline__ void field_sqr_u32(uint32_t r[8], const uint32_t a[8]) {
	uint32_t s[16];
	asm(
		"{\n\t"
		".reg .u64 p1, p2, p3, p4, p5, p6, p7;\n\t"
		".reg .u32 l1, l2, l3, l4, l5, l6, l7, h1, h2, h3, h4, h5, h6, h7;\n\t"
		"mul.wide.u32 p1, %9,  %8;\n\t mul.wide.u32 p2, %10, %8;\n\t"
		"mul.wide.u32 p3, %11, %8;\n\t mul.wide.u32 p4, %12, %8;\n\t"
		"mul.wide.u32 p5, %13, %8;\n\t mul.wide.u32 p6, %14, %8;\n\t"
		"mul.wide.u32 p7, %15, %8;\n\t"
		"mov.b64 {l1, h1}, p1;\n\t mov.b64 {l2, h2}, p2;\n\t"
		"mov.b64 {l3, h3}, p3;\n\t mov.b64 {l4, h4}, p4;\n\t"
		"mov.b64 {l5, h5}, p5;\n\t mov.b64 {l6, h6}, p6;\n\t"
		"mov.b64 {l7, h7}, p7;\n\t"
		"mov.u32     %0, l1;\n\t"
		"add.cc.u32  %1, h1, l2;\n\t addc.cc.u32 %2, h2, l3;\n\t"
		"addc.cc.u32 %3, h3, l4;\n\t addc.cc.u32 %4, h4, l5;\n\t"
		"addc.cc.u32 %5, h5, l6;\n\t addc.cc.u32 %6, h6, l7;\n\t"
		"addc.u32    %7, h7, 0;\n\t"
		"}"
		: "=&r"(s[1]), "=&r"(s[2]), "=&r"(s[3]), "=&r"(s[4]), "=&r"(s[5]), "=&r"(s[6]), "=&r"(s[7]), "=&r"(s[8])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	asm(
		"{\n\t"
		".reg .u64 p2, p3, p4, p5, p6, p7;\n\t .reg .u32 l2, l3, l4, l5, l6, l7, h2, h3, h4, h5, h6, h7;\n\t"
		"mul.wide.u32 p2, %8,  %7;\n\t mul.wide.u32 p3, %9,  %7;\n\t"
		"mul.wide.u32 p4, %10, %7;\n\t mul.wide.u32 p5, %11, %7;\n\t"
		"mul.wide.u32 p6, %12, %7;\n\t mul.wide.u32 p7, %13, %7;\n\t"
		"mov.b64 {l2, h2}, p2;\n\t mov.b64 {l3, h3}, p3;\n\t"
		"mov.b64 {l4, h4}, p4;\n\t mov.b64 {l5, h5}, p5;\n\t"
		"mov.b64 {l6, h6}, p6;\n\t mov.b64 {l7, h7}, p7;\n\t"
		"add.cc.u32  %0, %0, l2;\n\t addc.cc.u32 %1, %1, l3;\n\t addc.cc.u32 %2, %2, l4;\n\t"
		"addc.cc.u32 %3, %3, l5;\n\t addc.cc.u32 %4, %4, l6;\n\t addc.cc.u32 %5, %5, l7;\n\t addc.u32 %6, 0, 0;\n\t"
		"add.cc.u32  %1, %1, h2;\n\t addc.cc.u32 %2, %2, h3;\n\t addc.cc.u32 %3, %3, h4;\n\t"
		"addc.cc.u32 %4, %4, h5;\n\t addc.cc.u32 %5, %5, h6;\n\t addc.u32    %6, %6, h7;\n\t"
		"}"
		: "+r"(s[3]), "+r"(s[4]), "+r"(s[5]), "+r"(s[6]), "+r"(s[7]), "+r"(s[8]), "=r"(s[9])
		: "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	asm(
		"{\n\t"
		".reg .u64 p3, p4, p5, p6, p7;\n\t .reg .u32 l3, l4, l5, l6, l7, h3, h4, h5, h6, h7;\n\t"
		"mul.wide.u32 p3, %7,  %6;\n\t mul.wide.u32 p4, %8,  %6;\n\t"
		"mul.wide.u32 p5, %9,  %6;\n\t mul.wide.u32 p6, %10, %6;\n\t mul.wide.u32 p7, %11, %6;\n\t"
		"mov.b64 {l3, h3}, p3;\n\t mov.b64 {l4, h4}, p4;\n\t"
		"mov.b64 {l5, h5}, p5;\n\t mov.b64 {l6, h6}, p6;\n\t mov.b64 {l7, h7}, p7;\n\t"
		"add.cc.u32  %0, %0, l3;\n\t addc.cc.u32 %1, %1, l4;\n\t addc.cc.u32 %2, %2, l5;\n\t"
		"addc.cc.u32 %3, %3, l6;\n\t addc.cc.u32 %4, %4, l7;\n\t addc.u32    %5, 0,  0;\n\t"
		"add.cc.u32  %1, %1, h3;\n\t addc.cc.u32 %2, %2, h4;\n\t addc.cc.u32 %3, %3, h5;\n\t"
		"addc.cc.u32 %4, %4, h6;\n\t addc.u32    %5, %5, h7;\n\t"
		"}"
		: "+r"(s[5]), "+r"(s[6]), "+r"(s[7]), "+r"(s[8]), "+r"(s[9]), "=r"(s[10])
		: "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	asm(
		"{\n\t"
		".reg .u64 p4, p5, p6, p7;\n\t .reg .u32 l4, l5, l6, l7, h4, h5, h6, h7;\n\t"
		"mul.wide.u32 p4, %6, %5;\n\t mul.wide.u32 p5, %7, %5;\n\t"
		"mul.wide.u32 p6, %8, %5;\n\t mul.wide.u32 p7, %9, %5;\n\t"
		"mov.b64 {l4, h4}, p4;\n\t mov.b64 {l5, h5}, p5;\n\t mov.b64 {l6, h6}, p6;\n\t mov.b64 {l7, h7}, p7;\n\t"
		"add.cc.u32  %0, %0, l4;\n\t addc.cc.u32 %1, %1, l5;\n\t addc.cc.u32 %2, %2, l6;\n\t addc.cc.u32 %3, %3, l7;\n\t addc.u32 %4, 0, 0;\n\t"
		"add.cc.u32  %1, %1, h4;\n\t addc.cc.u32 %2, %2, h5;\n\t addc.cc.u32 %3, %3, h6;\n\t addc.u32    %4, %4, h7;\n\t"
		"}"
		: "+r"(s[7]), "+r"(s[8]), "+r"(s[9]), "+r"(s[10]), "=r"(s[11])
		: "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	asm(
		"{\n\t"
		".reg .u64 p5, p6, p7, q6, q7, r7;\n\t .reg .u32 l5, l6, l7, h5, h6, h7, m6, m7, g6, g7, n7, k7;\n\t"
		"mul.wide.u32 p5, %7, %6;\n\t mul.wide.u32 p6, %8, %6;\n\t mul.wide.u32 p7, %9, %6;\n\t"
		"mov.b64 {l5, h5}, p5;\n\t mov.b64 {l6, h6}, p6;\n\t mov.b64 {l7, h7}, p7;\n\t"
		"add.cc.u32 %0,%0,l5;\n\t addc.cc.u32 %1,%1,l6;\n\t addc.cc.u32 %2,%2,l7;\n\t addc.u32 %3,0,0;\n\t"
		"add.cc.u32 %1,%1,h5;\n\t addc.cc.u32 %2,%2,h6;\n\t addc.u32 %3,%3,h7;\n\t"
		"mul.wide.u32 q6, %8, %7;\n\t mul.wide.u32 q7, %9, %7;\n\t"
		"mov.b64 {m6, g6}, q6;\n\t mov.b64 {m7, g7}, q7;\n\t"
		"add.cc.u32 %2,%2,m6;\n\t addc.cc.u32 %3,%3,m7;\n\t addc.u32 %4,0,0;\n\t"
		"add.cc.u32 %3,%3,g6;\n\t addc.u32 %4,%4,g7;\n\t"
		"mul.wide.u32 r7, %9, %8;\n\t mov.b64 {n7, k7}, r7;\n\t"
		"add.cc.u32 %4,%4,n7;\n\t addc.u32 %5,k7,0;\n\t"
		"}"
		: "+r"(s[9]), "+r"(s[10]), "+r"(s[11]), "=r"(s[12]), "=r"(s[13]), "=r"(s[14])
		: "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	asm(
		"{\n\t"
		".reg .u64 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
		".reg .u32 d0h, d1l, d1h, d2l, d2h, d3l, d3h, d4l, d4h, d5l, d5h, d6l, d6h, d7l, d7h;\n\t"
		"add.cc.u32  %1,%1,%1;\n\t addc.cc.u32 %2,%2,%2;\n\t addc.cc.u32 %3,%3,%3;\n\t addc.cc.u32 %4,%4,%4;\n\t"
		"addc.cc.u32 %5,%5,%5;\n\t addc.cc.u32 %6,%6,%6;\n\t addc.cc.u32 %7,%7,%7;\n\t addc.cc.u32 %8,%8,%8;\n\t"
		"addc.cc.u32 %9,%9,%9;\n\t addc.cc.u32 %10,%10,%10;\n\t addc.cc.u32 %11,%11,%11;\n\t addc.cc.u32 %12,%12,%12;\n\t"
		"addc.cc.u32 %13,%13,%13;\n\t addc.cc.u32 %14,%14,%14;\n\t addc.u32 %15,0,0;\n\t"
		"mul.wide.u32 q0,%16,%16;\n\t mul.wide.u32 q1,%17,%17;\n\t mul.wide.u32 q2,%18,%18;\n\t mul.wide.u32 q3,%19,%19;\n\t"
		"mul.wide.u32 q4,%20,%20;\n\t mul.wide.u32 q5,%21,%21;\n\t mul.wide.u32 q6,%22,%22;\n\t mul.wide.u32 q7,%23,%23;\n\t"
		"mov.b64 {%0, d0h},q0;\n\t mov.b64 {d1l,d1h},q1;\n\t mov.b64 {d2l,d2h},q2;\n\t mov.b64 {d3l,d3h},q3;\n\t"
		"mov.b64 {d4l,d4h},q4;\n\t mov.b64 {d5l,d5h},q5;\n\t mov.b64 {d6l,d6h},q6;\n\t mov.b64 {d7l,d7h},q7;\n\t"
		"add.cc.u32 %1,%1,d0h;\n\t addc.cc.u32 %2,%2,d1l;\n\t addc.cc.u32 %3,%3,d1h;\n\t addc.cc.u32 %4,%4,d2l;\n\t"
		"addc.cc.u32 %5,%5,d2h;\n\t addc.cc.u32 %6,%6,d3l;\n\t addc.cc.u32 %7,%7,d3h;\n\t addc.cc.u32 %8,%8,d4l;\n\t"
		"addc.cc.u32 %9,%9,d4h;\n\t addc.cc.u32 %10,%10,d5l;\n\t addc.cc.u32 %11,%11,d5h;\n\t addc.cc.u32 %12,%12,d6l;\n\t"
		"addc.cc.u32 %13,%13,d6h;\n\t addc.cc.u32 %14,%14,d7l;\n\t addc.u32 %15,%15,d7h;\n\t"
		"}"
		: "=r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3]), "+r"(s[4]), "+r"(s[5]), "+r"(s[6]), "+r"(s[7]),
		  "+r"(s[8]), "+r"(s[9]), "+r"(s[10]), "+r"(s[11]), "+r"(s[12]), "+r"(s[13]), "+r"(s[14]), "=r"(s[15])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	wide_reduce_secp256k1(r, s);
}

// ---------------------------------------------------------------------------
// 2. Bernstein-Yang ctz-Safegcd Modular Inversion (Lane-0 SMEM + Local)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void fast_smad128(int64_t& lo, int64_t& hi, int64_t a, int64_t b) {
	asm("mad.lo.cc.s64 %0, %2, %3, %0;\n\tmadc.hi.s64 %1, %2, %3, %1;\n\t" : "+l"(lo), "+l"(hi) : "l"(a), "l"(b));
}

__device__ __forceinline__ void fast_sshr128_62(int64_t& lo, int64_t& hi) {
	lo = (int64_t)(((uint64_t)lo >> 62) | ((uint64_t)hi << 2));
	hi = hi >> 62;
}

__device__ __forceinline__ uint32_t fast_ctz64(uint64_t x) {
	uint32_t n;
	asm("{\n\t.reg .u64 tmp;\n\tbrev.b64 tmp, %1;\n\tclz.b64 %0, tmp;\n\t}" : "=r"(n) : "l"(x));
	return n;
}

__device__ __forceinline__ void modinv_safegcd_core(uint32_t out[8], const uint32_t in_raw[8], int64_t* s) {
	const uint64_t M62 = (1ULL << 62) - 1ULL;
	const int64_t P0 = 0x3FFFFFFEFFFFFC2FLL;
	const int64_t P4 = 0xFFLL;
	const uint64_t MM62 = 0xD838091DD2253531ULL & M62;

	uint32_t in_u32[8];
	copy256_u32(in_u32, in_raw);
	field_normalize_u32(in_u32);

	if ((in_u32[0] | in_u32[1] | in_u32[2] | in_u32[3] |
	     in_u32[4] | in_u32[5] | in_u32[6] | in_u32[7]) == 0u) {
#pragma unroll
		for (int i = 0; i < 8; i++) out[i] = 0u;
		return;
	}

	uint64_t in0 = ((uint64_t)in_u32[1] << 32) | in_u32[0];
	uint64_t in1 = ((uint64_t)in_u32[3] << 32) | in_u32[2];
	uint64_t in2 = ((uint64_t)in_u32[5] << 32) | in_u32[4];
	uint64_t in3 = ((uint64_t)in_u32[7] << 32) | in_u32[6];

	s[0] = P0; s[1] = (int64_t)M62; s[2] = (int64_t)M62; s[3] = (int64_t)M62; s[4] = P4;
	s[5] = (int64_t)(in0 & M62);
	s[6] = (int64_t)(((in0 >> 62) | (in1 << 2)) & M62);
	s[7] = (int64_t)(((in1 >> 60) | (in2 << 4)) & M62);
	s[8] = (int64_t)(((in2 >> 58) | (in3 << 6)) & M62);
	s[9] = (int64_t)(in3 >> 56);
#pragma unroll
	for (int i = 0; i < 5; i++) {
		s[10 + i] = 0;
		s[15 + i] = (i == 0) ? 1 : 0;
	}

	int64_t delta = 1;
	while ((s[5] | s[6] | s[7] | s[8] | s[9]) != 0) {
		uint64_t f0 = (uint64_t)s[0], g0 = (uint64_t)s[5];
		int64_t u = 1, v = 0, q = 0, r = 1;
		uint32_t rem = 62;
		while (true) {
			uint32_t zeros = fast_ctz64(g0 | (1ULL << rem));
			g0 >>= zeros; u <<= zeros; v <<= zeros;
			delta += (int64_t)zeros; rem -= zeros;
			if (rem == 0) break;

			bool swap = (delta > 0);
			uint64_t fs = swap ? g0 : f0, gs = swap ? (0ULL - f0) : g0;
			int64_t us = swap ? q : u, vs = swap ? r : v;
			int64_t qs = swap ? -u : q, rs = swap ? -v : r;
			delta = (swap ? -delta : delta) + 1;
			g0 = (gs + fs) >> 1; q = qs + us; r = rs + vs;
			f0 = fs; u = us << 1; v = vs << 1;
			rem--;
			if (rem == 0) break;
		}

		{
			int64_t cf_lo = 0, cf_hi = 0, cg_lo = 0, cg_hi = 0;
			fast_smad128(cf_lo, cf_hi, u, s[0]); fast_smad128(cf_lo, cf_hi, v, s[5]);
			fast_smad128(cg_lo, cg_hi, q, s[0]); fast_smad128(cg_lo, cg_hi, r, s[5]);
			fast_sshr128_62(cf_lo, cf_hi); fast_sshr128_62(cg_lo, cg_hi);
#pragma unroll 1
			for (int i = 1; i < 5; i++) {
				int64_t fi = s[i], gi = s[5 + i];
				fast_smad128(cf_lo, cf_hi, u, fi); fast_smad128(cf_lo, cf_hi, v, gi);
				s[i - 1] = (int64_t)((uint64_t)cf_lo & M62); fast_sshr128_62(cf_lo, cf_hi);
				fast_smad128(cg_lo, cg_hi, q, fi); fast_smad128(cg_lo, cg_hi, r, gi);
				s[5 + i - 1] = (int64_t)((uint64_t)cg_lo & M62); fast_sshr128_62(cg_lo, cg_hi);
			}
			s[4] = cf_lo; s[9] = cg_lo;
		}

		{
			int64_t sd = s[14] >> 63, se = s[19] >> 63;
			int64_t md = (u & sd) + (v & se);
			int64_t me = (q & sd) + (r & se);

			int64_t cd_lo = 0, cd_hi = 0, ce_lo = 0, ce_hi = 0;
			int64_t d0 = s[10], e0 = s[15];
			fast_smad128(cd_lo, cd_hi, u, d0); fast_smad128(cd_lo, cd_hi, v, e0); fast_smad128(cd_lo, cd_hi, md, P0);
			fast_smad128(ce_lo, ce_hi, q, d0); fast_smad128(ce_lo, ce_hi, r, e0); fast_smad128(ce_lo, ce_hi, me, P0);

			int64_t kd = (int64_t)(((uint64_t)cd_lo * MM62) & M62);
			int64_t ke = (int64_t)(((uint64_t)ce_lo * MM62) & M62);
			md += kd; me += ke;
			fast_smad128(cd_lo, cd_hi, kd, P0); fast_smad128(ce_lo, ce_hi, ke, P0);
			fast_sshr128_62(cd_lo, cd_hi); fast_sshr128_62(ce_lo, ce_hi);

#pragma unroll 1
			for (int i = 1; i < 5; i++) {
				int64_t di = s[10 + i], ei = s[15 + i];
				int64_t pi = (i == 4) ? P4 : (int64_t)M62;
				fast_smad128(cd_lo, cd_hi, u, di); fast_smad128(cd_lo, cd_hi, v, ei); fast_smad128(cd_lo, cd_hi, md, pi);
				s[10 + i - 1] = (int64_t)((uint64_t)cd_lo & M62); fast_sshr128_62(cd_lo, cd_hi);
				fast_smad128(ce_lo, ce_hi, q, di); fast_smad128(ce_lo, ce_hi, r, ei); fast_smad128(ce_lo, ce_hi, me, pi);
				s[15 + i - 1] = (int64_t)((uint64_t)ce_lo & M62); fast_sshr128_62(ce_lo, ce_hi);
			}
			s[14] = cd_lo; s[19] = ce_lo;
		}
	}

	for (int k = 0; k < 2; k++) {
		int64_t neg = s[14] >> 63;
		s[10] += neg & P0;
		s[11] += neg & (int64_t)M62;
		s[12] += neg & (int64_t)M62;
		s[13] += neg & (int64_t)M62;
		s[14] += neg & P4;
		for (int i = 0; i < 4; i++) { s[10 + i + 1] += s[10 + i] >> 62; s[10 + i] &= M62; }
	}

	uint64_t v0 = (uint64_t)s[10], v1 = (uint64_t)s[11], v2 = (uint64_t)s[12], v3 = (uint64_t)s[13], v4 = (uint64_t)s[14];
	uint64_t r0 = v0 | (v1 << 62);
	uint64_t r1 = (v1 >> 2) | (v2 << 60);
	uint64_t r2 = (v2 >> 4) | (v3 << 58);
	uint64_t r3 = (v3 >> 6) | (v4 << 56);
	uint32_t res[8] = {
		(uint32_t)r0, (uint32_t)(r0 >> 32),
		(uint32_t)r1, (uint32_t)(r1 >> 32),
		(uint32_t)r2, (uint32_t)(r2 >> 32),
		(uint32_t)r3, (uint32_t)(r3 >> 32)
	};
	field_normalize_u32(res);
	if (s[4] < 0) field_neg_u32(out, res);
	else copy256_u32(out, res);
}

__device__ __noinline__ FastU256 modinv_safegcd_smem_val(FastU256 in_raw, int64_t* warp_smem) {
	FastU256 out;
	modinv_safegcd_core(out.v, in_raw.v, warp_smem);
	return out;
}

__device__ __noinline__ void modinv_safegcd_local_u32(uint32_t out[8], const uint32_t in_raw[8]) {
	int64_t s[20];
	modinv_safegcd_core(out, in_raw, s);
}

// ---------------------------------------------------------------------------
// 3. Specialized Fixed-Length 33B SHA-256 + 32B RIPEMD-160 (PTX + 7R Early-Exit)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t fast_rotr32(uint32_t x, uint32_t n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint32_t fast_rotl32(uint32_t x, uint32_t n) { return __funnelshift_l(x, x, n); }
__device__ __forceinline__ uint32_t fast_lop3_ch(uint32_t x, uint32_t y, uint32_t z)   { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r; }
__device__ __forceinline__ uint32_t fast_lop3_maj(uint32_t x, uint32_t y, uint32_t z)  { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r; }
__device__ __forceinline__ uint32_t fast_lop3_xor3(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }

__device__ __forceinline__ uint32_t fast_sha_S0(uint32_t x) { return fast_lop3_xor3(fast_rotr32(x, 2), fast_rotr32(x, 13), fast_rotr32(x, 22)); }
__device__ __forceinline__ uint32_t fast_sha_S1(uint32_t x) { return fast_lop3_xor3(fast_rotr32(x, 6), fast_rotr32(x, 11), fast_rotr32(x, 25)); }
__device__ __forceinline__ uint32_t fast_sha_s0(uint32_t x) { return fast_lop3_xor3(fast_rotr32(x, 7), fast_rotr32(x, 18), x >> 3); }
__device__ __forceinline__ uint32_t fast_sha_s1(uint32_t x) { return fast_lop3_xor3(fast_rotr32(x, 17), fast_rotr32(x, 19), x >> 10); }

__device__ __forceinline__ uint32_t fast_rmd_f1(uint32_t x, uint32_t y, uint32_t z) { return fast_lop3_xor3(x, y, z); }
__device__ __forceinline__ uint32_t fast_rmd_f2(uint32_t x, uint32_t y, uint32_t z) { return fast_lop3_ch(x, y, z); }
__device__ __forceinline__ uint32_t fast_rmd_f3(uint32_t x, uint32_t y, uint32_t z) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x59;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r; }
__device__ __forceinline__ uint32_t fast_rmd_f4(uint32_t x, uint32_t y, uint32_t z) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r; }
__device__ __forceinline__ uint32_t fast_rmd_f5(uint32_t x, uint32_t y, uint32_t z) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x2D;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r; }
__device__ __forceinline__ uint32_t fast_imad_add_u32(uint32_t a, uint32_t b, uint32_t one) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b)); return r; }

#define FAST_SHA_STEP_K(a, b, c, d, e, f, g, h, k, w) do { \
	uint32_t t1 = (h) + (w) + (k) + fast_sha_S1(e) + fast_lop3_ch(e, f, g); \
	uint32_t t2 = fast_sha_S0(a) + fast_lop3_maj(a, b, c); \
	(d) += t1; \
	(h) = t1 + t2; \
} while(0)

#define FAST_SHA_STEP_K0(a, b, c, d, e, f, g, h, k) do { \
	uint32_t t1 = (h) + fast_sha_S1(e) + (k) + fast_lop3_ch(e, f, g); \
	uint32_t t2 = fast_sha_S0(a) + fast_lop3_maj(a, b, c); \
	(d) += t1; \
	(h) = t1 + t2; \
} while(0)

#define FAST_RMD_STEP_XK(a, b, c, d, e, fexpr, x, k, r) do { \
	(a) = fast_rotl32((a) + (x) + (k) + (fexpr), (r)) + (e); \
	(c) = fast_rotl32((c), 10); \
} while(0)

#define FAST_RMD_STEP_KONLY(a, b, c, d, e, fexpr, k, r) do { \
	(a) = fast_rotl32((a) + (fexpr) + (k), (r)) + (e); \
	(c) = fast_rotl32((c), 10); \
} while(0)

#define FAST_RMD_STEP_XONLY(a, b, c, d, e, fexpr, x, r) do { \
	(a) = fast_rotl32((a) + (x) + (fexpr), (r)) + (e); \
	(c) = fast_rotl32((c), 10); \
} while(0)

#define FAST_RMD_STEP_ZERO(a, b, c, d, e, fexpr, r) do { \
	(a) = fast_rotl32((a) + (fexpr), (r)) + (e); \
	(c) = fast_rotl32((c), 10); \
} while(0)

__device__ __forceinline__ bool check_comp_p2pkh_u32(const uint32_t px[8], uint32_t isOdd) {
	uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
	{
		uint32_t w0 = __byte_perm(px[7], 0x02u + isOdd, 0x4321);
		uint32_t w1 = __byte_perm(px[7], px[6], 0x0765);
		uint32_t w2 = __byte_perm(px[6], px[5], 0x0765);
		uint32_t w3 = __byte_perm(px[5], px[4], 0x0765);
		uint32_t w4 = __byte_perm(px[4], px[3], 0x0765);
		uint32_t w5 = __byte_perm(px[3], px[2], 0x0765);
		uint32_t w6 = __byte_perm(px[2], px[1], 0x0765);
		uint32_t w7 = __byte_perm(px[1], px[0], 0x0765);
		uint32_t w8 = __byte_perm(px[0], 0x80u, 0x0456);

		uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
		uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;

		{
			uint32_t t1 = w0 + 0xF377ED68u;
			d += t1;
			h = t1 + 0x08909AE5u;
		}
		{ uint32_t t1 = w1 + 0x90BB1E3Cu + fast_sha_S1(d) + fast_lop3_ch(d, e, f); c += t1; g = t1 + fast_sha_S0(h) + fast_lop3_maj(h, a, b); }
		{ uint32_t t1 = w2 + 0x50C6645Bu + fast_sha_S1(c) + fast_lop3_ch(c, d, e); b += t1; f = t1 + fast_sha_S0(g) + fast_lop3_maj(g, h, a); }
		{ uint32_t t1 = w3 + 0x3AC42E24u + fast_sha_S1(b) + fast_lop3_ch(b, c, d); a += t1; e = t1 + fast_sha_S0(f) + fast_lop3_maj(f, g, h); }
		FAST_SHA_STEP_K (e, f, g, h, a, b, c, d, 0x3956C25Bu, w4);
		FAST_SHA_STEP_K (d, e, f, g, h, a, b, c, 0x59F111F1u, w5);
		FAST_SHA_STEP_K (c, d, e, f, g, h, a, b, 0x923F82A4u, w6);
		FAST_SHA_STEP_K (b, c, d, e, f, g, h, a, 0xAB1C5ED5u, w7);
		FAST_SHA_STEP_K (a, b, c, d, e, f, g, h, 0xD807AA98u, w8);
		FAST_SHA_STEP_K0(h, a, b, c, d, e, f, g, 0x12835B01u);
		FAST_SHA_STEP_K0(g, h, a, b, c, d, e, f, 0x243185BEu);
		FAST_SHA_STEP_K0(f, g, h, a, b, c, d, e, 0x550C7DC3u);
		FAST_SHA_STEP_K0(e, f, g, h, a, b, c, d, 0x72BE5D74u);
		FAST_SHA_STEP_K0(d, e, f, g, h, a, b, c, 0x80DEB1FEu);
		FAST_SHA_STEP_K0(c, d, e, f, g, h, a, b, 0x9BDC06A7u);
		FAST_SHA_STEP_K0(b, c, d, e, f, g, h, a, 0xC19BF27Cu);

		uint32_t w9, w10, w11, w12, w13, w14, w15;
		w0  = w0 + fast_sha_s0(w1);                                FAST_SHA_STEP_K(a, b, c, d, e, f, g, h, 0xE49B69C1u, w0);
		w1  = w1 + fast_sha_s0(w2) + 0x00A50000u;                  FAST_SHA_STEP_K(h, a, b, c, d, e, f, g, 0xEFBE4786u, w1);
		w2  = w2 + fast_sha_s0(w3) + fast_sha_s1(w0);              FAST_SHA_STEP_K(g, h, a, b, c, d, e, f, 0x0FC19DC6u, w2);
		w3  = w3 + fast_sha_s0(w4) + fast_sha_s1(w1);              FAST_SHA_STEP_K(f, g, h, a, b, c, d, e, 0x240CA1CCu, w3);
		w4  = w4 + fast_sha_s0(w5) + fast_sha_s1(w2);              FAST_SHA_STEP_K(e, f, g, h, a, b, c, d, 0x2DE92C6Fu, w4);
		w5  = w5 + fast_sha_s0(w6) + fast_sha_s1(w3);              FAST_SHA_STEP_K(d, e, f, g, h, a, b, c, 0x4A7484AAu, w5);
		w6  = w6 + fast_sha_s0(w7) + fast_sha_s1(w4) + 0x00000108u;FAST_SHA_STEP_K(c, d, e, f, g, h, a, b, 0x5CB0A9DCu, w6);
		w7  = w7 + fast_sha_s0(w8) + w0 + fast_sha_s1(w5);         FAST_SHA_STEP_K(b, c, d, e, f, g, h, a, 0x76F988DAu, w7);
		w8  = w8 + w1 + fast_sha_s1(w6);                           FAST_SHA_STEP_K(a, b, c, d, e, f, g, h, 0x983E5152u, w8);
		w9  = w2 + fast_sha_s1(w7);                                FAST_SHA_STEP_K(h, a, b, c, d, e, f, g, 0xA831C66Du, w9);
		w10 = w3 + fast_sha_s1(w8);                                FAST_SHA_STEP_K(g, h, a, b, c, d, e, f, 0xB00327C8u, w10);
		w11 = w4 + fast_sha_s1(w9);                                FAST_SHA_STEP_K(f, g, h, a, b, c, d, e, 0xBF597FC7u, w11);
		w12 = w5 + fast_sha_s1(w10);                               FAST_SHA_STEP_K(e, f, g, h, a, b, c, d, 0xC6E00BF3u, w12);
		w13 = w6 + fast_sha_s1(w11);                               FAST_SHA_STEP_K(d, e, f, g, h, a, b, c, 0xD5A79147u, w13);
		w14 = w7 + fast_sha_s1(w12) + 0x10420023u;                 FAST_SHA_STEP_K(c, d, e, f, g, h, a, b, 0x06CA6351u, w14);
		w15 = fast_sha_s0(w0) + w8 + fast_sha_s1(w13) + 0x00000108u; FAST_SHA_STEP_K(b, c, d, e, f, g, h, a, 0x14292967u, w15);

#define FAST_SHA_BLK_U(k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15) \
		w0  += fast_sha_s1(w14) + w9  + fast_sha_s0(w1);  FAST_SHA_STEP_K(a, b, c, d, e, f, g, h, k0,  w0); \
		w1  += fast_sha_s1(w15) + w10 + fast_sha_s0(w2);  FAST_SHA_STEP_K(h, a, b, c, d, e, f, g, k1,  w1); \
		w2  += fast_sha_s1(w0)  + w11 + fast_sha_s0(w3);  FAST_SHA_STEP_K(g, h, a, b, c, d, e, f, k2,  w2); \
		w3  += fast_sha_s1(w1)  + w12 + fast_sha_s0(w4);  FAST_SHA_STEP_K(f, g, h, a, b, c, d, e, k3,  w3); \
		w4  += fast_sha_s1(w2)  + w13 + fast_sha_s0(w5);  FAST_SHA_STEP_K(e, f, g, h, a, b, c, d, k4,  w4); \
		w5  += fast_sha_s1(w3)  + w14 + fast_sha_s0(w6);  FAST_SHA_STEP_K(d, e, f, g, h, a, b, c, k5,  w5); \
		w6  += fast_sha_s1(w4)  + w15 + fast_sha_s0(w7);  FAST_SHA_STEP_K(c, d, e, f, g, h, a, b, k6,  w6); \
		w7  += fast_sha_s1(w5)  + w0  + fast_sha_s0(w8);  FAST_SHA_STEP_K(b, c, d, e, f, g, h, a, k7,  w7); \
		w8  += fast_sha_s1(w6)  + w1  + fast_sha_s0(w9);  FAST_SHA_STEP_K(a, b, c, d, e, f, g, h, k8,  w8); \
		w9  += fast_sha_s1(w7)  + w2  + fast_sha_s0(w10); FAST_SHA_STEP_K(h, a, b, c, d, e, f, g, k9,  w9); \
		w10 += fast_sha_s1(w8)  + w3  + fast_sha_s0(w11); FAST_SHA_STEP_K(g, h, a, b, c, d, e, f, k10, w10); \
		w11 += fast_sha_s1(w9)  + w4  + fast_sha_s0(w12); FAST_SHA_STEP_K(f, g, h, a, b, c, d, e, k11, w11); \
		w12 += fast_sha_s1(w10) + w5  + fast_sha_s0(w13); FAST_SHA_STEP_K(e, f, g, h, a, b, c, d, k12, w12); \
		w13 += fast_sha_s1(w11) + w6  + fast_sha_s0(w14); FAST_SHA_STEP_K(d, e, f, g, h, a, b, c, k13, w13); \
		w14 += fast_sha_s1(w12) + w7  + fast_sha_s0(w15); FAST_SHA_STEP_K(c, d, e, f, g, h, a, b, k14, w14); \
		w15 += fast_sha_s1(w13) + w8  + fast_sha_s0(w0);  FAST_SHA_STEP_K(b, c, d, e, f, g, h, a, k15, w15);

		FAST_SHA_BLK_U(0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
		               0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u);
		FAST_SHA_BLK_U(0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
		               0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u);
#undef FAST_SHA_BLK_U

		x0 = __byte_perm(0x6a09e667u + a, 0, 0x0123);
		x1 = __byte_perm(0xbb67ae85u + b, 0, 0x0123);
		x2 = __byte_perm(0x3c6ef372u + c, 0, 0x0123);
		x3 = __byte_perm(0xa54ff53au + d, 0, 0x0123);
		x4 = __byte_perm(0x510e527fu + e, 0, 0x0123);
		x5 = __byte_perm(0x9b05688cu + f, 0, 0x0123);
		x6 = __byte_perm(0x1f83d9abu + g, 0, 0x0123);
		x7 = __byte_perm(0x5be0cd19u + h, 0, 0x0123);
	}

	uint32_t a1 = 0x67452301u, b1 = 0xEFCDAB89u, c1 = 0x98BADCFEu, d1 = 0x10325476u, e1 = 0xC3D2E1F0u;
	uint32_t a2 = 0x67452301u, b2 = 0xEFCDAB89u, c2 = 0x98BADCFEu, d2 = 0x10325476u, e2 = 0xC3D2E1F0u;

	a1 = fast_rotl32(0xCE8A4602u + x0, 11) + e1; c1 = 0xEB73FA62u;
	a2 = fast_rotl32(0xC81A035Du + x5, 8) + e2;  c2 = 0xEB73FA62u;
	e1 = fast_rotl32(e1 + x1 + (a1 ^ 0x04BE51EBu), 14) + d1; b1 = 0x36AE27BFu;
	e2 = fast_rotl32(0x14756ED6u + (a2 ^ 0xFFCDAF9Du), 9) + d2; b2 = 0x36AE27BFu;
	FAST_RMD_STEP_XONLY(d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), x2, 15);
	d2 = fast_rotl32(0x60D4E05Cu + x7 + fast_rmd_f5(e2,a2,b2), 9) + c2; a2 = fast_rotl32(a2, 10);
	FAST_RMD_STEP_XONLY(c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), x3, 12);
	c2 = fast_rotl32(0x3C168648u + x0 + fast_rmd_f5(d2,e2,a2), 11) + b2; e2 = fast_rotl32(e2, 10);
	FAST_RMD_STEP_XONLY(b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), x4, 5);
	b2 = fast_rotl32(0x8750B3A5u + fast_rmd_f5(c2,d2,e2), 13) + a2; d2 = fast_rotl32(d2, 10);
	FAST_RMD_STEP_XONLY(a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), x5, 8);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), x2, 0x50A28BE6u, 15);
	FAST_RMD_STEP_XONLY(e1,a1,b1,c1,d1, fast_rmd_f1(a1,b1,c1), x6, 7);    FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f5(a2,b2,c2), 0x50A28BE6u, 15);
	FAST_RMD_STEP_XONLY(d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), x7, 9);    FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f5(e2,a2,b2), x4, 0x50A28BE6u, 5);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), 0x80u, 11);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f5(d2,e2,a2), 0x50A28BE6u, 7);
	FAST_RMD_STEP_ZERO (b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), 13);       FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f5(c2,d2,e2), x6, 0x50A28BE6u, 7);
	FAST_RMD_STEP_ZERO (a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), 14);       FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), 0x50A28BE6u, 8);
	FAST_RMD_STEP_ZERO (e1,a1,b1,c1,d1, fast_rmd_f1(a1,b1,c1), 15);       FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f5(a2,b2,c2), 0x50A28C66u, 11);
	FAST_RMD_STEP_ZERO (d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), 6);        FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f5(e2,a2,b2), x1, 0x50A28BE6u, 14);
	FAST_RMD_STEP_ZERO (c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), 7);        FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f5(d2,e2,a2), 0x50A28BE6u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), 0x100u, 9);FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f5(c2,d2,e2), x3, 0x50A28BE6u, 12);
	FAST_RMD_STEP_ZERO (a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), 8);        FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), 0x50A28BE6u, 6);

	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), x7, 0x5A827999u, 7); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), x6, 0x5C4DD124u, 9);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), x4, 0x5A827999u, 6); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), 0x5C4DD124u, 13);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), 0x5A827999u, 8);     FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), x3, 0x5C4DD124u, 15);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), x1, 0x5A827999u, 13);FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), x7, 0x5C4DD124u, 7);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), 0x5A827999u, 11);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), x0, 0x5C4DD124u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), x6, 0x5A827999u, 9); FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), 0x5C4DD124u, 8);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), 0x5A827999u, 7);     FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), x5, 0x5C4DD124u, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), x3, 0x5A827999u, 15);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), 0x5C4DD124u, 11);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), 0x5A827999u, 7);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), 0x5C4DD224u, 7);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), x0, 0x5A827999u, 12);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), 0x5C4DD124u, 7);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), 0x5A827999u, 15);    FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), 0x5C4DD1A4u, 12);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), x5, 0x5A827999u, 9); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), 0x5C4DD124u, 7);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), x2, 0x5A827999u, 11);FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), x4, 0x5C4DD124u, 6);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), 0x5A827A99u, 7);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), 0x5C4DD124u, 15);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), 0x5A827999u, 13);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), x1, 0x5C4DD124u, 13);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), 0x5A827A19u, 12);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), x2, 0x5C4DD124u, 11);

	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), x3, 0x6ED9EBA1u, 11);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 9);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), 0x6ED9EBA1u, 13);    FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x5, 0x6D703EF3u, 7);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), 0x6ED9ECA1u, 6);     FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), x1, 0x6D703EF3u, 15);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), x4, 0x6ED9EBA1u, 7); FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), x3, 0x6D703EF3u, 11);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), 0x6ED9EBA1u, 14);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), x7, 0x6D703EF3u, 8);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), 0x6ED9EBA1u, 9);     FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703FF3u, 6);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), 0x6ED9EC21u, 13);    FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x6, 0x6D703EF3u, 6);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), x1, 0x6ED9EBA1u, 15);FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), 0x6D703EF3u, 14);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), x2, 0x6ED9EBA1u, 14);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), 0x6D703EF3u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), x7, 0x6ED9EBA1u, 8); FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), 0x6D703F73u, 13);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), x0, 0x6ED9EBA1u, 13);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 5);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), x6, 0x6ED9EBA1u, 6); FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x2, 0x6D703EF3u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), 0x6ED9EBA1u, 5);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), 0x6D703EF3u, 13);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), 0x6ED9EBA1u, 12);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), x0, 0x6D703EF3u, 13);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), x5, 0x6ED9EBA1u, 7); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), x4, 0x6D703EF3u, 7);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), 0x6ED9EBA1u, 5);     FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 5);

	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x1, 0x8F1BBCDCu, 11);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D7769u, 15);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 12);    FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), x6, 0x7A6D76E9u, 5);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), 0x8F1BBCDCu, 14);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), x4, 0x7A6D76E9u, 8);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), 0x8F1BBCDCu, 15);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x1, 0x7A6D76E9u, 11);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x0, 0x8F1BBCDCu, 14);FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), x3, 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), 0x8F1BBD5Cu, 15);    FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 9);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), 0x7A6D76E9u, 6);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), x4, 0x8F1BBCDCu, 8); FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), x0, 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), 0x8F1BBCDCu, 9);     FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x5, 0x7A6D76E9u, 6);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x3, 0x8F1BBCDCu, 14);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), 0x7A6D76E9u, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x7, 0x8F1BBCDCu, 5); FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), x2, 0x7A6D76E9u, 12);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 6);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), 0x7A6D76E9u, 9);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), 0x8F1BBDDCu, 8);     FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), 0x7A6D76E9u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), x5, 0x8F1BBCDCu, 6); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x7, 0x7A6D76E9u, 5);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x6, 0x8F1BBCDCu, 5); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), 0x7A6D76E9u, 15);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x2, 0x8F1BBCDCu, 12);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D77E9u, 8);

	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), x4, 0xA953FD4Eu, 9); FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 8);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), x0, 0xA953FD4Eu, 15);FAST_RMD_STEP_ZERO (a2,b2,c2,d2,e2, fast_rmd_f1(b2,c2,d2), 5);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f5(a1,b1,c1), x5, 0xA953FD4Eu, 5); FAST_RMD_STEP_ZERO (e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), 12);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), 0xA953FD4Eu, 11);    FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x4, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), x7, 0xA953FD4Eu, 6); FAST_RMD_STEP_XONLY(c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), x1, 12);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), 0xA953FD4Eu, 8);     FAST_RMD_STEP_XONLY(b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), x5, 5);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), x2, 0xA953FD4Eu, 13);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f1(b2,c2,d2), 0x80u, 14);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f5(a1,b1,c1), 0xA953FD4Eu, 12);    FAST_RMD_STEP_XONLY(e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), x7, 6);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), 0xA953FE4Eu, 5);     FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x6, 8);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), x1, 0xA953FD4Eu, 12);FAST_RMD_STEP_XONLY(c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), x2, 13);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), x3, 0xA953FD4Eu, 13);FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 6);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), 0xA953FDCEu, 14);
	a2 = fast_rotl32(a2 + 0x100u + fast_rmd_f1(b2, c2, d2), 5) + e2;
	e1 = fast_rotl32(e1 + fast_rmd_f5(a1, b1, c1) + 0xA953FD4Eu, 11) + d1;

	// Exact 7-round early-exit: Left stops after step 76, Right stops after step 75
	if ((fast_rotl32(e1, 10) + fast_rotl32(a2, 10)) != c_FastTargetH2Adj) {
		return false;
	}
	b1 = fast_rotl32(b1, 10);
	c2 = fast_rotl32(c2, 10);

	FAST_RMD_STEP_XONLY(e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), x0, 15);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), x6, 0xA953FD4Eu, 8);
	FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x3, 13);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), 0xA953FD4Eu, 5);
	FAST_RMD_STEP_ZERO (c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), 11);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), 0xA953FD4Eu, 6);
	FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 11);

	uint32_t h0 = 0xEFCDAB89u + c1 + d2;
	uint32_t h1 = 0x98BADCFEu + d1 + e2;
	uint32_t h3 = 0xC3D2E1F0u + a1 + b2;
	uint32_t h4 = 0x67452301u + b1 + c2;
	return (h0 == c_FastTargetH160[0]) && (h1 == c_FastTargetH160[1]) &&
	       (h3 == c_FastTargetH160[3]) && (h4 == c_FastTargetH160[4]);
}

__device__ __noinline__ bool check_comp_p2pkh_cold_val(FastU256 px, uint32_t isOdd) {
	return check_comp_p2pkh_u32(px.v, isOdd);
}

__device__ __forceinline__ bool check_comp_p2pkh_imad_u32(const uint32_t px[8], uint32_t isOdd, uint32_t one) {
	uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
	{
		uint32_t w0 = __byte_perm(px[7], 0x02u + isOdd, 0x4321);
		uint32_t w1 = __byte_perm(px[7], px[6], 0x0765);
		uint32_t w2 = __byte_perm(px[6], px[5], 0x0765);
		uint32_t w3 = __byte_perm(px[5], px[4], 0x0765);
		uint32_t w4 = __byte_perm(px[4], px[3], 0x0765);
		uint32_t w5 = __byte_perm(px[3], px[2], 0x0765);
		uint32_t w6 = __byte_perm(px[2], px[1], 0x0765);
		uint32_t w7 = __byte_perm(px[1], px[0], 0x0765);
		uint32_t w8 = __byte_perm(px[0], 0x80u, 0x0456);

		uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
		uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;

		auto sha_step_k = [&](uint32_t aa, uint32_t bb, uint32_t cc, uint32_t& dd,
			uint32_t ee, uint32_t ff, uint32_t gg, uint32_t& hh, uint32_t k, uint32_t w) {
			uint32_t hwk = fast_imad_add_u32(fast_imad_add_u32(hh, k, one), w, one);
			uint32_t sc  = fast_imad_add_u32(fast_sha_S1(ee), fast_lop3_ch(ee, ff, gg), one);
			uint32_t t1  = fast_imad_add_u32(hwk, sc, one);
			uint32_t t2  = fast_imad_add_u32(fast_sha_S0(aa), fast_lop3_maj(aa, bb, cc), one);
			dd = fast_imad_add_u32(dd, t1, one);
			hh = fast_imad_add_u32(t1, t2, one);
		};
		auto sha_step_k0 = [&](uint32_t aa, uint32_t bb, uint32_t cc, uint32_t& dd,
			uint32_t ee, uint32_t ff, uint32_t gg, uint32_t& hh, uint32_t k) {
			uint32_t hk = fast_imad_add_u32(hh, k, one);
			uint32_t sc = fast_imad_add_u32(fast_sha_S1(ee), fast_lop3_ch(ee, ff, gg), one);
			uint32_t t1 = fast_imad_add_u32(hk, sc, one);
			uint32_t t2 = fast_imad_add_u32(fast_sha_S0(aa), fast_lop3_maj(aa, bb, cc), one);
			dd = fast_imad_add_u32(dd, t1, one);
			hh = fast_imad_add_u32(t1, t2, one);
		};
		auto sha_w3 = [&](uint32_t wv, uint32_t s1, uint32_t wk, uint32_t s0) {
			return fast_imad_add_u32(fast_imad_add_u32(wv, wk, one), fast_imad_add_u32(s1, s0, one), one);
		};

		{ uint32_t t1 = w0 + 0xF377ED68u; d += t1; h = t1 + 0x08909AE5u; }
		{
			uint32_t sc1 = fast_imad_add_u32(fast_sha_S1(d), fast_lop3_ch(d, e, f), one);
			uint32_t t1  = fast_imad_add_u32(fast_imad_add_u32(w1, 0x90BB1E3Cu, one), sc1, one);
			uint32_t t2  = fast_imad_add_u32(fast_sha_S0(h), fast_lop3_maj(h, a, b), one);
			c = fast_imad_add_u32(c, t1, one);
			g = fast_imad_add_u32(t1, t2, one);
		}
		{
			uint32_t sc2 = fast_imad_add_u32(fast_sha_S1(c), fast_lop3_ch(c, d, e), one);
			uint32_t t1  = fast_imad_add_u32(fast_imad_add_u32(w2, 0x50C6645Bu, one), sc2, one);
			uint32_t t2  = fast_imad_add_u32(fast_sha_S0(g), fast_lop3_maj(g, h, a), one);
			b = fast_imad_add_u32(b, t1, one);
			f = fast_imad_add_u32(t1, t2, one);
		}
		{
			uint32_t sc3 = fast_imad_add_u32(fast_sha_S1(b), fast_lop3_ch(b, c, d), one);
			uint32_t t1  = fast_imad_add_u32(fast_imad_add_u32(w3, 0x3AC42E24u, one), sc3, one);
			uint32_t t2  = fast_imad_add_u32(fast_sha_S0(f), fast_lop3_maj(f, g, h), one);
			a = fast_imad_add_u32(a, t1, one);
			e = fast_imad_add_u32(t1, t2, one);
		}

		sha_step_k (e, f, g, h, a, b, c, d, 0x3956C25Bu, w4);
		sha_step_k (d, e, f, g, h, a, b, c, 0x59F111F1u, w5);
		sha_step_k (c, d, e, f, g, h, a, b, 0x923F82A4u, w6);
		sha_step_k (b, c, d, e, f, g, h, a, 0xAB1C5ED5u, w7);
		sha_step_k (a, b, c, d, e, f, g, h, 0xD807AA98u, w8);
		sha_step_k0(h, a, b, c, d, e, f, g, 0x12835B01u);
		sha_step_k0(g, h, a, b, c, d, e, f, 0x243185BEu);
		sha_step_k0(f, g, h, a, b, c, d, e, 0x550C7DC3u);
		sha_step_k0(e, f, g, h, a, b, c, d, 0x72BE5D74u);
		sha_step_k0(d, e, f, g, h, a, b, c, 0x80DEB1FEu);
		sha_step_k0(c, d, e, f, g, h, a, b, 0x9BDC06A7u);
		sha_step_k0(b, c, d, e, f, g, h, a, 0xC19BF27Cu);

		uint32_t w9, w10, w11, w12, w13, w14, w15;
		w0  = fast_imad_add_u32(w0, fast_sha_s0(w1), one);                                                        sha_step_k(a, b, c, d, e, f, g, h, 0xE49B69C1u, w0);
		w1  = fast_imad_add_u32(fast_imad_add_u32(w1, 0x00A50000u, one), fast_sha_s0(w2), one);                 sha_step_k(h, a, b, c, d, e, f, g, 0xEFBE4786u, w1);
		w2  = fast_imad_add_u32(w2, fast_imad_add_u32(fast_sha_s0(w3), fast_sha_s1(w0), one), one);              sha_step_k(g, h, a, b, c, d, e, f, 0x0FC19DC6u, w2);
		w3  = fast_imad_add_u32(w3, fast_imad_add_u32(fast_sha_s0(w4), fast_sha_s1(w1), one), one);              sha_step_k(f, g, h, a, b, c, d, e, 0x240CA1CCu, w3);
		w4  = fast_imad_add_u32(w4, fast_imad_add_u32(fast_sha_s0(w5), fast_sha_s1(w2), one), one);              sha_step_k(e, f, g, h, a, b, c, d, 0x2DE92C6Fu, w4);
		w5  = fast_imad_add_u32(w5, fast_imad_add_u32(fast_sha_s0(w6), fast_sha_s1(w3), one), one);              sha_step_k(d, e, f, g, h, a, b, c, 0x4A7484AAu, w5);
		w6  = fast_imad_add_u32(fast_imad_add_u32(w6, 0x00000108u, one), fast_imad_add_u32(fast_sha_s0(w7), fast_sha_s1(w4), one), one); sha_step_k(c, d, e, f, g, h, a, b, 0x5CB0A9DCu, w6);
		w7  = sha_w3(w7, fast_sha_s1(w5), w0, fast_sha_s0(w8));                                                  sha_step_k(b, c, d, e, f, g, h, a, 0x76F988DAu, w7);
		w8  = fast_imad_add_u32(fast_imad_add_u32(w8, w1, one), fast_sha_s1(w6), one);                          sha_step_k(a, b, c, d, e, f, g, h, 0x983E5152u, w8);
		w9  = fast_imad_add_u32(w2, fast_sha_s1(w7), one);                                                       sha_step_k(h, a, b, c, d, e, f, g, 0xA831C66Du, w9);
		w10 = fast_imad_add_u32(w3, fast_sha_s1(w8), one);                                                       sha_step_k(g, h, a, b, c, d, e, f, 0xB00327C8u, w10);
		w11 = fast_imad_add_u32(w4, fast_sha_s1(w9), one);                                                       sha_step_k(f, g, h, a, b, c, d, e, 0xBF597FC7u, w11);
		w12 = fast_imad_add_u32(w5, fast_sha_s1(w10), one);                                                      sha_step_k(e, f, g, h, a, b, c, d, 0xC6E00BF3u, w12);
		w13 = fast_imad_add_u32(w6, fast_sha_s1(w11), one);                                                      sha_step_k(d, e, f, g, h, a, b, c, 0xD5A79147u, w13);
		w14 = fast_imad_add_u32(fast_imad_add_u32(w7, 0x10420023u, one), fast_sha_s1(w12), one);                 sha_step_k(c, d, e, f, g, h, a, b, 0x06CA6351u, w14);
		w15 = sha_w3(w8, fast_sha_s1(w13), 0x00000108u, fast_sha_s0(w0));                                        sha_step_k(b, c, d, e, f, g, h, a, 0x14292967u, w15);

#define FAST_SHA_IMAD_BLK(k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15) \
		w0  = sha_w3(w0,  fast_sha_s1(w14), w9,  fast_sha_s0(w1));  sha_step_k(a, b, c, d, e, f, g, h, k0,  w0); \
		w1  = sha_w3(w1,  fast_sha_s1(w15), w10, fast_sha_s0(w2));  sha_step_k(h, a, b, c, d, e, f, g, k1,  w1); \
		w2  = sha_w3(w2,  fast_sha_s1(w0),  w11, fast_sha_s0(w3));  sha_step_k(g, h, a, b, c, d, e, f, k2,  w2); \
		w3  = sha_w3(w3,  fast_sha_s1(w1),  w12, fast_sha_s0(w4));  sha_step_k(f, g, h, a, b, c, d, e, k3,  w3); \
		w4  = sha_w3(w4,  fast_sha_s1(w2),  w13, fast_sha_s0(w5));  sha_step_k(e, f, g, h, a, b, c, d, k4,  w4); \
		w5  = sha_w3(w5,  fast_sha_s1(w3),  w14, fast_sha_s0(w6));  sha_step_k(d, e, f, g, h, a, b, c, k5,  w5); \
		w6  = sha_w3(w6,  fast_sha_s1(w4),  w15, fast_sha_s0(w7));  sha_step_k(c, d, e, f, g, h, a, b, k6,  w6); \
		w7  = sha_w3(w7,  fast_sha_s1(w5),  w0,  fast_sha_s0(w8));  sha_step_k(b, c, d, e, f, g, h, a, k7,  w7); \
		w8  = sha_w3(w8,  fast_sha_s1(w6),  w1,  fast_sha_s0(w9));  sha_step_k(a, b, c, d, e, f, g, h, k8,  w8); \
		w9  = sha_w3(w9,  fast_sha_s1(w7),  w2,  fast_sha_s0(w10)); sha_step_k(h, a, b, c, d, e, f, g, k9,  w9); \
		w10 = sha_w3(w10, fast_sha_s1(w8),  w3,  fast_sha_s0(w11)); sha_step_k(g, h, a, b, c, d, e, f, k10, w10); \
		w11 = sha_w3(w11, fast_sha_s1(w9),  w4,  fast_sha_s0(w12)); sha_step_k(f, g, h, a, b, c, d, e, k11, w11); \
		w12 = sha_w3(w12, fast_sha_s1(w10), w5,  fast_sha_s0(w13)); sha_step_k(e, f, g, h, a, b, c, d, k12, w12); \
		w13 = sha_w3(w13, fast_sha_s1(w11), w6,  fast_sha_s0(w14)); sha_step_k(d, e, f, g, h, a, b, c, k13, w13); \
		w14 = sha_w3(w14, fast_sha_s1(w12), w7,  fast_sha_s0(w15)); sha_step_k(c, d, e, f, g, h, a, b, k14, w14); \
		w15 = sha_w3(w15, fast_sha_s1(w13), w8,  fast_sha_s0(w0));  sha_step_k(b, c, d, e, f, g, h, a, k15, w15);

		FAST_SHA_IMAD_BLK(0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
		                  0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u);
		FAST_SHA_IMAD_BLK(0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
		                  0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u);
#undef FAST_SHA_IMAD_BLK

		x0 = __byte_perm(fast_imad_add_u32(0x6a09e667u, a, one), 0, 0x0123);
		x1 = __byte_perm(fast_imad_add_u32(0xbb67ae85u, b, one), 0, 0x0123);
		x2 = __byte_perm(fast_imad_add_u32(0x3c6ef372u, c, one), 0, 0x0123);
		x3 = __byte_perm(fast_imad_add_u32(0xa54ff53au, d, one), 0, 0x0123);
		x4 = __byte_perm(fast_imad_add_u32(0x510e527fu, e, one), 0, 0x0123);
		x5 = __byte_perm(fast_imad_add_u32(0x9b05688cu, f, one), 0, 0x0123);
		x6 = __byte_perm(fast_imad_add_u32(0x1f83d9abu, g, one), 0, 0x0123);
		x7 = __byte_perm(fast_imad_add_u32(0x5be0cd19u, h, one), 0, 0x0123);
	}

	uint32_t a1 = 0x67452301u, b1 = 0xEFCDAB89u, c1 = 0x98BADCFEu, d1 = 0x10325476u, e1 = 0xC3D2E1F0u;
	uint32_t a2 = 0x67452301u, b2 = 0xEFCDAB89u, c2 = 0x98BADCFEu, d2 = 0x10325476u, e2 = 0xC3D2E1F0u;

	a1 = fast_rotl32(0xCE8A4602u + x0, 11) + e1; c1 = 0xEB73FA62u;
	a2 = fast_rotl32(0xC81A035Du + x5, 8) + e2;  c2 = 0xEB73FA62u;
	e1 = fast_rotl32(e1 + x1 + (a1 ^ 0x04BE51EBu), 14) + d1; b1 = 0x36AE27BFu;
	e2 = fast_rotl32(0x14756ED6u + (a2 ^ 0xFFCDAF9Du), 9) + d2; b2 = 0x36AE27BFu;
	FAST_RMD_STEP_XONLY(d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), x2, 15);
	d2 = fast_rotl32(0x60D4E05Cu + x7 + fast_rmd_f5(e2,a2,b2), 9) + c2; a2 = fast_rotl32(a2, 10);
	FAST_RMD_STEP_XONLY(c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), x3, 12);
	c2 = fast_rotl32(0x3C168648u + x0 + fast_rmd_f5(d2,e2,a2), 11) + b2; e2 = fast_rotl32(e2, 10);
	FAST_RMD_STEP_XONLY(b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), x4, 5);
	b2 = fast_rotl32(0x8750B3A5u + fast_rmd_f5(c2,d2,e2), 13) + a2; d2 = fast_rotl32(d2, 10);
	FAST_RMD_STEP_XONLY(a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), x5, 8);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), x2, 0x50A28BE6u, 15);
	FAST_RMD_STEP_XONLY(e1,a1,b1,c1,d1, fast_rmd_f1(a1,b1,c1), x6, 7);    FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f5(a2,b2,c2), 0x50A28BE6u, 15);
	FAST_RMD_STEP_XONLY(d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), x7, 9);    FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f5(e2,a2,b2), x4, 0x50A28BE6u, 5);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), 0x80u, 11);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f5(d2,e2,a2), 0x50A28BE6u, 7);
	FAST_RMD_STEP_ZERO (b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), 13);       FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f5(c2,d2,e2), x6, 0x50A28BE6u, 7);
	FAST_RMD_STEP_ZERO (a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), 14);       FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), 0x50A28BE6u, 8);
	FAST_RMD_STEP_ZERO (e1,a1,b1,c1,d1, fast_rmd_f1(a1,b1,c1), 15);       FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f5(a2,b2,c2), 0x50A28C66u, 11);
	FAST_RMD_STEP_ZERO (d1,e1,a1,b1,c1, fast_rmd_f1(e1,a1,b1), 6);        FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f5(e2,a2,b2), x1, 0x50A28BE6u, 14);
	FAST_RMD_STEP_ZERO (c1,d1,e1,a1,b1, fast_rmd_f1(d1,e1,a1), 7);        FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f5(d2,e2,a2), 0x50A28BE6u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f1(c1,d1,e1), 0x100u, 9);FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f5(c2,d2,e2), x3, 0x50A28BE6u, 12);
	FAST_RMD_STEP_ZERO (a1,b1,c1,d1,e1, fast_rmd_f1(b1,c1,d1), 8);        FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f5(b2,c2,d2), 0x50A28BE6u, 6);

	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), x7, 0x5A827999u, 7); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), x6, 0x5C4DD124u, 9);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), x4, 0x5A827999u, 6); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), 0x5C4DD124u, 13);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), 0x5A827999u, 8);     FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), x3, 0x5C4DD124u, 15);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), x1, 0x5A827999u, 13);FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), x7, 0x5C4DD124u, 7);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), 0x5A827999u, 11);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), x0, 0x5C4DD124u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), x6, 0x5A827999u, 9); FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), 0x5C4DD124u, 8);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), 0x5A827999u, 7);     FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), x5, 0x5C4DD124u, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), x3, 0x5A827999u, 15);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), 0x5C4DD124u, 11);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), 0x5A827999u, 7);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), 0x5C4DD224u, 7);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), x0, 0x5A827999u, 12);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), 0x5C4DD124u, 7);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), 0x5A827999u, 15);    FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), 0x5C4DD1A4u, 12);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f2(e1,a1,b1), x5, 0x5A827999u, 9); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f4(e2,a2,b2), 0x5C4DD124u, 7);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f2(d1,e1,a1), x2, 0x5A827999u, 11);FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f4(d2,e2,a2), x4, 0x5C4DD124u, 6);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f2(c1,d1,e1), 0x5A827A99u, 7);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f4(c2,d2,e2), 0x5C4DD124u, 15);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f2(b1,c1,d1), 0x5A827999u, 13);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f4(b2,c2,d2), x1, 0x5C4DD124u, 13);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f2(a1,b1,c1), 0x5A827A19u, 12);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f4(a2,b2,c2), x2, 0x5C4DD124u, 11);

	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), x3, 0x6ED9EBA1u, 11);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 9);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), 0x6ED9EBA1u, 13);    FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x5, 0x6D703EF3u, 7);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), 0x6ED9ECA1u, 6);     FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), x1, 0x6D703EF3u, 15);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), x4, 0x6ED9EBA1u, 7); FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), x3, 0x6D703EF3u, 11);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), 0x6ED9EBA1u, 14);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), x7, 0x6D703EF3u, 8);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), 0x6ED9EBA1u, 9);     FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703FF3u, 6);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), 0x6ED9EC21u, 13);    FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x6, 0x6D703EF3u, 6);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), x1, 0x6ED9EBA1u, 15);FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), 0x6D703EF3u, 14);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), x2, 0x6ED9EBA1u, 14);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), 0x6D703EF3u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), x7, 0x6ED9EBA1u, 8); FAST_RMD_STEP_KONLY(e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), 0x6D703F73u, 13);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), x0, 0x6ED9EBA1u, 13);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 5);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f3(d1,e1,a1), x6, 0x6ED9EBA1u, 6); FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f3(d2,e2,a2), x2, 0x6D703EF3u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f3(c1,d1,e1), 0x6ED9EBA1u, 5);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f3(c2,d2,e2), 0x6D703EF3u, 13);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f3(b1,c1,d1), 0x6ED9EBA1u, 12);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f3(b2,c2,d2), x0, 0x6D703EF3u, 13);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f3(a1,b1,c1), x5, 0x6ED9EBA1u, 7); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f3(a2,b2,c2), x4, 0x6D703EF3u, 7);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f3(e1,a1,b1), 0x6ED9EBA1u, 5);     FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f3(e2,a2,b2), 0x6D703EF3u, 5);

	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x1, 0x8F1BBCDCu, 11);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D7769u, 15);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 12);    FAST_RMD_STEP_XK   (b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), x6, 0x7A6D76E9u, 5);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), 0x8F1BBCDCu, 14);    FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), x4, 0x7A6D76E9u, 8);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), 0x8F1BBCDCu, 15);    FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x1, 0x7A6D76E9u, 11);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x0, 0x8F1BBCDCu, 14);FAST_RMD_STEP_XK   (d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), x3, 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), 0x8F1BBD5Cu, 15);    FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 9);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), 0x7A6D76E9u, 6);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), x4, 0x8F1BBCDCu, 8); FAST_RMD_STEP_XK   (a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), x0, 0x7A6D76E9u, 14);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), 0x8F1BBCDCu, 9);     FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x5, 0x7A6D76E9u, 6);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x3, 0x8F1BBCDCu, 14);FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), 0x7A6D76E9u, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x7, 0x8F1BBCDCu, 5); FAST_RMD_STEP_XK   (c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), x2, 0x7A6D76E9u, 12);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f4(c1,d1,e1), 0x8F1BBCDCu, 6);     FAST_RMD_STEP_KONLY(b2,c2,d2,e2,a2, fast_rmd_f2(c2,d2,e2), 0x7A6D76E9u, 9);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f4(b1,c1,d1), 0x8F1BBDDCu, 8);     FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f2(b2,c2,d2), 0x7A6D76E9u, 12);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f4(a1,b1,c1), x5, 0x8F1BBCDCu, 6); FAST_RMD_STEP_XK   (e2,a2,b2,c2,d2, fast_rmd_f2(a2,b2,c2), x7, 0x7A6D76E9u, 5);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f4(e1,a1,b1), x6, 0x8F1BBCDCu, 5); FAST_RMD_STEP_KONLY(d2,e2,a2,b2,c2, fast_rmd_f2(e2,a2,b2), 0x7A6D76E9u, 15);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f4(d1,e1,a1), x2, 0x8F1BBCDCu, 12);FAST_RMD_STEP_KONLY(c2,d2,e2,a2,b2, fast_rmd_f2(d2,e2,a2), 0x7A6D77E9u, 8);

	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), x4, 0xA953FD4Eu, 9); FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 8);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), x0, 0xA953FD4Eu, 15);FAST_RMD_STEP_ZERO (a2,b2,c2,d2,e2, fast_rmd_f1(b2,c2,d2), 5);
	FAST_RMD_STEP_XK   (e1,a1,b1,c1,d1, fast_rmd_f5(a1,b1,c1), x5, 0xA953FD4Eu, 5); FAST_RMD_STEP_ZERO (e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), 12);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), 0xA953FD4Eu, 11);    FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x4, 9);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), x7, 0xA953FD4Eu, 6); FAST_RMD_STEP_XONLY(c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), x1, 12);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), 0xA953FD4Eu, 8);     FAST_RMD_STEP_XONLY(b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), x5, 5);
	FAST_RMD_STEP_XK   (a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), x2, 0xA953FD4Eu, 13);FAST_RMD_STEP_KONLY(a2,b2,c2,d2,e2, fast_rmd_f1(b2,c2,d2), 0x80u, 14);
	FAST_RMD_STEP_KONLY(e1,a1,b1,c1,d1, fast_rmd_f5(a1,b1,c1), 0xA953FD4Eu, 12);    FAST_RMD_STEP_XONLY(e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), x7, 6);
	FAST_RMD_STEP_KONLY(d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), 0xA953FE4Eu, 5);     FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x6, 8);
	FAST_RMD_STEP_XK   (c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), x1, 0xA953FD4Eu, 12);FAST_RMD_STEP_XONLY(c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), x2, 13);
	FAST_RMD_STEP_XK   (b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), x3, 0xA953FD4Eu, 13);FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 6);
	FAST_RMD_STEP_KONLY(a1,b1,c1,d1,e1, fast_rmd_f5(b1,c1,d1), 0xA953FDCEu, 14);
	a2 = fast_rotl32(a2 + 0x100u + fast_rmd_f1(b2, c2, d2), 5) + e2;
	e1 = fast_rotl32(e1 + fast_rmd_f5(a1, b1, c1) + 0xA953FD4Eu, 11) + d1;

	// Exact 7-round early-exit: Left stops after step 76, Right stops after step 75
	if ((fast_rotl32(e1, 10) + fast_rotl32(a2, 10)) != c_FastTargetH2Adj) {
		return false;
	}
	b1 = fast_rotl32(b1, 10);
	c2 = fast_rotl32(c2, 10);

	FAST_RMD_STEP_XONLY(e2,a2,b2,c2,d2, fast_rmd_f1(a2,b2,c2), x0, 15);
	FAST_RMD_STEP_XK   (d1,e1,a1,b1,c1, fast_rmd_f5(e1,a1,b1), x6, 0xA953FD4Eu, 8);
	FAST_RMD_STEP_XONLY(d2,e2,a2,b2,c2, fast_rmd_f1(e2,a2,b2), x3, 13);
	FAST_RMD_STEP_KONLY(c1,d1,e1,a1,b1, fast_rmd_f5(d1,e1,a1), 0xA953FD4Eu, 5);
	FAST_RMD_STEP_ZERO (c2,d2,e2,a2,b2, fast_rmd_f1(d2,e2,a2), 11);
	FAST_RMD_STEP_KONLY(b1,c1,d1,e1,a1, fast_rmd_f5(c1,d1,e1), 0xA953FD4Eu, 6);
	FAST_RMD_STEP_ZERO (b2,c2,d2,e2,a2, fast_rmd_f1(c2,d2,e2), 11);

	uint32_t h0 = 0xEFCDAB89u + c1 + d2;
	uint32_t h1 = 0x98BADCFEu + d1 + e2;
	uint32_t h3 = 0xC3D2E1F0u + a1 + b2;
	uint32_t h4 = 0x67452301u + b1 + c2;
	return (h0 == c_FastTargetH160[0]) && (h1 == c_FastTargetH160[1]) &&
	       (h3 == c_FastTargetH160[3]) && (h4 == c_FastTargetH160[4]);
}

// ---------------------------------------------------------------------------
// 4. Match Recording & Warp-Cooperative Batch Inversion
// ---------------------------------------------------------------------------

__device__ __forceinline__ void record_fast_match(
	FastMatchBuffer* __restrict__ d_MatchBuf,
	uint32_t tid,
	uint32_t waveOffset,
	uint32_t localIdx)
{
	uint32_t slot = atomicAdd((uint32_t*)&d_MatchBuf->count, 1u);
	if (slot < FAST_MAX_MATCHES) {
		d_MatchBuf->items[slot].tid = tid;
		d_MatchBuf->items[slot].waveOffset = waveOffset;
		d_MatchBuf->items[slot].localIdx = localIdx;
		d_MatchBuf->items[slot].pad = 0u;
	}
	__threadfence_system();
}

__device__ __forceinline__ FastU256 shfl_up_val(FastU256 src, int delta) {
	FastU256 dst;
#pragma unroll
	for (int i = 0; i < 8; i++) dst.v[i] = __shfl_up_sync(0xFFFFFFFFu, src.v[i], delta);
	return dst;
}

__device__ __forceinline__ FastU256 shfl_down_val(FastU256 src, int delta) {
	FastU256 dst;
#pragma unroll
	for (int i = 0; i < 8; i++) dst.v[i] = __shfl_down_sync(0xFFFFFFFFu, src.v[i], delta);
	return dst;
}

__device__ __forceinline__ FastU256 shfl_idx_val(FastU256 src, int srcLane) {
	FastU256 dst;
#pragma unroll
	for (int i = 0; i < 8; i++) dst.v[i] = __shfl_sync(0xFFFFFFFFu, src.v[i], srcLane);
	return dst;
}

__device__ __forceinline__ void warp_batch_invert_u32(uint32_t inv_out[8], const uint32_t val[8], int64_t* warp_smem) {
	const int lane = threadIdx.x & 31;
	FastU256 L, R;
#pragma unroll
	for (int i = 0; i < 8; i++) {
		L.v[i] = val[i];
		R.v[i] = val[i];
	}

#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		FastU256 tu = shfl_up_val(L, d);
		if (lane >= d) L = field_mul_noinline_val(L, tu);
		FastU256 td = shfl_down_val(R, d);
		if (lane + d < 32) R = field_mul_noinline_val(R, td);
	}

	FastU256 winv = {};
	if (lane == 31) {
		winv = modinv_safegcd_smem_val(L, warp_smem);
	}
	winv = shfl_idx_val(winv, 31);

	FastU256 L_prev = shfl_up_val(L, 1);
	FastU256 R_next = shfl_down_val(R, 1);

	FastU256 res;
	if (lane == 0)       res = field_mul_noinline_val(winv, R_next);
	else if (lane == 31) res = field_mul_noinline_val(winv, L_prev);
	else                 res = field_mul_noinline_val(field_mul_noinline_val(L_prev, R_next), winv);
	copy256_u32(inv_out, res.v);
}

__device__ __noinline__ FastPt advance_anchor_cold_val(FastPt p, FastU256 inv_acc) {
	FastPt out;
	uint32_t dy[8], lam[8], lam2[8], nx[8], ny[8], S[8];
	field_add_u32(S, p.x.v, c_FastWaveGx);
	field_sub_u32(dy, c_FastWaveGy, p.y.v);
	field_mul_u32(lam, dy, inv_acc.v);
	field_sqr_u32(lam2, lam);
	field_sub_u32(nx, lam2, S);
	field_normalize_u32(nx);
	field_sub_u32(ny, c_FastWaveGx, nx);
	field_mul_u32(ny, ny, lam);
	field_sub_u32(ny, ny, c_FastWaveGy);
	field_normalize_u32(ny);
	copy256_u32(out.x.v, nx);
	copy256_u32(out.y.v, ny);
	return out;
}

// ---------------------------------------------------------------------------
// 5. GPU-Side Starting-Point Initialization Kernel (Jacobian Double-and-Add)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ec_jac_double_u32(
	uint32_t rx[8], uint32_t ry[8], uint32_t rz[8],
	const uint32_t x1[8], const uint32_t y1[8], const uint32_t z1[8])
{
	if (field_is_zero_u32(z1) || field_is_zero_u32(y1)) {
#pragma unroll
		for (int i = 0; i < 8; i++) { rx[i] = 0u; ry[i] = (i == 0) ? 1u : 0u; rz[i] = 0u; }
		return;
	}
	uint32_t A[8], B[8], C[8], S[8], M[8], t[8], nx[8], ny[8], nz[8];
	field_sqr_u32(A, x1);
	field_sqr_u32(B, y1);
	field_sqr_u32(C, B);

	field_mul_u32(t, x1, B);
	field_add_u32(S, t, t);
	field_add_u32(S, S, S);       // S = 4 * X1 * Y1^2

	field_add_u32(M, A, A);
	field_add_u32(M, M, A);       // M = 3 * X1^2

	field_sqr_u32(t, M);
	field_sub_u32(nx, t, S);
	field_sub_u32(nx, nx, S);     // X3 = M^2 - 2*S

	field_add_u32(C, C, C);
	field_add_u32(C, C, C);
	field_add_u32(C, C, C);       // C8 = 8 * Y1^4

	field_sub_u32(t, S, nx);
	field_mul_u32(ny, M, t);
	field_sub_u32(ny, ny, C);     // Y3 = M*(S - X3) - 8*C

	field_mul_u32(nz, y1, z1);
	field_add_u32(nz, nz, nz);    // Z3 = 2 * Y1 * Z1

	copy256_u32(rx, nx);
	copy256_u32(ry, ny);
	copy256_u32(rz, nz);
}

__device__ __forceinline__ void ec_jac_add_affine_u32(
	uint32_t rx[8], uint32_t ry[8], uint32_t rz[8],
	const uint32_t x1[8], const uint32_t y1[8], const uint32_t z1[8],
	const uint32_t x2[8], const uint32_t y2[8])
{
	if (field_is_zero_u32(z1)) {
		copy256_u32(rx, x2);
		copy256_u32(ry, y2);
#pragma unroll
		for (int i = 0; i < 8; i++) rz[i] = (i == 0) ? 1u : 0u;
		return;
	}
	uint32_t z1z1[8], u2[8], s2[8], h[8], r[8], hh[8], hhh[8], v[8], t[8];
	field_sqr_u32(z1z1, z1);
	field_mul_u32(u2, x2, z1z1);
	field_mul_u32(t, z1, z1z1);
	field_mul_u32(s2, y2, t);
	field_sub_u32(h, u2, x1);
	field_sub_u32(r, s2, y1);

	if (field_is_zero_u32(h)) {
		if (field_is_zero_u32(r)) {
			ec_jac_double_u32(rx, ry, rz, x1, y1, z1);
		} else {
#pragma unroll
			for (int i = 0; i < 8; i++) { rx[i] = 0u; ry[i] = (i == 0) ? 1u : 0u; rz[i] = 0u; }
		}
		return;
	}

	field_sqr_u32(hh, h);
	field_mul_u32(hhh, h, hh);
	field_mul_u32(v, x1, hh);

	uint32_t nx[8], ny[8], nz[8];
	field_sqr_u32(t, r);
	field_sub_u32(nx, t, hhh);
	field_sub_u32(nx, nx, v);
	field_sub_u32(nx, nx, v);     // X3 = R^2 - H^3 - 2*V

	field_sub_u32(t, v, nx);
	field_mul_u32(ny, r, t);
	field_mul_u32(t, y1, hhh);
	field_sub_u32(ny, ny, t);     // Y3 = R*(V - X3) - Y1*H^3

	field_mul_u32(nz, z1, h);

	copy256_u32(rx, nx);
	copy256_u32(ry, ny);
	copy256_u32(rz, nz);
}

__global__ void init_p2pkh_starting_points_kernel(
	uint32_t* __restrict__ d_Px,
	uint32_t* __restrict__ d_Py,
	uint32_t nbThread,
	uint32_t bx0, uint32_t bx1, uint32_t bx2, uint32_t bx3,
	uint32_t bx4, uint32_t bx5, uint32_t bx6, uint32_t bx7,
	uint32_t by0, uint32_t by1, uint32_t by2, uint32_t by3,
	uint32_t by4, uint32_t by5, uint32_t by6, uint32_t by7,
	uint32_t baseIsInf)
{
	extern __shared__ int64_t smem_init_gcd[];
	const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	const int warpId = (int)(threadIdx.x >> 5);
	int64_t* warp_smem = &smem_init_gcd[warpId * 20];
	const bool active = (tid < nbThread);

	uint32_t x[8], y[8], z[8];
	if (baseIsInf || !active) {
#pragma unroll
		for (int i = 0; i < 8; i++) { x[i] = 0u; y[i] = (i == 0) ? 1u : 0u; z[i] = 0u; }
	} else {
		x[0] = bx0; x[1] = bx1; x[2] = bx2; x[3] = bx3;
		x[4] = bx4; x[5] = bx5; x[6] = bx6; x[7] = bx7;
		y[0] = by0; y[1] = by1; y[2] = by2; y[3] = by3;
		y[4] = by4; y[5] = by5; y[6] = by6; y[7] = by7;
#pragma unroll
		for (int i = 0; i < 8; i++) z[i] = (i == 0) ? 1u : 0u;
	}

	uint32_t k = active ? tid : 0u;
	for (int b = 0; b < FAST_POW2_BITS && k != 0u; b++, k >>= 1) {
		if (k & 1u) {
			uint32_t gx[8], gy[8];
#pragma unroll
			for (int i = 0; i < 8; i++) {
				gx[i] = c_FastPow2Gx[b][i];
				gy[i] = c_FastPow2Gy[b][i];
			}
			ec_jac_add_affine_u32(x, y, z, x, y, z, gx, gy);
		}
	}

	// All 32 warp lanes participate uniformly in warp_batch_invert_u32
	bool zIsZero = (!active) || field_is_zero_u32(z);
	uint32_t zSafe[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		zSafe[i] = zIsZero ? ((i == 0) ? 1u : 0u) : z[i];
	}
	uint32_t invZ[8];
	warp_batch_invert_u32(invZ, zSafe, warp_smem);
	if (!active) return;

	uint32_t ax[8], ay[8];
	if (zIsZero) {
#pragma unroll
		for (int i = 0; i < 8; i++) { ax[i] = 0u; ay[i] = 0u; }
	} else {
		uint32_t invZ2[8], invZ3[8];
		field_sqr_u32(invZ2, invZ);
		field_mul_u32(invZ3, invZ2, invZ);
		field_mul_u32(ax, x, invZ2);
		field_mul_u32(ay, y, invZ3);
		field_normalize_u32(ax);
		field_normalize_u32(ay);
	}

#pragma unroll
	for (int i = 0; i < 8; i++) {
		d_Px[i * nbThread + tid] = ax[i];
		d_Py[i * nbThread + tid] = ay[i];
	}
}

// ---------------------------------------------------------------------------
// 6. High-Throughput Zero-Branch Fast Kernel (Warp-Cooperative L2-SoA)
// ---------------------------------------------------------------------------

template<int MAX_THREADS, int MIN_BLOCKS>
__global__ __launch_bounds__(MAX_THREADS, MIN_BLOCKS)
void compute_p2pkh_single_fast_kernel(
	uint32_t* __restrict__ d_Px,
	uint32_t* __restrict__ d_Py,
	uint4* __restrict__ d_Prefix,
	uint32_t nbThread,
	uint32_t waveOffsetBase,
	uint32_t numWaves,
	uint32_t imadOne,
	FastMatchBuffer* __restrict__ d_MatchBuf)
{
	extern __shared__ int64_t smem_gcd[];

	const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	const int warpId = (int)(threadIdx.x >> 5);
	int64_t* warp_smem = &smem_gcd[warpId * 20];

	uint32_t sx[8], sy[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		sx[i] = d_Px[i * nbThread + tid];
		sy[i] = d_Py[i * nbThread + tid];
	}

	for (uint32_t w = 0; w < numWaves; w++) {
		// Center point check (k_center = start + (w*nbThread + tid)*FAST_G + FAST_H)
		{
			FastU256 px_c;
			copy256_u32(px_c.v, sx);
			field_normalize_fast_u32(px_c.v);
			uint32_t odd_c = (sy[0] ^ field_ge_p_u32(sy)) & 1u;
			if (check_comp_p2pkh_cold_val(px_c, odd_c)) {
				record_fast_match(d_MatchBuf, tid, waveOffsetBase + w, (uint32_t)FAST_H);
			}
		}

		// Forward prefix-product pass:
		// index 0 carries d_0 = WaveGx - sx so final inv_acc is directly (WaveGx - sx)^(-1)
		uint32_t acc[8], dx[8];
		field_sub_canon_u32(acc, c_FastWaveGx, sx);
		fast_store_prefix_v4(&d_Prefix[(0 * 2 + 0) * nbThread + tid], make_uint4(acc[0], acc[1], acc[2], acc[3]));
		fast_store_prefix_v4(&d_Prefix[(0 * 2 + 1) * nbThread + tid], make_uint4(acc[4], acc[5], acc[6], acc[7]));

#pragma unroll 1
		for (int j = 0; j < FAST_H - 1; j++) {
			uint32_t gxj[8];
			load_const_u256(gxj, c_FastGx[j]);
			field_sub_canon_u32(dx, gxj, sx);
			field_mul_u32(acc, acc, dx);
			fast_store_prefix_v4(&d_Prefix[((j + 1) * 2 + 0) * nbThread + tid], make_uint4(acc[0], acc[1], acc[2], acc[3]));
			fast_store_prefix_v4(&d_Prefix[((j + 1) * 2 + 1) * nbThread + tid], make_uint4(acc[4], acc[5], acc[6], acc[7]));
		}
		{
			uint32_t gxj[8];
			load_const_u256(gxj, c_FastGx[FAST_H - 1]);
			field_sub_canon_u32(dx, gxj, sx);
			field_mul_u32(acc, acc, dx);
		}

		// Single warp-cooperative ModInv per 32 * (FAST_H + 1) denominators
		uint32_t inv_acc[8];
		warp_batch_invert_u32(inv_acc, acc, warp_smem);

		// Backward pass: unwind j = FAST_H - 1 .. 0 and evaluate P +/- (j+1)G via single Hash160 site
#pragma unroll 1
		for (int j = FAST_H - 1; j >= 0; j--) {
			uint4 v_lo = fast_load_prefix_v4(&d_Prefix[(j * 2 + 0) * nbThread + tid]);
			uint4 v_hi = fast_load_prefix_v4(&d_Prefix[(j * 2 + 1) * nbThread + tid]);
			uint32_t c_prev[8] = { v_lo.x, v_lo.y, v_lo.z, v_lo.w, v_hi.x, v_hi.y, v_hi.z, v_hi.w };
			uint32_t gxj[8], gyj[8];
			load_const_u256(gxj, c_FastGx[j]);
			load_const_u256(gyj, c_FastGy[j]);

			uint32_t inv_j[8], S[8], dAcc[4], inv_next[8];
			uint32_t sAcc = absdiff128_ptx_u32(dAcc, &inv_acc[0], &inv_acc[4]);
			field_mul_cached_b_u32(inv_j, c_prev, inv_acc, dAcc, sAcc);
			field_sub_canon_u32(dx, gxj, sx);
			field_mul_cached_b_u32(inv_next, dx, inv_acc, dAcc, sAcc);
			copy256_u32(inv_acc, inv_next);

			field_add_canon_lazy_u32(S, sx, gxj);
			field_normalize_fast_u32(S);

			uint32_t dInv[4];
			uint32_t sInv = absdiff128_ptx_u32(dInv, &inv_j[0], &inv_j[4]);

#pragma unroll 1
			for (int sign = 0; sign < 2; sign++) {
				uint32_t dy[8], lam[8], lam2[8], px_out[8], t_y[8];
				if (sign == 0) {
					field_sub_canon_u32(dy, gyj, sy);
				} else {
					field_add_canon_lazy_u32(dy, sy, gyj);
				}
				field_mul_cached_b_u32(lam, dy, inv_j, dInv, sInv);
				field_sqr_u32(lam2, lam);
				field_sub_canon_u32(px_out, lam2, S);
				field_normalize_fast_u32(px_out);
				if (sign == 0) {
					field_sub_canon_u32(t_y, gxj, px_out);
				} else {
					field_sub_canon_u32(t_y, px_out, gxj);
				}
				field_mul_u32(t_y, t_y, lam);
				uint32_t isOdd = (sign == 0)
					? field_sub_parity_u32(t_y, gyj)
					: field_add_parity_u32(t_y, gyj);
				if (check_comp_p2pkh_imad_u32(px_out, isOdd, imadOne)) {
					uint32_t localIdx = (sign == 0) ? (uint32_t)(FAST_H + j + 1) : (uint32_t)(FAST_H - j - 1);
					record_fast_match(d_MatchBuf, tid, waveOffsetBase + w, localIdx);
				}
			}
		}

		// Advance center anchor point: (sx, sy) += (c_FastWaveGx, c_FastWaveGy)
		FastPt p_cur;
		FastU256 inv_cur;
		copy256_u32(p_cur.x.v, sx);
		copy256_u32(p_cur.y.v, sy);
		copy256_u32(inv_cur.v, inv_acc);
		p_cur = advance_anchor_cold_val(p_cur, inv_cur);
		copy256_u32(sx, p_cur.x.v);
		copy256_u32(sy, p_cur.y.v);
	}

#pragma unroll
	for (int i = 0; i < 8; i++) {
		d_Px[i * nbThread + tid] = sx[i];
		d_Py[i * nbThread + tid] = sy[i];
	}
}

// ---------------------------------------------------------------------------
// 7. Exact Guarded Fallback Kernel (Near-Zero & Near-Order Safety)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ec_affine_add_guarded_u32(
	uint32_t rx[8], uint32_t ry[8], bool& rInf,
	const uint32_t px[8], const uint32_t py[8], bool pInf,
	const uint32_t qx[8], const uint32_t qy[8])
{
	if (pInf) {
		copy256_u32(rx, qx);
		copy256_u32(ry, qy);
		rInf = false;
		return;
	}

	uint32_t dx[8];
	field_sub_u32(dx, qx, px);
	if (field_is_zero_u32(dx)) {
		uint32_t ysum[8];
		field_add_u32(ysum, py, qy);
		if (field_is_zero_u32(ysum) || field_is_zero_u32(py)) {
#pragma unroll
			for (int i = 0; i < 8; i++) { rx[i] = 0u; ry[i] = 0u; }
			rInf = true;
			return;
		}
		// P == Q -> exact EC point doubling
		uint32_t x2[8], num[8], den[8], inv[8], lam[8], lam2[8], S[8], nx[8], ny[8];
		field_sqr_u32(x2, px);
		field_add_u32(num, x2, x2);
		field_add_u32(num, num, x2);
		field_add_u32(den, py, py);
		modinv_safegcd_local_u32(inv, den);
		field_mul_u32(lam, num, inv);
		field_sqr_u32(lam2, lam);
		field_add_u32(S, px, px);
		field_sub_u32(nx, lam2, S);
		field_normalize_u32(nx);
		field_sub_u32(ny, px, nx);
		field_mul_u32(ny, ny, lam);
		field_sub_u32(ny, ny, py);
		field_normalize_u32(ny);
		copy256_u32(rx, nx);
		copy256_u32(ry, ny);
		rInf = false;
		return;
	}

	uint32_t inv[8], dy[8], lam[8], lam2[8], S[8], nx[8], ny[8];
	modinv_safegcd_local_u32(inv, dx);
	field_sub_u32(dy, qy, py);
	field_mul_u32(lam, dy, inv);
	field_sqr_u32(lam2, lam);
	field_add_u32(S, px, qx);
	field_sub_u32(nx, lam2, S);
	field_normalize_u32(nx);
	field_sub_u32(ny, qx, nx);
	field_mul_u32(ny, ny, lam);
	field_sub_u32(ny, ny, qy);
	field_normalize_u32(ny);
	copy256_u32(rx, nx);
	copy256_u32(ry, ny);
	rInf = false;
}

__global__ void compute_p2pkh_single_guarded_kernel(
	uint32_t* __restrict__ d_Px,
	uint32_t* __restrict__ d_Py,
	uint32_t nbThread,
	uint32_t waveOffsetBase,
	uint32_t numWaves,
	FastMatchBuffer* __restrict__ d_MatchBuf)
{
	const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= nbThread) return;

	uint32_t sx[8], sy[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		sx[i] = d_Px[i * nbThread + tid];
		sy[i] = d_Py[i * nbThread + tid];
	}
	bool pInf = field_is_zero_u32(sx) && field_is_zero_u32(sy);

	for (uint32_t w = 0; w < numWaves; w++) {
		if (!pInf) {
			uint32_t px_c[8];
			copy256_u32(px_c, sx);
			field_normalize_u32(px_c);
			uint32_t odd_c = (sy[0] ^ field_ge_p_u32(sy)) & 1u;
			if (check_comp_p2pkh_u32(px_c, odd_c)) {
				record_fast_match(d_MatchBuf, tid, waveOffsetBase + w, (uint32_t)FAST_H);
			}
		}

		for (int j = 0; j < FAST_H; j++) {
			uint32_t gx[8], gy[8], gy_neg[8], ox[8], oy[8];
			load_const_u256(gx, c_FastGx[j]);
			load_const_u256(gy, c_FastGy[j]);
			field_neg_u32(gy_neg, gy);

			bool oInf = false;
			ec_affine_add_guarded_u32(ox, oy, oInf, sx, sy, pInf, gx, gy);
			if (!oInf && check_comp_p2pkh_u32(ox, oy[0] & 1u)) {
				record_fast_match(d_MatchBuf, tid, waveOffsetBase + w, (uint32_t)(FAST_H + j + 1));
			}

			oInf = false;
			ec_affine_add_guarded_u32(ox, oy, oInf, sx, sy, pInf, gx, gy_neg);
			if (!oInf && check_comp_p2pkh_u32(ox, oy[0] & 1u)) {
				record_fast_match(d_MatchBuf, tid, waveOffsetBase + w, (uint32_t)(FAST_H - j - 1));
			}
		}

		uint32_t wx[8], wy[8], nx[8], ny[8];
#pragma unroll
		for (int i = 0; i < 8; i++) {
			wx[i] = c_FastWaveGx[i];
			wy[i] = c_FastWaveGy[i];
		}
		ec_affine_add_guarded_u32(nx, ny, pInf, sx, sy, pInf, wx, wy);
		copy256_u32(sx, nx);
		copy256_u32(sy, ny);
	}

	if (pInf) {
#pragma unroll
		for (int i = 0; i < 8; i++) { sx[i] = 0u; sy[i] = 0u; }
	}
#pragma unroll
	for (int i = 0; i < 8; i++) {
		d_Px[i * nbThread + tid] = sx[i];
		d_Py[i * nbThread + tid] = sy[i];
	}
}

#endif // GPUP2PKHFAST_CUH
