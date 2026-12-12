/*
 * This file is part of the VanitySearch distribution (https://github.com/JeanLucPons/VanitySearch).
 * Copyright (c) 2019 Jean Luc PONS.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * This program is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
*/

#include "GPUEngine.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <stdint.h>
#include "../hash/sha256.h"
#include "../hash/ripemd160.h"
#include "../Timer.h"

#include "GPUMath.h"
#include "GPUHash.h"
#include "GPUBase58.h"
#include "GPUCompute.h"
#include "GPUP2PKHFast.cuh"
#include <algorithm>
#include <cstring>

// ---------------------------------------------------------------------------------------
#define CudaSafeCall( err ) __cudaSafeCall( err, __FILE__, __LINE__ )

inline void __cudaSafeCall(cudaError err, const char* file, const int line)
{
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaSafeCall() failed at %s:%i : %s\n", file, line, cudaGetErrorString(err));
		exit(-1);
	}
	return;
}

// ---------------------------------------------------------------------------------------

// mode multiple addresses
__global__ void compute_keys_mode_ma(uint32_t mode, uint8_t* bloomLookUp, int BLOOM_BITS, uint8_t BLOOM_HASHES,
	uint64_t* keys, uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_MA(mode, keys + xPtr, keys + yPtr, bloomLookUp, BLOOM_BITS, BLOOM_HASHES, maxFound, found);

}

__global__ void compute_keys_comp_mode_ma(uint32_t mode, uint8_t* bloomLookUp, int BLOOM_BITS, uint8_t BLOOM_HASHES, uint64_t* keys,
	uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_MA(mode, keys + xPtr, keys + yPtr, bloomLookUp, BLOOM_BITS, BLOOM_HASHES, maxFound, found);

}

// mode single address
__global__ void compute_keys_mode_sa(uint32_t mode, uint32_t* hash160, uint64_t* keys, uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_SA(mode, keys + xPtr, keys + yPtr, hash160, maxFound, found);

}

__global__ void compute_keys_comp_mode_sa(uint32_t mode, uint32_t* hash160, uint64_t* keys, uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_SA(mode, keys + xPtr, keys + yPtr, hash160, maxFound, found);

}

// mode multiple x points
__global__ void compute_keys_comp_mode_mx(uint32_t mode, uint8_t* bloomLookUp, int BLOOM_BITS, uint8_t BLOOM_HASHES, uint64_t* keys,
	uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_MX(mode, keys + xPtr, keys + yPtr, bloomLookUp, BLOOM_BITS, BLOOM_HASHES, maxFound, found);

}

// mode single x point
__global__ void compute_keys_comp_mode_sx(uint32_t mode, uint32_t* xpoint, uint64_t* keys, uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_MODE_SX(mode, keys + xPtr, keys + yPtr, xpoint, maxFound, found);

}

// ---------------------------------------------------------------------------------------
// ethereum

__global__ void compute_keys_mode_eth_ma(uint8_t* bloomLookUp, int BLOOM_BITS, uint8_t BLOOM_HASHES, uint64_t* keys,
	uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_ETH_MODE_MA(keys + xPtr, keys + yPtr, bloomLookUp, BLOOM_BITS, BLOOM_HASHES, maxFound, found);

}

__global__ void compute_keys_mode_eth_sa(uint32_t* hash, uint64_t* keys, uint32_t maxFound, uint32_t* found)
{

	int xPtr = (blockIdx.x * blockDim.x) * 8;
	int yPtr = xPtr + 4 * blockDim.x;
	ComputeKeysSEARCH_ETH_MODE_SA(keys + xPtr, keys + yPtr, hash, maxFound, found);

}

// ---------------------------------------------------------------------------------------

using namespace std;

int _ConvertSMVer2Cores(int major, int minor)
{

	// Defines for GPU Architecture types (using the SM version to determine
	// the # of cores per SM
	typedef struct {
		int SM;  // 0xMm (hexidecimal notation), M = SM Major version,
		// and m = SM minor version
		int Cores;
	} sSMtoCores;

	sSMtoCores nGpuArchCoresPerSM[] = {
		{0x20, 32}, // Fermi Generation (SM 2.0) GF100 class
		{0x21, 48}, // Fermi Generation (SM 2.1) GF10x class
		{0x30, 192},
		{0x32, 192},
		{0x35, 192},
		{0x37, 192},
		{0x50, 128},
		{0x52, 128},
		{0x53, 128},
		{0x60,  64},
		{0x61, 128},
		{0x62, 128},
		{0x70,  64},
		{0x72,  64},
		{0x75,  64},
		{0x80,  64},
		{0x86, 128},
		{0x87, 128},
		{0x89, 128},
		{0x90, 128},
		{0xa0, 128},
		{0xc0, 128}, // Blackwell (SM 12.0: 0xC0)
		{0xc1, 128},
		{-1, -1}
	};

	int index = 0;

	while (nGpuArchCoresPerSM[index].SM != -1) {
		if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor)) {
			return nGpuArchCoresPerSM[index].Cores;
		}

		index++;
	}

	return 0;

}

// ----------------------------------------------------------------------------

GPUEngine::GPUEngine(Secp256K1* secp, int nbThreadGroup, int nbThreadPerGroup, int gpuId, uint32_t maxFound,
	int searchMode, int compMode, int coinType, int64_t BLOOM_SIZE, uint64_t BLOOM_BITS,
	uint8_t BLOOM_HASHES, const uint8_t* BLOOM_DATA, uint8_t* DATA, uint64_t TOTAL_COUNT, bool rKey)
{

	// Initialise CUDA
	this->nbThreadPerGroup = nbThreadPerGroup;
	this->nbThreadGroup = nbThreadGroup;
	this->gpuId = gpuId;
	this->smMajor = 0;
	this->fastP2PKH = false;
	this->searchMode = searchMode;
	this->compMode = compMode;
	this->coinType = coinType;
	this->rKey = rKey;

	inputHashORxpoint = NULL;
	inputHashORxpointPinned = NULL;
	inputBloomLookUp = NULL;
	inputBloomLookUpPinned = NULL;
	inputKey = NULL;
	inputKeyPinned = NULL;
	outputBuffer = NULL;
	outputBufferPinned = NULL;
	__2Gnx = NULL;
	__2Gny = NULL;
	_Gx = NULL;
	_Gy = NULL;
	d_FastPx = NULL;
	d_FastPy = NULL;
	d_FastPrefix = NULL;
	fastMatchHost[0] = fastMatchHost[1] = NULL;
	fastMatchDev[0] = fastMatchDev[1] = NULL;
	fastStream = NULL;
	fastEvents[0] = fastEvents[1] = NULL;

	this->BLOOM_SIZE = BLOOM_SIZE;
	this->BLOOM_BITS = BLOOM_BITS;
	this->BLOOM_HASHES = BLOOM_HASHES;
	this->DATA = DATA;
	this->TOTAL_COUNT = TOTAL_COUNT;

	initialised = false;

	int deviceCount = 0;
	CudaSafeCall(cudaGetDeviceCount(&deviceCount));

	// This function call returns 0 if there are no CUDA capable devices.
	if (deviceCount == 0) {
		printf("GPUEngine: There are no available device(s) that support CUDA\n");
		return;
	}

	CudaSafeCall(cudaSetDevice(gpuId));

	cudaDeviceProp deviceProp;
	CudaSafeCall(cudaGetDeviceProperties(&deviceProp, gpuId));

	if (nbThreadGroup < 0)
		nbThreadGroup = deviceProp.multiProcessorCount * 8;

	this->nbThreadGroup = nbThreadGroup;
	this->nbThread = nbThreadGroup * nbThreadPerGroup;
	this->maxFound = maxFound;
	this->outputSize = (maxFound * ITEM_SIZE_A + 4);
	if (this->searchMode == (int)SEARCH_MODE_MX)
		this->outputSize = (maxFound * ITEM_SIZE_X + 4);

	char tmp[512];
	sprintf(tmp, "GPU #%d %s (%dx%d cores) Grid(%dx%d)",
		gpuId, deviceProp.name, deviceProp.multiProcessorCount,
		_ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
		nbThread / nbThreadPerGroup,
		nbThreadPerGroup);
	deviceName = std::string(tmp);

	// Prefer L1 (We do not use __shared__ at all)
	CudaSafeCall(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));

	size_t stackSize = 49152;
	CudaSafeCall(cudaDeviceSetLimit(cudaLimitStackSize, stackSize));

	// Allocate memory
	CudaSafeCall(cudaMalloc((void**)&inputKey, nbThread * 32 * 2));
	CudaSafeCall(cudaHostAlloc(&inputKeyPinned, nbThread * 32 * 2, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	CudaSafeCall(cudaMalloc((void**)&outputBuffer, outputSize));
	CudaSafeCall(cudaHostAlloc(&outputBufferPinned, outputSize, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	CudaSafeCall(cudaMalloc((void**)&inputBloomLookUp, BLOOM_SIZE));
	CudaSafeCall(cudaHostAlloc(&inputBloomLookUpPinned, BLOOM_SIZE, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	memcpy(inputBloomLookUpPinned, BLOOM_DATA, BLOOM_SIZE);

	CudaSafeCall(cudaMemcpy(inputBloomLookUp, inputBloomLookUpPinned, BLOOM_SIZE, cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(inputBloomLookUpPinned));
	inputBloomLookUpPinned = NULL;

	// generator table
	InitGenratorTable(secp);


	CudaSafeCall(cudaGetLastError());

	initialised = true;

}

// ----------------------------------------------------------------------------

GPUEngine::GPUEngine(Secp256K1* secp, int nbThreadGroup, int nbThreadPerGroup, int gpuId, uint32_t maxFound,
	int searchMode, int compMode, int coinType, const uint32_t* hashORxpoint, bool rKey)
{

	// Initialise CUDA
	this->nbThreadPerGroup = nbThreadPerGroup;
	this->nbThreadGroup = nbThreadGroup;
	this->gpuId = gpuId;
	this->smMajor = 0;
	this->fastP2PKH = false;
	this->searchMode = searchMode;
	this->compMode = compMode;
	this->coinType = coinType;
	this->rKey = rKey;
	this->maxFound = maxFound;
	this->nbThread = 0;
	this->outputSize = 0;
	this->BLOOM_SIZE = 0;
	this->BLOOM_BITS = 0;
	this->BLOOM_HASHES = 0;
	this->DATA = NULL;
	this->TOTAL_COUNT = 0;

	inputHashORxpoint = NULL;
	inputHashORxpointPinned = NULL;
	inputBloomLookUp = NULL;
	inputBloomLookUpPinned = NULL;
	inputKey = NULL;
	inputKeyPinned = NULL;
	outputBuffer = NULL;
	outputBufferPinned = NULL;
	__2Gnx = NULL;
	__2Gny = NULL;
	_Gx = NULL;
	_Gy = NULL;
	d_FastPx = NULL;
	d_FastPy = NULL;
	d_FastPrefix = NULL;
	fastMatchHost[0] = fastMatchHost[1] = NULL;
	fastMatchDev[0] = fastMatchDev[1] = NULL;
	fastStream = NULL;
	fastEvents[0] = fastEvents[1] = NULL;

	initialised = false;

	if (searchMode == (int)SEARCH_MODE_SA && coinType == (int)COIN_BTC && compMode == (int)SEARCH_COMPRESSED && !rKey) {
		bool autoTune = (nbThreadGroup == -2);
		InitFastP2PKH(secp, hashORxpoint, nbThreadGroup, nbThreadPerGroup, gpuId, autoTune);
		return;
	}

	int deviceCount = 0;
	CudaSafeCall(cudaGetDeviceCount(&deviceCount));

	// This function call returns 0 if there are no CUDA capable devices.
	if (deviceCount == 0) {
		printf("GPUEngine: There are no available device(s) that support CUDA\n");
		return;
	}

	CudaSafeCall(cudaSetDevice(gpuId));

	cudaDeviceProp deviceProp;
	CudaSafeCall(cudaGetDeviceProperties(&deviceProp, gpuId));

	if (nbThreadGroup < 0)
		nbThreadGroup = deviceProp.multiProcessorCount * 8;

	this->nbThreadGroup = nbThreadGroup;
	this->nbThread = nbThreadGroup * nbThreadPerGroup;
	this->maxFound = maxFound;
	this->outputSize = (maxFound * ITEM_SIZE_A + 4);
	if (this->searchMode == (int)SEARCH_MODE_SX)
		this->outputSize = (maxFound * ITEM_SIZE_X + 4);

	char tmp[512];
	sprintf(tmp, "GPU #%d %s (%dx%d cores) Grid(%dx%d)",
		gpuId, deviceProp.name, deviceProp.multiProcessorCount,
		_ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
		nbThread / nbThreadPerGroup,
		nbThreadPerGroup);
	deviceName = std::string(tmp);

	// Prefer L1 (We do not use __shared__ at all)
	CudaSafeCall(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));

	size_t stackSize = 49152;
	CudaSafeCall(cudaDeviceSetLimit(cudaLimitStackSize, stackSize));

	// Allocate memory
	CudaSafeCall(cudaMalloc((void**)&inputKey, nbThread * 32 * 2));
	CudaSafeCall(cudaHostAlloc(&inputKeyPinned, nbThread * 32 * 2, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	CudaSafeCall(cudaMalloc((void**)&outputBuffer, outputSize));
	CudaSafeCall(cudaHostAlloc(&outputBufferPinned, outputSize, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	int K_SIZE = 5;
	if (this->searchMode == (int)SEARCH_MODE_SX)
		K_SIZE = 8;

	CudaSafeCall(cudaMalloc((void**)&inputHashORxpoint, K_SIZE * sizeof(uint32_t)));
	CudaSafeCall(cudaHostAlloc(&inputHashORxpointPinned, K_SIZE * sizeof(uint32_t), cudaHostAllocWriteCombined | cudaHostAllocMapped));

	memcpy(inputHashORxpointPinned, hashORxpoint, K_SIZE * sizeof(uint32_t));

	CudaSafeCall(cudaMemcpy(inputHashORxpoint, inputHashORxpointPinned, K_SIZE * sizeof(uint32_t), cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(inputHashORxpointPinned));
	inputHashORxpointPinned = NULL;

	// generator table
	InitGenratorTable(secp);


	CudaSafeCall(cudaGetLastError());

	initialised = true;

}

// ----------------------------------------------------------------------------

void GPUEngine::InitGenratorTable(Secp256K1* secp)
{

	// generator table
	uint64_t* _2GnxPinned;
	uint64_t* _2GnyPinned;

	uint64_t* GxPinned;
	uint64_t* GyPinned;

	uint64_t size = (uint64_t)GRP_SIZE;

	CudaSafeCall(cudaMalloc((void**)&__2Gnx, 4 * sizeof(uint64_t)));
	CudaSafeCall(cudaHostAlloc(&_2GnxPinned, 4 * sizeof(uint64_t), cudaHostAllocWriteCombined | cudaHostAllocMapped));

	CudaSafeCall(cudaMalloc((void**)&__2Gny, 4 * sizeof(uint64_t)));
	CudaSafeCall(cudaHostAlloc(&_2GnyPinned, 4 * sizeof(uint64_t), cudaHostAllocWriteCombined | cudaHostAllocMapped));

	size_t TSIZE = (size / 2) * 4 * sizeof(uint64_t);
	CudaSafeCall(cudaMalloc((void**)&_Gx, TSIZE));
	CudaSafeCall(cudaHostAlloc(&GxPinned, TSIZE, cudaHostAllocWriteCombined | cudaHostAllocMapped));

	CudaSafeCall(cudaMalloc((void**)&_Gy, TSIZE));
	CudaSafeCall(cudaHostAlloc(&GyPinned, TSIZE, cudaHostAllocWriteCombined | cudaHostAllocMapped));


	Point* Gn = new Point[size];
	Point g = secp->G;
	Gn[0] = g;
	g = secp->DoubleDirect(g);
	Gn[1] = g;
	for (int i = 2; i < size; i++) {
		g = secp->AddDirect(g, secp->G);
		Gn[i] = g;
	}
	// _2Gn = CPU_GRP_SIZE*G
	Point _2Gn = secp->DoubleDirect(Gn[size / 2 - 1]);

	int nbDigit = 4;
	for (int i = 0; i < nbDigit; i++) {
		_2GnxPinned[i] = _2Gn.x.bits64[i];
		_2GnyPinned[i] = _2Gn.y.bits64[i];
	}
	for (int i = 0; i < size / 2; i++) {
		for (int j = 0; j < nbDigit; j++) {
			GxPinned[i * nbDigit + j] = Gn[i].x.bits64[j];
			GyPinned[i * nbDigit + j] = Gn[i].y.bits64[j];
		}
	}

	delete[] Gn;

	CudaSafeCall(cudaMemcpy(__2Gnx, _2GnxPinned, 4 * sizeof(uint64_t), cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(_2GnxPinned));
	_2GnxPinned = NULL;

	CudaSafeCall(cudaMemcpy(__2Gny, _2GnyPinned, 4 * sizeof(uint64_t), cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(_2GnyPinned));
	_2GnyPinned = NULL;

	CudaSafeCall(cudaMemcpy(_Gx, GxPinned, TSIZE, cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(GxPinned));
	GxPinned = NULL;

	CudaSafeCall(cudaMemcpy(_Gy, GyPinned, TSIZE, cudaMemcpyHostToDevice));
	CudaSafeCall(cudaFreeHost(GyPinned));
	GyPinned = NULL;

	CudaSafeCall(cudaMemcpyToSymbol(_2Gnx, &__2Gnx, sizeof(uint64_t*)));
	CudaSafeCall(cudaMemcpyToSymbol(_2Gny, &__2Gny, sizeof(uint64_t*)));
	CudaSafeCall(cudaMemcpyToSymbol(Gx, &_Gx, sizeof(uint64_t*)));
	CudaSafeCall(cudaMemcpyToSymbol(Gy, &_Gy, sizeof(uint64_t*)));

}

// ----------------------------------------------------------------------------

int GPUEngine::GetGroupSize()
{
	return GRP_SIZE;
}

// ----------------------------------------------------------------------------

void GPUEngine::PrintCudaInfo()
{
	const char* sComputeMode[] = {
		"Multiple host threads",
		"Only one host thread",
		"No host thread",
		"Multiple process threads",
		"Unknown",
		NULL
	};

	int deviceCount = 0;
	CudaSafeCall(cudaGetDeviceCount(&deviceCount));

	// This function call returns 0 if there are no CUDA capable devices.
	if (deviceCount == 0) {
		printf("GPUEngine: There are no available device(s) that support CUDA\n");
		return;
	}

	for (int i = 0; i < deviceCount; i++) {
		CudaSafeCall(cudaSetDevice(i));
		cudaDeviceProp deviceProp;
		CudaSafeCall(cudaGetDeviceProperties(&deviceProp, i));
		int computeMode = 0;
		CudaSafeCall(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, i));
		if (computeMode < 0 || computeMode > 4) computeMode = 4;
		printf("GPU #%d %s (%dx%d cores) (Cap %d.%d) (%.1f MB) (%s)\n",
			i, deviceProp.name, deviceProp.multiProcessorCount,
			_ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
			deviceProp.major, deviceProp.minor, (double)deviceProp.totalGlobalMem / 1048576.0,
			sComputeMode[computeMode]);
	}
}

// ----------------------------------------------------------------------------

GPUEngine::~GPUEngine()
{
	if (fastP2PKH) {
		if (fastStream) {
			cudaStreamSynchronize((cudaStream_t)fastStream);
		}
		for (int s = 0; s < 2; s++) {
			if (fastEvents[s]) {
				cudaEventDestroy((cudaEvent_t)fastEvents[s]);
				fastEvents[s] = NULL;
			}
			if (fastMatchHost[s]) {
				cudaFreeHost(fastMatchHost[s]);
				fastMatchHost[s] = NULL;
				fastMatchDev[s] = NULL;
			}
		}
		if (fastStream) {
			cudaStreamDestroy((cudaStream_t)fastStream);
			fastStream = NULL;
		}
		if (d_FastPx) { cudaFree(d_FastPx); d_FastPx = NULL; }
		if (d_FastPy) { cudaFree(d_FastPy); d_FastPy = NULL; }
		if (d_FastPrefix) { cudaFree(d_FastPrefix); d_FastPrefix = NULL; }
		return;
	}

	if (inputKey) CudaSafeCall(cudaFree(inputKey));
	if (searchMode == (int)SEARCH_MODE_MA || searchMode == (int)SEARCH_MODE_MX) {
		if (inputBloomLookUp) CudaSafeCall(cudaFree(inputBloomLookUp));
	}
	else {
		if (inputHashORxpoint) CudaSafeCall(cudaFree(inputHashORxpoint));
	}

	if (outputBufferPinned) CudaSafeCall(cudaFreeHost(outputBufferPinned));
	if (outputBuffer) CudaSafeCall(cudaFree(outputBuffer));

	if (__2Gnx) CudaSafeCall(cudaFree(__2Gnx));
	if (__2Gny) CudaSafeCall(cudaFree(__2Gny));
	if (_Gx) CudaSafeCall(cudaFree(_Gx));
	if (_Gy) CudaSafeCall(cudaFree(_Gy));

	if (rKey && inputKeyPinned)
		CudaSafeCall(cudaFreeHost(inputKeyPinned));
}

// ----------------------------------------------------------------------------

int GPUEngine::GetNbThread()
{
	return nbThread;
}

int GPUEngine::GetGridSizeX() const
{
	return nbThreadGroup;
}

int GPUEngine::GetGridSizeY() const
{
	return nbThreadPerGroup;
}

bool GPUEngine::IsFastP2PKH() const
{
	return fastP2PKH;
}

int GPUEngine::GetFastGroupSize() const
{
	return FAST_G;
}

// ----------------------------------------------------------------------------

static cudaError_t queryFastP2PKHMaxBlocks(int blk, size_t smemBytes, int& outBlocks)
{
	if (blk <= 128) {
		return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&outBlocks, compute_p2pkh_single_fast_kernel<128, FAST_MIN_BLOCKS>, blk, smemBytes);
	}
	if (blk <= 256) {
		return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
			&outBlocks, compute_p2pkh_single_fast_kernel<256, 2>, blk, smemBytes);
	}
	return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
		&outBlocks, compute_p2pkh_single_fast_kernel<512, 1>, blk, smemBytes);
}

static void launchFastP2PKHKernel(int grid, int blk, size_t smemBytes, cudaStream_t st,
	uint32_t* px, uint32_t* py, uint4* prefix, uint32_t threads,
	uint32_t wBase, uint32_t nWaves, FastMatchBuffer* mBuf)
{
	if (blk <= 128) {
		compute_p2pkh_single_fast_kernel<128, FAST_MIN_BLOCKS><<<grid, blk, smemBytes, st>>>(
			px, py, prefix, threads, wBase, nWaves, 1u, mBuf);
	}
	else if (blk <= 256) {
		compute_p2pkh_single_fast_kernel<256, 2><<<grid, blk, smemBytes, st>>>(
			px, py, prefix, threads, wBase, nWaves, 1u, mBuf);
	}
	else {
		compute_p2pkh_single_fast_kernel<512, 1><<<grid, blk, smemBytes, st>>>(
			px, py, prefix, threads, wBase, nWaves, 1u, mBuf);
	}
}

void GPUEngine::InitFastP2PKH(Secp256K1* secp, const uint32_t* hash160,
	int reqGridX, int reqBlockY, int gpuId, bool autoTune)
{
	int deviceCount = 0;
	CudaSafeCall(cudaGetDeviceCount(&deviceCount));
	if (deviceCount == 0) {
		printf("GPUEngine: There are no available device(s) that support CUDA\n");
		return;
	}

	this->gpuId = gpuId;
	CudaSafeCall(cudaSetDevice(gpuId));

	cudaDeviceProp deviceProp;
	CudaSafeCall(cudaGetDeviceProperties(&deviceProp, gpuId));
	this->smMajor = deviceProp.major;

	if (reqBlockY <= 0 || (reqBlockY % 32) != 0 || reqBlockY > 512) {
		reqBlockY = 128;
	}

	auto fastKernelMaxBlocks = [&](int blk, size_t smemBytes, int& outBlocks) -> cudaError_t {
		return queryFastP2PKHMaxBlocks(blk, smemBytes, outBlocks);
	};

	auto launchFastKernel = [&](int grid, int blk, size_t smemBytes, cudaStream_t st,
		uint32_t* px, uint32_t* py, uint4* prefix, uint32_t threads,
		uint32_t wBase, uint32_t nWaves, FastMatchBuffer* mBuf) {
		launchFastP2PKHKernel(grid, blk, smemBytes, st, px, py, prefix, threads, wBase, nWaves, mBuf);
	};

	// Upload static generator jump tables: c_FastGx/Gy = (j+1)*G for j=0..FAST_H-1
	{
		uint32_t hGx[FAST_H][8];
		uint32_t hGy[FAST_H][8];
		Point p = secp->G;
		for (int j = 0; j < FAST_H; j++) {
			for (int l = 0; l < 8; l++) {
				hGx[j][l] = p.x.bits[l];
				hGy[j][l] = p.y.bits[l];
			}
			if (j == 0) {
				p = secp->DoubleDirect(p);
			}
			else if (j + 1 < FAST_H) {
				p = secp->AddDirect(p, secp->G);
			}
		}
		CudaSafeCall(cudaMemcpyToSymbol(c_FastGx, hGx, sizeof(hGx)));
		CudaSafeCall(cudaMemcpyToSymbol(c_FastGy, hGy, sizeof(hGy)));
	}

	// Upload power-of-2 stride table: 2^b * (FAST_G * G)
	{
		uint32_t hPowX[FAST_POW2_BITS][8];
		uint32_t hPowY[FAST_POW2_BITS][8];
		Int gInt((uint64_t)FAST_G);
		Point step = secp->ComputePublicKey(&gInt);
		for (int b = 0; b < FAST_POW2_BITS; b++) {
			for (int l = 0; l < 8; l++) {
				hPowX[b][l] = step.x.bits[l];
				hPowY[b][l] = step.y.bits[l];
			}
			if (b + 1 < FAST_POW2_BITS) {
				step = secp->DoubleDirect(step);
			}
		}
		CudaSafeCall(cudaMemcpyToSymbol(c_FastPow2Gx, hPowX, sizeof(hPowX)));
		CudaSafeCall(cudaMemcpyToSymbol(c_FastPow2Gy, hPowY, sizeof(hPowY)));
	}

	// Upload target Hash160 & precomputed RIPEMD-160 h2 early-exit constant
	{
		uint32_t hTarget[5];
		memcpy(hTarget, hash160, 20);
		uint32_t h2Adj = hTarget[2] - 0x10325476u;
		CudaSafeCall(cudaMemcpyToSymbol(c_FastTargetH160, hTarget, sizeof(hTarget)));
		CudaSafeCall(cudaMemcpyToSymbol(c_FastTargetH2Adj, &h2Adj, sizeof(h2Adj)));
	}

	size_t freeMem = 0, totalMem = 0;
	CudaSafeCall(cudaMemGetInfo(&freeMem, &totalMem));

	if (autoTune) {
		const int candBlocks[] = { 128, 256, 512 };
		const int candMults[] = { 2, 3, 4, 5, 6, 7, 8, 10, 12 };
		double bestGks = -1.0;
		int bestGrid = deviceProp.multiProcessorCount * 6;
		int bestBlock = 128;

		cudaEvent_t evStart, evStop;
		CudaSafeCall(cudaEventCreate(&evStart));
		CudaSafeCall(cudaEventCreate(&evStop));
		printf("Auto-tuning GPU #%d (%s, %d SMs)...\n", gpuId, deviceProp.name, deviceProp.multiProcessorCount);

		for (int bi = 0; bi < 3; bi++) {
			int blk = candBlocks[bi];
			size_t smemBytes = (size_t)(blk / 32) * 20 * sizeof(int64_t);
			int maxActiveBlocks = 0;
			if (fastKernelMaxBlocks(blk, smemBytes, maxActiveBlocks) != cudaSuccess || maxActiveBlocks <= 0) {
				continue;
			}

			for (int mi = 0; mi < 9; mi++) {
				if (blk == 512 && candMults[mi] > 6) continue;
				int grid = deviceProp.multiProcessorCount * candMults[mi];
				uint64_t threads = (uint64_t)grid * (uint64_t)blk;
				if (threads >= (1ULL << FAST_POW2_BITS)) continue;

				size_t neededBytes =
					threads * 8ULL * sizeof(uint32_t) * 2ULL +
					threads * (size_t)FAST_H * 2ULL * sizeof(uint4);
				if (neededBytes > (freeMem * 2ULL) / 3ULL) continue;

				uint32_t* tPx = NULL;
				uint32_t* tPy = NULL;
				uint4* tPrefix = NULL;
				FastMatchBuffer* tMatch = NULL;
				if (cudaMalloc((void**)&tPx, threads * 8 * sizeof(uint32_t)) != cudaSuccess ||
					cudaMalloc((void**)&tPy, threads * 8 * sizeof(uint32_t)) != cudaSuccess ||
					cudaMalloc((void**)&tPrefix, threads * (size_t)FAST_H * 2 * sizeof(uint4)) != cudaSuccess ||
					cudaMalloc((void**)&tMatch, sizeof(FastMatchBuffer)) != cudaSuccess) {
					if (tPx) cudaFree(tPx);
					if (tPy) cudaFree(tPy);
					if (tPrefix) cudaFree(tPrefix);
					if (tMatch) cudaFree(tMatch);
					cudaGetLastError();
					continue;
				}
				CudaSafeCall(cudaMemset(tMatch, 0, sizeof(FastMatchBuffer)));

				Int wScalar((uint64_t)threads * (uint64_t)FAST_G);
				Point waveG = secp->ComputePublicKey(&wScalar);
				uint32_t hWx[8], hWy[8];
				for (int l = 0; l < 8; l++) { hWx[l] = waveG.x.bits[l]; hWy[l] = waveG.y.bits[l]; }
				CudaSafeCall(cudaMemcpyToSymbol(c_FastWaveGx, hWx, sizeof(hWx)));
				CudaSafeCall(cudaMemcpyToSymbol(c_FastWaveGy, hWy, sizeof(hWy)));

				Int baseK((uint64_t)0x100000000ULL + (uint64_t)FAST_H);
				Point baseP = secp->ComputePublicKey(&baseK);
				uint32_t initBlocks = (uint32_t)((threads + 255) / 256);
				size_t initSmem = (size_t)(256 / 32) * 20 * sizeof(int64_t);
				init_p2pkh_starting_points_kernel<<<initBlocks, 256, initSmem>>>(
					tPx, tPy, (uint32_t)threads,
					baseP.x.bits[0], baseP.x.bits[1], baseP.x.bits[2], baseP.x.bits[3],
					baseP.x.bits[4], baseP.x.bits[5], baseP.x.bits[6], baseP.x.bits[7],
					baseP.y.bits[0], baseP.y.bits[1], baseP.y.bits[2], baseP.y.bits[3],
					baseP.y.bits[4], baseP.y.bits[5], baseP.y.bits[6], baseP.y.bits[7], 0u);

				launchFastKernel(grid, blk, smemBytes, 0, tPx, tPy, tPrefix, (uint32_t)threads, 0u, 2u, tMatch);
				CudaSafeCall(cudaEventRecord(evStart));
				launchFastKernel(grid, blk, smemBytes, 0, tPx, tPy, tPrefix, (uint32_t)threads, 2u, 6u, tMatch);
				CudaSafeCall(cudaEventRecord(evStop));
				CudaSafeCall(cudaEventSynchronize(evStop));

				cudaError_t kerr = cudaGetLastError();
				if (kerr == cudaSuccess) {
					float ms = 0.0f;
					CudaSafeCall(cudaEventElapsedTime(&ms, evStart, evStop));
					if (ms > 0.0f) {
						double gks = ((double)threads * 6.0 * (double)FAST_G) / ((double)ms * 1e6);
						if (gks > bestGks) {
							bestGks = gks;
							bestGrid = grid;
							bestBlock = blk;
						}
					}
				}

				cudaFree(tPx);
				cudaFree(tPy);
				cudaFree(tPrefix);
				cudaFree(tMatch);
			}
		}
		CudaSafeCall(cudaEventDestroy(evStart));
		CudaSafeCall(cudaEventDestroy(evStop));

		nbThreadGroup = bestGrid;
		nbThreadPerGroup = bestBlock;
		printf("Auto-tuned    : Grid(%dx%d) -> %.3f GKey/s\n", nbThreadGroup, nbThreadPerGroup, bestGks);
	}
	else if (reqGridX == -1) {
		nbThreadPerGroup = (deviceProp.major >= 12) ? 512 : 128;
		int blocksPerSM = 0;
		size_t smemBytes = (size_t)(nbThreadPerGroup / 32) * 20 * sizeof(int64_t);
		if (fastKernelMaxBlocks(nbThreadPerGroup, smemBytes, blocksPerSM) != cudaSuccess || blocksPerSM <= 0) {
			blocksPerSM = (nbThreadPerGroup >= 512) ? 1 : ((nbThreadPerGroup >= 256) ? 2 : FAST_MIN_BLOCKS);
		}
		int targetMult = (deviceProp.major >= 12) ? 6 : std::max(blocksPerSM + 1, 6);
		if (deviceProp.major < 8) targetMult = std::max(blocksPerSM, 4);
		uint64_t estThreads = (uint64_t)deviceProp.multiProcessorCount * (uint64_t)targetMult * (uint64_t)nbThreadPerGroup;
		size_t estBytes = estThreads * (8ULL * 8ULL + (size_t)FAST_H * 32ULL);
		while (targetMult > blocksPerSM && estBytes > (freeMem / 2ULL)) {
			targetMult--;
			estThreads = (uint64_t)deviceProp.multiProcessorCount * (uint64_t)targetMult * (uint64_t)nbThreadPerGroup;
			estBytes = estThreads * (8ULL * 8ULL + (size_t)FAST_H * 32ULL);
		}
		nbThreadGroup = deviceProp.multiProcessorCount * targetMult;
	}
	else {
		nbThreadGroup = reqGridX;
		nbThreadPerGroup = reqBlockY;
	}

	this->nbThreadGroup = nbThreadGroup;
	this->nbThreadPerGroup = nbThreadPerGroup;
	this->nbThread = nbThreadGroup * nbThreadPerGroup;
	this->outputSize = 0;

	if ((uint64_t)this->nbThread >= (1ULL << FAST_POW2_BITS)) {
		fprintf(stderr, "GPUEngine: nbThread (%d) exceeds FAST_POW2_BITS capacity (%llu)\n",
			this->nbThread, (1ULL << FAST_POW2_BITS));
		exit(-1);
	}

	// Upload final wave stride constant c_FastWaveGx/y = (nbThread * FAST_G) * G
	{
		Int wScalar((uint64_t)this->nbThread * (uint64_t)FAST_G);
		Point waveG = secp->ComputePublicKey(&wScalar);
		uint32_t hWx[8], hWy[8];
		for (int l = 0; l < 8; l++) {
			hWx[l] = waveG.x.bits[l];
			hWy[l] = waveG.y.bits[l];
		}
		CudaSafeCall(cudaMemcpyToSymbol(c_FastWaveGx, hWx, sizeof(hWx)));
		CudaSafeCall(cudaMemcpyToSymbol(c_FastWaveGy, hWy, sizeof(hWy)));
	}

	char tmp[512];
	sprintf(tmp, "GPU #%d %s (%dx%d cores) Grid(%dx%d) [Fast-P2PKH]",
		gpuId, deviceProp.name, deviceProp.multiProcessorCount,
		_ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
		nbThreadGroup, nbThreadPerGroup);
	deviceName = std::string(tmp);

	CudaSafeCall(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));

	CudaSafeCall(cudaMalloc((void**)&d_FastPx, (size_t)nbThread * 8 * sizeof(uint32_t)));
	CudaSafeCall(cudaMalloc((void**)&d_FastPy, (size_t)nbThread * 8 * sizeof(uint32_t)));
	CudaSafeCall(cudaMalloc((void**)&d_FastPrefix, (size_t)nbThread * (size_t)FAST_H * 2 * sizeof(uint4)));

	for (int s = 0; s < 2; s++) {
		CudaSafeCall(cudaHostAlloc(&fastMatchHost[s], sizeof(FastMatchBuffer), cudaHostAllocMapped));
		memset(fastMatchHost[s], 0, sizeof(FastMatchBuffer));
		CudaSafeCall(cudaHostGetDevicePointer(&fastMatchDev[s], fastMatchHost[s], 0));
	}

	cudaStream_t stream = NULL;
	CudaSafeCall(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
	fastStream = (void*)stream;

	for (int s = 0; s < 2; s++) {
		cudaEvent_t evt = NULL;
		CudaSafeCall(cudaEventCreateWithFlags(&evt, cudaEventDisableTiming));
		fastEvents[s] = (void*)evt;
	}

	CudaSafeCall(cudaGetLastError());
	fastP2PKH = true;
	initialised = true;
}

// ----------------------------------------------------------------------------

bool GPUEngine::ComputeFastRangeParams(Secp256K1* secp, const Int& rangeStart, const Int& rangeEnd,
	Int& totalWavesOut, Point& basePOut, uint32_t& baseIsInfOut) const
{
	if (!fastP2PKH) return false;

	Int diff((Int*)&rangeEnd);
	diff.Sub((Int*)&rangeStart);

	Int W;
	W.SetInt64((uint64_t)nbThread * (uint64_t)FAST_G);

	Int waves(&diff);
	waves.Div(&W);
	waves.AddOne();
	totalWavesOut.Set(&waves);

	Int kBase((Int*)&rangeStart);
	kBase.Add((uint64_t)FAST_H);
	if (kBase.IsGreaterOrEqual(&secp->order)) {
		kBase.Mod(&secp->order);
	}

	baseIsInfOut = kBase.IsZero() ? 1u : 0u;
	if (!baseIsInfOut) {
		basePOut = secp->ComputePublicKey(&kBase);
	}
	else {
		basePOut.x.SetInt32(0);
		basePOut.y.SetInt32(0);
	}
	return true;
}

bool GPUEngine::EnqueueFastRangeInit(const Point& baseP, uint32_t baseIsInf)
{
	if (!fastP2PKH) return false;
	CudaSafeCall(cudaSetDevice(gpuId));

	uint32_t initBlock = 256;
	uint32_t initGrid = (uint32_t)((nbThread + initBlock - 1) / initBlock);
	size_t initSmem = (size_t)(initBlock / 32) * 20 * sizeof(int64_t);
	init_p2pkh_starting_points_kernel<<<initGrid, initBlock, initSmem, (cudaStream_t)fastStream>>>(
		d_FastPx, d_FastPy, (uint32_t)nbThread,
		baseP.x.bits[0], baseP.x.bits[1], baseP.x.bits[2], baseP.x.bits[3],
		baseP.x.bits[4], baseP.x.bits[5], baseP.x.bits[6], baseP.x.bits[7],
		baseP.y.bits[0], baseP.y.bits[1], baseP.y.bits[2], baseP.y.bits[3],
		baseP.y.bits[4], baseP.y.bits[5], baseP.y.bits[6], baseP.y.bits[7],
		baseIsInf);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: EnqueueFastRangeInit failed: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

bool GPUEngine::InitFastRange(Secp256K1* secp, const Int& rangeStart, const Int& rangeEnd, Int& totalWavesOut)
{
	if (!fastP2PKH) return false;
	CudaSafeCall(cudaSetDevice(gpuId));

	Point baseP;
	uint32_t baseIsInf = 0u;
	if (!ComputeFastRangeParams(secp, rangeStart, rangeEnd, totalWavesOut, baseP, baseIsInf)) {
		return false;
	}

	ResetFastMatches(0);
	ResetFastMatches(1);
	return EnqueueFastRangeInit(baseP, baseIsInf);
}

// ----------------------------------------------------------------------------

bool GPUEngine::LaunchFastWavesAsync(int slot, uint32_t waveOffsetBase, uint32_t numWaves, bool guarded)
{
	if (!fastP2PKH || numWaves == 0) return false;
	slot &= 1;

	FastMatchBuffer* devBuf = (FastMatchBuffer*)fastMatchDev[slot];
	cudaStream_t stream = (cudaStream_t)fastStream;

	if (guarded) {
		uint32_t gBlock = 128u;
		uint32_t gGrid = ((uint32_t)nbThread + gBlock - 1u) / gBlock;
		compute_p2pkh_single_guarded_kernel<<<gGrid, gBlock, 0, stream>>>(
			d_FastPx, d_FastPy, (uint32_t)nbThread, waveOffsetBase, numWaves, devBuf);
	}
	else {
		size_t smemBytes = (size_t)(nbThreadPerGroup / 32) * 20 * sizeof(int64_t);
		launchFastP2PKHKernel(nbThreadGroup, nbThreadPerGroup, smemBytes, stream,
			d_FastPx, d_FastPy, (uint4*)d_FastPrefix, (uint32_t)nbThread, waveOffsetBase, numWaves, devBuf);
	}

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: LaunchFastWavesAsync failed: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

bool GPUEngine::RecordFastEvent(int slot)
{
	if (!fastP2PKH) return false;
	CudaSafeCall(cudaEventRecord((cudaEvent_t)fastEvents[slot & 1], (cudaStream_t)fastStream));
	return true;
}

bool GPUEngine::QueryFastEvent(int slot)
{
	if (!fastP2PKH) return true;
	cudaError_t err = cudaEventQuery((cudaEvent_t)fastEvents[slot & 1]);
	if (err == cudaSuccess) return true;
	if (err == cudaErrorNotReady) return false;
	CudaSafeCall(err);
	return false;
}

bool GPUEngine::SyncFastEvent(int slot)
{
	if (!fastP2PKH) return true;
	CudaSafeCall(cudaEventSynchronize((cudaEvent_t)fastEvents[slot & 1]));
	return true;
}

bool GPUEngine::SyncFastStream()
{
	if (!fastP2PKH || !fastStream) return true;
	CudaSafeCall(cudaStreamSynchronize((cudaStream_t)fastStream));
	return true;
}

uint32_t GPUEngine::PeekFastMatchCount(int slot) const
{
	if (!fastP2PKH || !fastMatchHost[slot & 1]) return 0u;
	return ((FastMatchBuffer*)fastMatchHost[slot & 1])->count;
}

void GPUEngine::ResetFastMatches(int slot)
{
	if (!fastP2PKH || !fastMatchHost[slot & 1]) return;
	((FastMatchBuffer*)fastMatchHost[slot & 1])->count = 0u;
}

void GPUEngine::CollectFastMatches(int slot, const Int& rangeStart, const Int& rangeEnd,
	const Int& batchWaveBase, std::vector<Int>& matchedPrivKeys)
{
	matchedPrivKeys.clear();
	if (!fastP2PKH || !fastMatchHost[slot & 1]) return;

	FastMatchBuffer* hostBuf = (FastMatchBuffer*)fastMatchHost[slot & 1];
	uint32_t cnt = hostBuf->count;
	if (cnt > (uint32_t)FAST_MAX_MATCHES) {
		cnt = (uint32_t)FAST_MAX_MATCHES;
	}

	for (uint32_t i = 0; i < cnt; i++) {
		FastMatch m = hostBuf->items[i];
		Int waveNum((Int*)&batchWaveBase);
		waveNum.Add((uint64_t)m.waveOffset);

		Int grpIdx(&waveNum);
		grpIdx.Mult((uint64_t)nbThread);
		grpIdx.Add((uint64_t)m.tid);

		Int keyOffset(&grpIdx);
		keyOffset.Mult((uint64_t)FAST_G);
		keyOffset.Add((uint64_t)m.localIdx);

		Int privKey((Int*)&rangeStart);
		privKey.Add(&keyOffset);

		if (privKey.IsGreaterOrEqual((Int*)&rangeStart) && privKey.IsLowerOrEqual((Int*)&rangeEnd)) {
			matchedPrivKeys.push_back(privKey);
		}
	}

	hostBuf->count = 0u;
}

// ----------------------------------------------------------------------------

bool GPUEngine::callKernelSEARCH_MODE_MA()
{

	// Reset nbFound
	CudaSafeCall(cudaMemset(outputBuffer, 0, 4));

	// Call the kernel (Perform STEP_SIZE keys per thread)
	if (coinType == COIN_BTC) {
		if (compMode == SEARCH_COMPRESSED) {
			compute_keys_comp_mode_ma << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
				(compMode, inputBloomLookUp, BLOOM_BITS, BLOOM_HASHES, inputKey, maxFound, outputBuffer);
		}
		else {
			compute_keys_mode_ma << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
				(compMode, inputBloomLookUp, BLOOM_BITS, BLOOM_HASHES, inputKey, maxFound, outputBuffer);
		}
	}
	else {
		compute_keys_mode_eth_ma << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
			(inputBloomLookUp, BLOOM_BITS, BLOOM_HASHES, inputKey, maxFound, outputBuffer);
	}

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: Kernel: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;

}

// ----------------------------------------------------------------------------

bool GPUEngine::callKernelSEARCH_MODE_MX()
{

	// Reset nbFound
	CudaSafeCall(cudaMemset(outputBuffer, 0, 4));

	// Call the kernel (Perform STEP_SIZE keys per thread)
	if (compMode == SEARCH_COMPRESSED) {
		compute_keys_comp_mode_mx << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
			(compMode, inputBloomLookUp, BLOOM_BITS, BLOOM_HASHES, inputKey, maxFound, outputBuffer);
	}
	else {
		printf("GPUEngine: PubKeys search doesn't support uncompressed\n");
		return false;
	}

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: Kernel: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

// ----------------------------------------------------------------------------

bool GPUEngine::callKernelSEARCH_MODE_SA()
{

	// Reset nbFound
	CudaSafeCall(cudaMemset(outputBuffer, 0, 4));

	// Call the kernel (Perform STEP_SIZE keys per thread)
	if (coinType == COIN_BTC) {
		if (compMode == SEARCH_COMPRESSED) {
			compute_keys_comp_mode_sa << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
				(compMode, inputHashORxpoint, inputKey, maxFound, outputBuffer);
		}
		else {
			compute_keys_mode_sa << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
				(compMode, inputHashORxpoint, inputKey, maxFound, outputBuffer);
		}
	}
	else {
		compute_keys_mode_eth_sa << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
			(inputHashORxpoint, inputKey, maxFound, outputBuffer);
	}

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: Kernel: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;

}

// ----------------------------------------------------------------------------

bool GPUEngine::callKernelSEARCH_MODE_SX()
{

	// Reset nbFound
	CudaSafeCall(cudaMemset(outputBuffer, 0, 4));

	// Call the kernel (Perform STEP_SIZE keys per thread)
	if (compMode == SEARCH_COMPRESSED) {
		compute_keys_comp_mode_sx << < nbThread / nbThreadPerGroup, nbThreadPerGroup >> >
			(compMode, inputHashORxpoint, inputKey, maxFound, outputBuffer);
	}
	else {
		printf("GPUEngine: PubKeys search doesn't support uncompressed\n");
		return false;
	}

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("GPUEngine: Kernel: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

// ----------------------------------------------------------------------------

bool GPUEngine::SetKeys(Point* p)
{
	// Sets the starting keys for each thread
	// p must contains nbThread public keys
	for (int i = 0; i < nbThread; i += nbThreadPerGroup) {
		for (int j = 0; j < nbThreadPerGroup; j++) {

			inputKeyPinned[8 * i + j + 0 * nbThreadPerGroup] = p[i + j].x.bits64[0];
			inputKeyPinned[8 * i + j + 1 * nbThreadPerGroup] = p[i + j].x.bits64[1];
			inputKeyPinned[8 * i + j + 2 * nbThreadPerGroup] = p[i + j].x.bits64[2];
			inputKeyPinned[8 * i + j + 3 * nbThreadPerGroup] = p[i + j].x.bits64[3];

			inputKeyPinned[8 * i + j + 4 * nbThreadPerGroup] = p[i + j].y.bits64[0];
			inputKeyPinned[8 * i + j + 5 * nbThreadPerGroup] = p[i + j].y.bits64[1];
			inputKeyPinned[8 * i + j + 6 * nbThreadPerGroup] = p[i + j].y.bits64[2];
			inputKeyPinned[8 * i + j + 7 * nbThreadPerGroup] = p[i + j].y.bits64[3];

		}
	}

	// Fill device memory
	CudaSafeCall(cudaMemcpy(inputKey, inputKeyPinned, nbThread * 32 * 2, cudaMemcpyHostToDevice));

	if (!rKey) {
		// We do not need the input pinned memory anymore
		CudaSafeCall(cudaFreeHost(inputKeyPinned));
		inputKeyPinned = NULL;
	}

	switch (searchMode) {
	case (int)SEARCH_MODE_MA:
		return callKernelSEARCH_MODE_MA();
		break;
	case (int)SEARCH_MODE_SA:
		return callKernelSEARCH_MODE_SA();
		break;
	case (int)SEARCH_MODE_MX:
		return callKernelSEARCH_MODE_MX();
		break;
	case (int)SEARCH_MODE_SX:
		return callKernelSEARCH_MODE_SX();
		break;
	default:
		return false;
		break;
	}
}

// ----------------------------------------------------------------------------

bool GPUEngine::LaunchSEARCH_MODE_MA(std::vector<ITEM>& dataFound, bool spinWait)
{

	dataFound.clear();

	// Get the result
	if (spinWait) {
		CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, outputSize, cudaMemcpyDeviceToHost));
	}
	else {
		// Use cudaMemcpyAsync to avoid default spin wait of cudaMemcpy wich takes 100% CPU
		cudaEvent_t evt;
		CudaSafeCall(cudaEventCreate(&evt));
		CudaSafeCall(cudaMemcpyAsync(outputBufferPinned, outputBuffer, 4, cudaMemcpyDeviceToHost, 0));
		CudaSafeCall(cudaEventRecord(evt, 0));
		while (cudaEventQuery(evt) == cudaErrorNotReady) {
			// Sleep 1 ms to free the CPU
			Timer::SleepMillis(1);
		}
		CudaSafeCall(cudaEventDestroy(evt));
	}

	// Look for data found
	uint32_t nbFound = outputBufferPinned[0];
	if (nbFound > maxFound) {
		nbFound = maxFound;
	}

	// When can perform a standard copy, the kernel is eneded
	CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, nbFound * ITEM_SIZE_A + 4, cudaMemcpyDeviceToHost));

	for (uint32_t i = 0; i < nbFound; i++) {

		uint32_t* itemPtr = outputBufferPinned + (i * ITEM_SIZE_A32 + 1);
		uint8_t* hash = (uint8_t*)(itemPtr + 2);
		if (CheckBinary(hash, 20) > 0) {

			ITEM it;
			it.thId = itemPtr[0];
			int16_t* ptr = (int16_t*)&(itemPtr[1]);
			//it.endo = ptr[0] & 0x7FFF;
			it.mode = (ptr[0] & 0x8000) != 0;
			it.incr = ptr[1];
			it.hash = (uint8_t*)(itemPtr + 2);
			dataFound.push_back(it);
		}
	}
	return callKernelSEARCH_MODE_MA();
}

// ----------------------------------------------------------------------------

bool GPUEngine::LaunchSEARCH_MODE_SA(std::vector<ITEM>& dataFound, bool spinWait)
{

	dataFound.clear();

	// Get the result
	if (spinWait) {
		CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, outputSize, cudaMemcpyDeviceToHost));
	}
	else {
		// Use cudaMemcpyAsync to avoid default spin wait of cudaMemcpy wich takes 100% CPU
		cudaEvent_t evt;
		CudaSafeCall(cudaEventCreate(&evt));
		CudaSafeCall(cudaMemcpyAsync(outputBufferPinned, outputBuffer, 4, cudaMemcpyDeviceToHost, 0));
		CudaSafeCall(cudaEventRecord(evt, 0));
		while (cudaEventQuery(evt) == cudaErrorNotReady) {
			// Sleep 1 ms to free the CPU
			Timer::SleepMillis(1);
		}
		CudaSafeCall(cudaEventDestroy(evt));
	}

	// Look for data found
	uint32_t nbFound = outputBufferPinned[0];
	if (nbFound > maxFound) {
		nbFound = maxFound;
	}

	// When can perform a standard copy, the kernel is eneded
	CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, nbFound * ITEM_SIZE_A + 4, cudaMemcpyDeviceToHost));

	for (uint32_t i = 0; i < nbFound; i++) {
		uint32_t* itemPtr = outputBufferPinned + (i * ITEM_SIZE_A32 + 1);
		ITEM it;
		it.thId = itemPtr[0];
		int16_t* ptr = (int16_t*)&(itemPtr[1]);
		//it.endo = ptr[0] & 0x7FFF;
		it.mode = (ptr[0] & 0x8000) != 0;
		it.incr = ptr[1];
		it.hash = (uint8_t*)(itemPtr + 2);
		dataFound.push_back(it);
	}
	return callKernelSEARCH_MODE_SA();
}

// ----------------------------------------------------------------------------

bool GPUEngine::LaunchSEARCH_MODE_MX(std::vector<ITEM>& dataFound, bool spinWait)
{

	dataFound.clear();

	// Get the result
	if (spinWait) {
		CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, outputSize, cudaMemcpyDeviceToHost));
	}
	else {
		// Use cudaMemcpyAsync to avoid default spin wait of cudaMemcpy wich takes 100% CPU
		cudaEvent_t evt;
		CudaSafeCall(cudaEventCreate(&evt));
		CudaSafeCall(cudaMemcpyAsync(outputBufferPinned, outputBuffer, 4, cudaMemcpyDeviceToHost, 0));
		CudaSafeCall(cudaEventRecord(evt, 0));
		while (cudaEventQuery(evt) == cudaErrorNotReady) {
			// Sleep 1 ms to free the CPU
			Timer::SleepMillis(1);
		}
		CudaSafeCall(cudaEventDestroy(evt));
	}

	// Look for data found
	uint32_t nbFound = outputBufferPinned[0];
	if (nbFound > maxFound) {
		nbFound = maxFound;
	}

	// When can perform a standard copy, the kernel is eneded
	CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, nbFound * ITEM_SIZE_X + 4, cudaMemcpyDeviceToHost));

	for (uint32_t i = 0; i < nbFound; i++) {

		uint32_t* itemPtr = outputBufferPinned + (i * ITEM_SIZE_X32 + 1);
		uint8_t* pubkey = (uint8_t*)(itemPtr + 2);

		if (CheckBinary(pubkey, 32) > 0) {

			ITEM it;
			it.thId = itemPtr[0];
			int16_t* ptr = (int16_t*)&(itemPtr[1]);
			//it.endo = ptr[0] & 0x7FFF;
			it.mode = (ptr[0] & 0x8000) != 0;
			it.incr = ptr[1];
			it.hash = (uint8_t*)(itemPtr + 2);
			dataFound.push_back(it);
		}
	}
	return callKernelSEARCH_MODE_MX();
}

// ----------------------------------------------------------------------------

bool GPUEngine::LaunchSEARCH_MODE_SX(std::vector<ITEM>& dataFound, bool spinWait)
{

	dataFound.clear();

	// Get the result
	if (spinWait) {
		CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, outputSize, cudaMemcpyDeviceToHost));
	}
	else {
		// Use cudaMemcpyAsync to avoid default spin wait of cudaMemcpy wich takes 100% CPU
		cudaEvent_t evt;
		CudaSafeCall(cudaEventCreate(&evt));
		CudaSafeCall(cudaMemcpyAsync(outputBufferPinned, outputBuffer, 4, cudaMemcpyDeviceToHost, 0));
		CudaSafeCall(cudaEventRecord(evt, 0));
		while (cudaEventQuery(evt) == cudaErrorNotReady) {
			// Sleep 1 ms to free the CPU
			Timer::SleepMillis(1);
		}
		CudaSafeCall(cudaEventDestroy(evt));
	}

	// Look for data found
	uint32_t nbFound = outputBufferPinned[0];
	if (nbFound > maxFound) {
		nbFound = maxFound;
	}

	// When can perform a standard copy, the kernel is eneded
	CudaSafeCall(cudaMemcpy(outputBufferPinned, outputBuffer, nbFound * ITEM_SIZE_X + 4, cudaMemcpyDeviceToHost));

	for (uint32_t i = 0; i < nbFound; i++) {

		uint32_t* itemPtr = outputBufferPinned + (i * ITEM_SIZE_X32 + 1);

		ITEM it;
		it.thId = itemPtr[0];
		int16_t* ptr = (int16_t*)&(itemPtr[1]);
		//it.endo = ptr[0] & 0x7FFF;
		it.mode = (ptr[0] & 0x8000) != 0;
		it.incr = ptr[1];
		it.hash = (uint8_t*)(itemPtr + 2);
		dataFound.push_back(it);
	}
	return callKernelSEARCH_MODE_SX();
}

// ----------------------------------------------------------------------------

int GPUEngine::CheckBinary(const uint8_t* _x, int K_LENGTH)
{
	uint8_t* temp_read;
	uint64_t half, min, max, current; //, current_offset
	int64_t rcmp;
	int32_t r = 0;
	min = 0;
	current = 0;
	max = TOTAL_COUNT;
	half = TOTAL_COUNT;
	while (!r && half >= 1) {
		half = (max - min) / 2;
		temp_read = DATA + ((current + half) * K_LENGTH);
		rcmp = memcmp(_x, temp_read, K_LENGTH);
		if (rcmp == 0) {
			r = 1;  //Found!!
		}
		else {
			if (rcmp < 0) { //data < temp_read
				max = (max - half);
			}
			else { // data > temp_read
				min = (min + half);
			}
			current = min;
		}
	}
	return r;
}





