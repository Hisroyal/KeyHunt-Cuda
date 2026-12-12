#include "KeyHunt.h"
#include "GmpUtil.h"
#include "Base58.h"
#include "hash/sha256.h"
#include "hash/keccak160.h"
#include "IntGroup.h"
#include "Timer.h"
#include "hash/ripemd160.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <cassert>
#include <deque>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <memory>
#ifndef WIN64
#include <pthread.h>
#endif

//using namespace std;

Point Gn[CPU_GRP_SIZE / 2];
Point _2Gn;

// ----------------------------------------------------------------------------

KeyHunt::KeyHunt(const std::string& inputFile, int compMode, int searchMode, int coinType, bool useGpu,
	const std::string& outputFile, bool useSSE, uint32_t maxFound, uint64_t rKey,
	const std::string& rangeStart, const std::string& rangeEnd, bool& should_exit)
{
	this->compMode = compMode;
	this->useGpu = useGpu;
	this->outputFile = outputFile;
	this->useSSE = useSSE;
	this->nbGPUThread = 0;
	this->inputFile = inputFile;
	this->maxFound = maxFound;
	this->rKey = rKey;
	this->searchMode = searchMode;
	this->coinType = coinType;
	this->rangeStart.SetBase16(rangeStart.c_str());
	this->rangeEnd.SetBase16(rangeEnd.c_str());
	this->rangeDiff2.Set(&this->rangeEnd);
	this->rangeDiff2.Sub(&this->rangeStart);
	this->lastrKey = 0;
	this->endOfSearch = false;
	this->nbCPUThread = 0;
	this->nbFoundKey = 0;
	this->DATA = NULL;
	this->TOTAL_COUNT = 0;
	this->BLOOM_N = 0;
	this->bloom = NULL;

#ifdef WIN64
	ghMutex = CreateMutex(NULL, FALSE, NULL);
#else
	pthread_mutex_init(&ghMutex, NULL);
#endif

	secp = new Secp256K1();
	secp->Init();

	// load file
	FILE* wfd;
	uint64_t N = 0;

	wfd = fopen(this->inputFile.c_str(), "rb");
	if (!wfd) {
		printf("%s can not open\n", this->inputFile.c_str());
		exit(1);
	}

#ifdef WIN64
	_fseeki64(wfd, 0, SEEK_END);
	N = _ftelli64(wfd);
#else
	fseek(wfd, 0, SEEK_END);
	N = ftell(wfd);
#endif

	int K_LENGTH = 20;
	if (this->searchMode == (int)SEARCH_MODE_MX)
		K_LENGTH = 32;

	N = N / K_LENGTH;
	rewind(wfd);

	DATA = (uint8_t*)malloc(N * K_LENGTH);
	memset(DATA, 0, N * K_LENGTH);

	uint8_t* buf = (uint8_t*)malloc(K_LENGTH);;

	bloom = new Bloom(2 * N, 0.000001);

	uint64_t percent = (N - 1) / 100;
	uint64_t i = 0;
	printf("\n");
	while (i < N && !should_exit) {
		memset(buf, 0, K_LENGTH);
		memset(DATA + (i * K_LENGTH), 0, K_LENGTH);
		if (fread(buf, 1, K_LENGTH, wfd) == K_LENGTH) {
			bloom->add(buf, K_LENGTH);
			memcpy(DATA + (i * K_LENGTH), buf, K_LENGTH);
			if ((percent != 0) && i % percent == 0) {
				printf("\rLoading      : %llu %%", (i / percent));
				fflush(stdout);
			}
		}
		i++;
	}
	fclose(wfd);
	free(buf);

	if (should_exit) {
		delete secp;
		delete bloom;
		if (DATA)
			free(DATA);
		exit(0);
	}

	BLOOM_N = bloom->get_bytes();
	TOTAL_COUNT = N;
	targetCounter = i;
	if (coinType == COIN_BTC) {
		if (searchMode == (int)SEARCH_MODE_MA)
			printf("Loaded       : %s Bitcoin addresses\n", formatThousands(i).c_str());
		else if (searchMode == (int)SEARCH_MODE_MX)
			printf("Loaded       : %s Bitcoin xpoints\n", formatThousands(i).c_str());
	}
	else {
		printf("Loaded       : %s Ethereum addresses\n", formatThousands(i).c_str());
	}

	printf("\n");

	bloom->print();
	printf("\n");

	InitGenratorTable();

}

// ----------------------------------------------------------------------------

KeyHunt::KeyHunt(const std::vector<unsigned char>& hashORxpoint, int compMode, int searchMode, int coinType,
	bool useGpu, const std::string& outputFile, bool useSSE, uint32_t maxFound, uint64_t rKey,
	const std::string& rangeStart, const std::string& rangeEnd, bool& should_exit)
{
	this->compMode = compMode;
	this->useGpu = useGpu;
	this->outputFile = outputFile;
	this->useSSE = useSSE;
	this->nbGPUThread = 0;
	this->maxFound = maxFound;
	this->rKey = rKey;
	this->searchMode = searchMode;
	this->coinType = coinType;
	this->rangeStart.SetBase16(rangeStart.c_str());
	this->rangeEnd.SetBase16(rangeEnd.c_str());
	this->rangeDiff2.Set(&this->rangeEnd);
	this->rangeDiff2.Sub(&this->rangeStart);
	this->targetCounter = 1;
	this->lastrKey = 0;
	this->endOfSearch = false;
	this->nbCPUThread = 0;
	this->nbFoundKey = 0;
	this->DATA = NULL;
	this->TOTAL_COUNT = 0;
	this->BLOOM_N = 0;
	this->bloom = NULL;

#ifdef WIN64
	ghMutex = CreateMutex(NULL, FALSE, NULL);
#else
	pthread_mutex_init(&ghMutex, NULL);
#endif

	secp = new Secp256K1();
	secp->Init();

	if (this->searchMode == (int)SEARCH_MODE_SA) {
		assert(hashORxpoint.size() == 20);
		for (size_t i = 0; i < hashORxpoint.size(); i++) {
			((uint8_t*)hash160Keccak)[i] = hashORxpoint.at(i);
		}
	}
	else if (this->searchMode == (int)SEARCH_MODE_SX) {
		assert(hashORxpoint.size() == 32);
		for (size_t i = 0; i < hashORxpoint.size(); i++) {
			((uint8_t*)xpoint)[i] = hashORxpoint.at(i);
		}
	}
	printf("\n");

	InitGenratorTable();
}

// ----------------------------------------------------------------------------

void KeyHunt::InitGenratorTable()
{
	// Compute Generator table G[n] = (n+1)*G
	Point g = secp->G;
	Gn[0] = g;
	g = secp->DoubleDirect(g);
	Gn[1] = g;
	for (int i = 2; i < CPU_GRP_SIZE / 2; i++) {
		g = secp->AddDirect(g, secp->G);
		Gn[i] = g;
	}
	// _2Gn = CPU_GRP_SIZE*G
	_2Gn = secp->DoubleDirect(Gn[CPU_GRP_SIZE / 2 - 1]);

	char* ctimeBuff;
	time_t now = time(NULL);
	ctimeBuff = ctime(&now);
	printf("Start Time   : %s", ctimeBuff);

	if (rKey > 0) {
		printf("Base Key     : Randomly changes on every %llu Mkeys\n", rKey);
	}
	printf("Global start : %s (%d bit)\n", this->rangeStart.GetBase16().c_str(), this->rangeStart.GetBitLength());
	printf("Global end   : %s (%d bit)\n", this->rangeEnd.GetBase16().c_str(), this->rangeEnd.GetBitLength());
	printf("Global range : %s (%d bit)\n", this->rangeDiff2.GetBase16().c_str(), this->rangeDiff2.GetBitLength());

}

// ----------------------------------------------------------------------------

KeyHunt::~KeyHunt()
{
	delete secp;
	if ((searchMode == (int)SEARCH_MODE_MA || searchMode == (int)SEARCH_MODE_MX) && bloom)
		delete bloom;
	if (DATA)
		free(DATA);
#ifdef WIN64
	if (ghMutex) CloseHandle(ghMutex);
#else
	pthread_mutex_destroy(&ghMutex);
#endif
}

// ----------------------------------------------------------------------------

double log1(double x)
{
	// Use taylor series to approximate log(1-x)
	return -x - (x * x) / 2.0 - (x * x * x) / 3.0 - (x * x * x * x) / 4.0;
}

void KeyHunt::output(std::string addr, std::string pAddr, std::string pAddrHex, std::string pubKey)
{

#ifdef WIN64
	WaitForSingleObject(ghMutex, INFINITE);
#else
	pthread_mutex_lock(&ghMutex);
#endif

	FILE* f = stdout;
	bool needToClose = false;

	if (outputFile.length() > 0) {
		f = fopen(outputFile.c_str(), "a");
		if (f == NULL) {
			printf("Cannot open %s for writing\n", outputFile.c_str());
			f = stdout;
		}
		else {
			needToClose = true;
		}
	}

	if (!needToClose)
		printf("\n");

	fprintf(f, "PubAddress: %s\n", addr.c_str());
	fprintf(stdout, "\n=================================================================================\n");
	fprintf(stdout, "PubAddress: %s\n", addr.c_str());

	if (coinType == COIN_BTC) {
		fprintf(f, "Priv (WIF): p2pkh:%s\n", pAddr.c_str());
		fprintf(stdout, "Priv (WIF): p2pkh:%s\n", pAddr.c_str());
	}

	fprintf(f, "Priv (HEX): %s\n", pAddrHex.c_str());
	fprintf(stdout, "Priv (HEX): %s\n", pAddrHex.c_str());

	fprintf(f, "PubK (HEX): %s\n", pubKey.c_str());
	fprintf(stdout, "PubK (HEX): %s\n", pubKey.c_str());

	fprintf(f, "=================================================================================\n");
	fprintf(stdout, "=================================================================================\n");

	if (needToClose)
		fclose(f);
	fflush(stdout);

#ifdef WIN64
	ReleaseMutex(ghMutex);
#else
	pthread_mutex_unlock(&ghMutex);
#endif

}

// ----------------------------------------------------------------------------

bool KeyHunt::checkPrivKey(std::string addr, Int& key, int32_t incr, bool mode)
{
	Int k(&key), k2(&key);
	k.Add((uint64_t)incr);
	k2.Add((uint64_t)incr);
	// Check addresses
	Point p = secp->ComputePublicKey(&k);
	std::string px = p.x.GetBase16();
	std::string chkAddr = secp->GetAddress(mode, p);
	if (chkAddr != addr) {
		//Key may be the opposite one (negative zero or compressed key)
		k.Neg();
		k.Add(&secp->order);
		p = secp->ComputePublicKey(&k);
		std::string chkAddr = secp->GetAddress(mode, p);
		if (chkAddr != addr) {
			printf("\n=================================================================================\n");
			printf("Warning, wrong private key generated !\n");
			printf("  PivK :%s\n", k2.GetBase16().c_str());
			printf("  Addr :%s\n", addr.c_str());
			printf("  PubX :%s\n", px.c_str());
			printf("  PivK :%s\n", k.GetBase16().c_str());
			printf("  Check:%s\n", chkAddr.c_str());
			printf("  PubX :%s\n", p.x.GetBase16().c_str());
			printf("=================================================================================\n");
			return false;
		}
	}
	output(addr, secp->GetPrivAddress(mode, k), k.GetBase16(), secp->GetPublicKeyHex(mode, p));
	return true;
}

bool KeyHunt::checkPrivKeyETH(std::string addr, Int& key, int32_t incr)
{
	Int k(&key), k2(&key);
	k.Add((uint64_t)incr);
	k2.Add((uint64_t)incr);
	// Check addresses
	Point p = secp->ComputePublicKey(&k);
	std::string px = p.x.GetBase16();
	std::string chkAddr = secp->GetAddressETH(p);
	if (chkAddr != addr) {
		//Key may be the opposite one (negative zero or compressed key)
		k.Neg();
		k.Add(&secp->order);
		p = secp->ComputePublicKey(&k);
		std::string chkAddr = secp->GetAddressETH(p);
		if (chkAddr != addr) {
			printf("\n=================================================================================\n");
			printf("Warning, wrong private key generated !\n");
			printf("  PivK :%s\n", k2.GetBase16().c_str());
			printf("  Addr :%s\n", addr.c_str());
			printf("  PubX :%s\n", px.c_str());
			printf("  PivK :%s\n", k.GetBase16().c_str());
			printf("  Check:%s\n", chkAddr.c_str());
			printf("  PubX :%s\n", p.x.GetBase16().c_str());
			printf("=================================================================================\n");
			return false;
		}
	}
	output(addr, k.GetBase16()/*secp->GetPrivAddressETH(k)*/, k.GetBase16(), secp->GetPublicKeyHexETH(p));
	return true;
}

bool KeyHunt::checkPrivKeyX(Int& key, int32_t incr, bool mode)
{
	Int k(&key);
	k.Add((uint64_t)incr);
	Point p = secp->ComputePublicKey(&k);
	std::string addr = secp->GetAddress(mode, p);
	output(addr, secp->GetPrivAddress(mode, k), k.GetBase16(), secp->GetPublicKeyHex(mode, p));
	return true;
}

// ----------------------------------------------------------------------------

#ifdef WIN64
DWORD WINAPI _FindKeyCPU(LPVOID lpParam)
{
#else
void* _FindKeyCPU(void* lpParam)
{
#endif
	TH_PARAM* p = (TH_PARAM*)lpParam;
	p->obj->FindKeyCPU(p);
	return 0;
}

#ifdef WIN64
DWORD WINAPI _FindKeyGPU(LPVOID lpParam)
{
#else
void* _FindKeyGPU(void* lpParam)
{
#endif
	TH_PARAM* p = (TH_PARAM*)lpParam;
	p->obj->FindKeyGPU(p);
	return 0;
}

// ----------------------------------------------------------------------------

void KeyHunt::checkMultiAddresses(bool compressed, Int key, int i, Point p1)
{
	unsigned char h0[20];

	// Point
	secp->GetHash160(compressed, p1, h0);
	if (CheckBloomBinary(h0, 20) > 0) {
		std::string addr = secp->GetAddress(compressed, h0);
		if (checkPrivKey(addr, key, i, compressed)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkMultiAddressesETH(Int key, int i, Point p1)
{
	unsigned char h0[20];

	// Point
	secp->GetHashETH(p1, h0);
	if (CheckBloomBinary(h0, 20) > 0) {
		std::string addr = secp->GetAddressETH(h0);
		if (checkPrivKeyETH(addr, key, i)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkSingleAddress(bool compressed, Int key, int i, Point p1)
{
	unsigned char h0[20];

	// Point
	secp->GetHash160(compressed, p1, h0);
	if (MatchHash((uint32_t*)h0)) {
		std::string addr = secp->GetAddress(compressed, h0);
		if (checkPrivKey(addr, key, i, compressed)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkSingleAddressETH(Int key, int i, Point p1)
{
	unsigned char h0[20];

	// Point
	secp->GetHashETH(p1, h0);
	if (MatchHash((uint32_t*)h0)) {
		std::string addr = secp->GetAddressETH(h0);
		if (checkPrivKeyETH(addr, key, i)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkMultiXPoints(bool compressed, Int key, int i, Point p1)
{
	unsigned char h0[32];

	// Point
	secp->GetXBytes(compressed, p1, h0);
	if (CheckBloomBinary(h0, 32) > 0) {
		if (checkPrivKeyX(key, i, compressed)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkSingleXPoint(bool compressed, Int key, int i, Point p1)
{
	unsigned char h0[32];

	// Point
	secp->GetXBytes(compressed, p1, h0);
	if (MatchXPoint((uint32_t*)h0)) {
		if (checkPrivKeyX(key, i, compressed)) {
			nbFoundKey++;
		}
	}
}

// ----------------------------------------------------------------------------

void KeyHunt::checkMultiAddressesSSE(bool compressed, Int key, int i, Point p1, Point p2, Point p3, Point p4)
{
	unsigned char h0[20];
	unsigned char h1[20];
	unsigned char h2[20];
	unsigned char h3[20];

	// Point -------------------------------------------------------------------------
	secp->GetHash160(compressed, p1, p2, p3, p4, h0, h1, h2, h3);
	if (CheckBloomBinary(h0, 20) > 0) {
		std::string addr = secp->GetAddress(compressed, h0);
		if (checkPrivKey(addr, key, i + 0, compressed)) {
			nbFoundKey++;
		}
	}
	if (CheckBloomBinary(h1, 20) > 0) {
		std::string addr = secp->GetAddress(compressed, h1);
		if (checkPrivKey(addr, key, i + 1, compressed)) {
			nbFoundKey++;
		}
	}
	if (CheckBloomBinary(h2, 20) > 0) {
		std::string addr = secp->GetAddress(compressed, h2);
		if (checkPrivKey(addr, key, i + 2, compressed)) {
			nbFoundKey++;
		}
	}
	if (CheckBloomBinary(h3, 20) > 0) {
		std::string addr = secp->GetAddress(compressed, h3);
		if (checkPrivKey(addr, key, i + 3, compressed)) {
			nbFoundKey++;
		}
	}

}

// ----------------------------------------------------------------------------

void KeyHunt::checkSingleAddressesSSE(bool compressed, Int key, int i, Point p1, Point p2, Point p3, Point p4)
{
	unsigned char h0[20];
	unsigned char h1[20];
	unsigned char h2[20];
	unsigned char h3[20];

	// Point -------------------------------------------------------------------------
	secp->GetHash160(compressed, p1, p2, p3, p4, h0, h1, h2, h3);
	if (MatchHash((uint32_t*)h0)) {
		std::string addr = secp->GetAddress(compressed, h0);
		if (checkPrivKey(addr, key, i + 0, compressed)) {
			nbFoundKey++;
		}
	}
	if (MatchHash((uint32_t*)h1)) {
		std::string addr = secp->GetAddress(compressed, h1);
		if (checkPrivKey(addr, key, i + 1, compressed)) {
			nbFoundKey++;
		}
	}
	if (MatchHash((uint32_t*)h2)) {
		std::string addr = secp->GetAddress(compressed, h2);
		if (checkPrivKey(addr, key, i + 2, compressed)) {
			nbFoundKey++;
		}
	}
	if (MatchHash((uint32_t*)h3)) {
		std::string addr = secp->GetAddress(compressed, h3);
		if (checkPrivKey(addr, key, i + 3, compressed)) {
			nbFoundKey++;
		}
	}

}

// ----------------------------------------------------------------------------

void KeyHunt::getCPUStartingKey(Int & tRangeStart, Int & tRangeEnd, Int & key, Point & startP)
{
	if (rKey <= 0) {
		key.Set(&tRangeStart);
	}
	else {
		key.Rand(&tRangeEnd);
	}
	Int km(&key);
	km.Add((uint64_t)CPU_GRP_SIZE / 2);
	startP = secp->ComputePublicKey(&km);

}

// ----------------------------------------------------------------------------

void KeyHunt::FindKeyCPU(TH_PARAM * ph)
{

	// Global init
	int thId = ph->threadId;
	Int tRangeStart = ph->rangeStart;
	Int tRangeEnd = ph->rangeEnd;
	counters[thId] = 0;

	// CPU Thread
	IntGroup* grp = new IntGroup(CPU_GRP_SIZE / 2 + 1);

	// Group Init
	Int key;// = new Int();
	Point startP;// = new Point();
	getCPUStartingKey(tRangeStart, tRangeEnd, key, startP);

	Int* dx = new Int[CPU_GRP_SIZE / 2 + 1];
	Point* pts = new Point[CPU_GRP_SIZE];

	Int* dy = new Int();
	Int* dyn = new Int();
	Int* _s = new Int();
	Int* _p = new Int();
	Point* pp = new Point();
	Point* pn = new Point();
	grp->Set(dx);

	ph->hasStarted = true;
	ph->rKeyRequest = false;

	while (!endOfSearch) {

		if (ph->rKeyRequest) {
			getCPUStartingKey(tRangeStart, tRangeEnd, key, startP);
			ph->rKeyRequest = false;
		}

		// Fill group
		int i;
		int hLength = (CPU_GRP_SIZE / 2 - 1);

		for (i = 0; i < hLength; i++) {
			dx[i].ModSub(&Gn[i].x, &startP.x);
		}
		dx[i].ModSub(&Gn[i].x, &startP.x);  // For the first point
		dx[i + 1].ModSub(&_2Gn.x, &startP.x); // For the next center point

		// Grouped ModInv
		grp->ModInv();

		// We use the fact that P + i*G and P - i*G has the same deltax, so the same inverse
		// We compute key in the positive and negative way from the center of the group

		// center point
		pts[CPU_GRP_SIZE / 2] = startP;

		for (i = 0; i < hLength && !endOfSearch; i++) {

			*pp = startP;
			*pn = startP;

			// P = startP + i*G
			dy->ModSub(&Gn[i].y, &pp->y);

			_s->ModMulK1(dy, &dx[i]);       // s = (p2.y-p1.y)*inverse(p2.x-p1.x);
			_p->ModSquareK1(_s);            // _p = pow2(s)

			pp->x.ModNeg();
			pp->x.ModAdd(_p);
			pp->x.ModSub(&Gn[i].x);           // rx = pow2(s) - p1.x - p2.x;

			pp->y.ModSub(&Gn[i].x, &pp->x);
			pp->y.ModMulK1(_s);
			pp->y.ModSub(&Gn[i].y);           // ry = - p2.y - s*(ret.x-p2.x);

			// P = startP - i*G  , if (x,y) = i*G then (x,-y) = -i*G
			dyn->Set(&Gn[i].y);
			dyn->ModNeg();
			dyn->ModSub(&pn->y);

			_s->ModMulK1(dyn, &dx[i]);      // s = (p2.y-p1.y)*inverse(p2.x-p1.x);
			_p->ModSquareK1(_s);            // _p = pow2(s)

			pn->x.ModNeg();
			pn->x.ModAdd(_p);
			pn->x.ModSub(&Gn[i].x);          // rx = pow2(s) - p1.x - p2.x;

			pn->y.ModSub(&Gn[i].x, &pn->x);
			pn->y.ModMulK1(_s);
			pn->y.ModAdd(&Gn[i].y);          // ry = - p2.y - s*(ret.x-p2.x);

			pts[CPU_GRP_SIZE / 2 + (i + 1)] = *pp;
			pts[CPU_GRP_SIZE / 2 - (i + 1)] = *pn;

		}

		// First point (startP - (GRP_SZIE/2)*G)
		*pn = startP;
		dyn->Set(&Gn[i].y);
		dyn->ModNeg();
		dyn->ModSub(&pn->y);

		_s->ModMulK1(dyn, &dx[i]);
		_p->ModSquareK1(_s);

		pn->x.ModNeg();
		pn->x.ModAdd(_p);
		pn->x.ModSub(&Gn[i].x);

		pn->y.ModSub(&Gn[i].x, &pn->x);
		pn->y.ModMulK1(_s);
		pn->y.ModAdd(&Gn[i].y);

		pts[0] = *pn;

		// Next start point (startP + GRP_SIZE*G)
		*pp = startP;
		dy->ModSub(&_2Gn.y, &pp->y);

		_s->ModMulK1(dy, &dx[i + 1]);
		_p->ModSquareK1(_s);

		pp->x.ModNeg();
		pp->x.ModAdd(_p);
		pp->x.ModSub(&_2Gn.x);

		pp->y.ModSub(&_2Gn.x, &pp->x);
		pp->y.ModMulK1(_s);
		pp->y.ModSub(&_2Gn.y);
		startP = *pp;

		// Check addresses
		if (useSSE) {
			for (int i = 0; i < CPU_GRP_SIZE && !endOfSearch; i += 4) {
				switch (compMode) {
				case SEARCH_COMPRESSED:
					if (searchMode == (int)SEARCH_MODE_MA) {
						checkMultiAddressesSSE(true, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					else if (searchMode == (int)SEARCH_MODE_SA) {
						checkSingleAddressesSSE(true, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					break;
				case SEARCH_UNCOMPRESSED:
					if (searchMode == (int)SEARCH_MODE_MA) {
						checkMultiAddressesSSE(false, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					else if (searchMode == (int)SEARCH_MODE_SA) {
						checkSingleAddressesSSE(false, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					break;
				case SEARCH_BOTH:
					if (searchMode == (int)SEARCH_MODE_MA) {
						checkMultiAddressesSSE(true, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
						checkMultiAddressesSSE(false, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					else if (searchMode == (int)SEARCH_MODE_SA) {
						checkSingleAddressesSSE(true, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
						checkSingleAddressesSSE(false, key, i, pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
					}
					break;
				}
			}
		}
		else {
			if (coinType == COIN_BTC) {
				for (int i = 0; i < CPU_GRP_SIZE && !endOfSearch; i++) {
					switch (compMode) {
					case SEARCH_COMPRESSED:
						switch (searchMode) {
						case (int)SEARCH_MODE_MA:
							checkMultiAddresses(true, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SA:
							checkSingleAddress(true, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_MX:
							checkMultiXPoints(true, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SX:
							checkSingleXPoint(true, key, i, pts[i]);
							break;
						default:
							break;
						}
						break;
					case SEARCH_UNCOMPRESSED:
						switch (searchMode) {
						case (int)SEARCH_MODE_MA:
							checkMultiAddresses(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SA:
							checkSingleAddress(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_MX:
							checkMultiXPoints(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SX:
							checkSingleXPoint(false, key, i, pts[i]);
							break;
						default:
							break;
						}
						break;
					case SEARCH_BOTH:
						switch (searchMode) {
						case (int)SEARCH_MODE_MA:
							checkMultiAddresses(true, key, i, pts[i]);
							checkMultiAddresses(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SA:
							checkSingleAddress(true, key, i, pts[i]);
							checkSingleAddress(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_MX:
							checkMultiXPoints(true, key, i, pts[i]);
							checkMultiXPoints(false, key, i, pts[i]);
							break;
						case (int)SEARCH_MODE_SX:
							checkSingleXPoint(true, key, i, pts[i]);
							checkSingleXPoint(false, key, i, pts[i]);
							break;
						default:
							break;
						}
						break;
					}
				}
			}
			else {
				for (int i = 0; i < CPU_GRP_SIZE && !endOfSearch; i++) {
					switch (searchMode) {
					case (int)SEARCH_MODE_MA:
						checkMultiAddressesETH(key, i, pts[i]);
						break;
					case (int)SEARCH_MODE_SA:
						checkSingleAddressETH(key, i, pts[i]);
						break;
					default:
						break;
					}
				}
			}
		}
		key.Add((uint64_t)CPU_GRP_SIZE);
		counters[thId] += CPU_GRP_SIZE; // Point
	}
	ph->isRunning = false;

	delete grp;
	delete[] dx;
	delete[] pts;

	delete dy;
	delete dyn;
	delete _s;
	delete _p;
	delete pp;
	delete pn;
}

// ----------------------------------------------------------------------------

void KeyHunt::getGPUStartingKeys(Int & tRangeStart, Int & tRangeEnd, int groupSize, int nbThread, Int * keys, Point * p)
{

	Int tRangeDiff(tRangeEnd);
	Int tRangeStart2(tRangeStart);
	Int tRangeEnd2(tRangeStart);

	Int tThreads;
	tThreads.SetInt32(nbThread);
	tRangeDiff.Set(&tRangeEnd);
	tRangeDiff.Sub(&tRangeStart);
	tRangeDiff.Div(&tThreads);

	int rangeShowThreasold = 3;
	int rangeShowCounter = 0;

	for (int i = 0; i < nbThread; i++) {

		tRangeEnd2.Set(&tRangeStart2);
		tRangeEnd2.Add(&tRangeDiff);

		if (rKey <= 0)
			keys[i].Set(&tRangeStart2);
		else
			keys[i].Rand(&tRangeEnd2);

		tRangeStart2.Add(&tRangeDiff);

		Int k(keys + i);
		k.Add((uint64_t)(groupSize / 2));	// Starting key is at the middle of the group
		p[i] = secp->ComputePublicKey(&k);
	}

}

void KeyHunt::RunFastGPURange(GPUEngine* g, int thId, const Int& tRangeStart, const Int& tRangeEnd, bool& shouldExit, bool emitProgress)
{
#ifdef WITHGPU
	RunFastGPURangePipelined(g, thId, tRangeStart, tRangeEnd, shouldExit, emitProgress, nullptr, nullptr);
#endif
}

#ifdef WITHGPU
void KeyHunt::RunFastGPURangePipelined(GPUEngine* g, int thId, const Int& tRangeStart, const Int& tRangeEnd,
	bool& shouldExit, bool emitProgress,
	const FastRangePrelaunch* seedIn,
	const std::function<bool(int freeSlot, FastRangePrelaunch& seedOut)>& prelaunchNext)
{
	Int W;
	W.SetInt64((uint64_t)g->GetNbThread() * (uint64_t)g->GetFastGroupSize());

	Int totalKeys((Int*)&tRangeEnd);
	totalKeys.Sub((Int*)&tRangeStart);
	totalKeys.AddOne();

	Int orderMinusW(&secp->order);
	orderMinusW.Sub(&W);

	Int scannedKeys;
	scannedKeys.SetInt32(0);

	std::string targetAddr = secp->GetAddress(true, (unsigned char*)hash160Keccak);
	double rangeStartTick = Timer::get_tick();
	double lastProgressTick = rangeStartTick;
	uint64_t lastProgressCount = counters[thId];

	struct InFlightSlot {
		bool active;
		uint32_t numWaves;
		Int batchWaveBase;
	} inflight[2];
	inflight[0].active = false;
	inflight[1].active = false;

	auto drainSlot = [&](int s) {
		if (!inflight[s].active) return;
		g->SyncFastEvent(s);

		std::vector<Int> matches;
		g->CollectFastMatches(s, tRangeStart, tRangeEnd, inflight[s].batchWaveBase, matches);
		for (size_t mi = 0; mi < matches.size(); mi++) {
			Int& pk = matches[mi];
			if (pk.IsGreaterOrEqual((Int*)&tRangeStart) && pk.IsLowerOrEqual((Int*)&tRangeEnd)) {
				if (checkPrivKey(targetAddr, pk, 0, true)) {
					nbFoundKey++;
				}
			}
		}

		Int addKeys(&W);
		addKeys.Mult((uint64_t)inflight[s].numWaves);
		Int remKeys(&totalKeys);
		remKeys.Sub(&scannedKeys);
		if (addKeys.IsGreater(&remKeys)) {
			addKeys.Set(&remKeys);
		}
		scannedKeys.Add(&addKeys);
		counters[thId] += addKeys.bits64[0];

		if (emitProgress) {
			double now = Timer::get_tick();
			double dt = now - lastProgressTick;
			if (dt >= 2.0) {
				uint64_t deltaKeys = counters[thId] - lastProgressCount;
				double rateGks = (double)deltaKeys / (dt * 1e9);
				Int zeroInt;
				zeroInt.SetInt32(0);
				double pct = CalcPercantage(scannedKeys, zeroInt, totalKeys);
				printf("[RANGE_PROGRESS] elapsed=%.2f speed=%.4f GKey/s pct=%.2f found=%d\n",
					now - rangeStartTick, rateGks, pct, nbFoundKey);
				fflush(stdout);
				lastProgressTick = now;
				lastProgressCount = counters[thId];
			}
		}

		if (nbFoundKey >= targetCounter) {
			endOfSearch = true;
		}
		inflight[s].active = false;
	};

	const uint32_t chunkMaxWaves = 32;
	Int totalWaves;
	Int waveDone;
	int nextSlot = 0;

	if (seedIn != nullptr && seedIn->active) {
		totalWaves.Set((Int*)&seedIn->totalWaves);
		inflight[seedIn->slot & 1].active = true;
		inflight[seedIn->slot & 1].numWaves = seedIn->numWaves;
		inflight[seedIn->slot & 1].batchWaveBase.SetInt32(0);
		waveDone.SetInt64((uint64_t)seedIn->numWaves);
		nextSlot = (seedIn->slot & 1) ^ 1;
	}
	else {
		if (!g->InitFastRange(secp, tRangeStart, tRangeEnd, totalWaves)) {
			return;
		}
		waveDone.SetInt32(0);
		nextSlot = 0;
	}

	while (waveDone.IsLower(&totalWaves) && !endOfSearch && !shouldExit) {
		Int waveMinK(&W);
		waveMinK.Mult(&waveDone);
		waveMinK.Add((Int*)&tRangeStart);

		Int waveMaxK(&waveMinK);
		waveMaxK.Add(&W);
		waveMaxK.SubOne();

		bool needGuarded = waveMinK.IsLowerOrEqual(&W) || waveMaxK.IsGreaterOrEqual(&orderMinusW);
		if (needGuarded) {
			drainSlot(nextSlot ^ 1);
			drainSlot(nextSlot);
			if (endOfSearch || shouldExit) break;

			int s = nextSlot;
			nextSlot ^= 1;
			g->ResetFastMatches(s);
			inflight[s].active = true;
			inflight[s].numWaves = 1;
			inflight[s].batchWaveBase.Set(&waveDone);
			if (!g->LaunchFastWavesAsync(s, 0u, 1u, true)) break;
			g->RecordFastEvent(s);
			drainSlot(s);

			waveDone.AddOne();
			continue;
		}

		Int remWaves(&totalWaves);
		remWaves.Sub(&waveDone);
		uint32_t nWaves = chunkMaxWaves;
		if (remWaves.GetBitLength() <= 32 && remWaves.bits[0] < nWaves) {
			nWaves = remWaves.bits[0];
		}

		Int batchMaxK(&W);
		batchMaxK.Mult((uint64_t)nWaves);
		batchMaxK.Add(&waveMinK);
		batchMaxK.SubOne();
		if (batchMaxK.IsGreaterOrEqual(&orderMinusW)) {
			nWaves = 1;
		}

		if (inflight[nextSlot].active) {
			drainSlot(nextSlot);
			if (endOfSearch || shouldExit) break;
		}

		int s = nextSlot;
		nextSlot ^= 1;
		g->ResetFastMatches(s);
		inflight[s].active = true;
		inflight[s].numWaves = nWaves;
		inflight[s].batchWaveBase.Set(&waveDone);
		if (!g->LaunchFastWavesAsync(s, 0u, nWaves, false)) break;
		g->RecordFastEvent(s);

		waveDone.Add((uint64_t)nWaves);

		int other = s ^ 1;
		if (inflight[other].active && (g->QueryFastEvent(other) || g->PeekFastMatchCount(other) > 0)) {
			drainSlot(other);
		}
	}

	int otherSlot = nextSlot;
	int lastSlot = nextSlot ^ 1;
	drainSlot(otherSlot);

	bool didPrelaunch = false;
	if (!shouldExit && prelaunchNext && inflight[lastSlot].active) {
		FastRangePrelaunch nextSeed;
		nextSeed.active = false;
		if (prelaunchNext(otherSlot, nextSeed) && nextSeed.active) {
			didPrelaunch = true;
		}
	}

	drainSlot(lastSlot);
	if (!didPrelaunch) {
		g->SyncFastStream();
	}
}
#endif

// ----------------------------------------------------------------------------

void KeyHunt::FindKeyGPU(TH_PARAM * ph)
{

	bool ok = true;

#ifdef WITHGPU

	// Global init
	int thId = ph->threadId;
	Int tRangeStart = ph->rangeStart;
	Int tRangeEnd = ph->rangeEnd;

	bool ownEngine = (ph->persistentEngine == NULL);
	GPUEngine* g = ph->persistentEngine;
	if (ownEngine) {
		switch (searchMode) {
		case (int)SEARCH_MODE_MA:
		case (int)SEARCH_MODE_MX:
			g = new GPUEngine(secp, ph->gridSizeX, ph->gridSizeY, ph->gpuId, maxFound, searchMode, compMode, coinType,
				BLOOM_N, bloom->get_bits(), bloom->get_hashes(), bloom->get_bf(), DATA, TOTAL_COUNT, (rKey != 0));
			break;
		case (int)SEARCH_MODE_SA:
			g = new GPUEngine(secp, ph->gridSizeX, ph->gridSizeY, ph->gpuId, maxFound, searchMode, compMode, coinType,
				hash160Keccak, (rKey != 0));
			break;
		case (int)SEARCH_MODE_SX:
			g = new GPUEngine(secp, ph->gridSizeX, ph->gridSizeY, ph->gpuId, maxFound, searchMode, compMode, coinType,
				xpoint, (rKey != 0));
			break;
		default:
			printf("Invalid search mode format");
			ph->hasStarted = true;
			ph->isRunning = false;
			return;
		}
	}

	if (ownEngine) {
		printf("GPU          : %s\n\n", g->deviceName.c_str());
	}

	counters[thId] = 0;

	if (g->IsFastP2PKH()) {
		ph->hasStarted = true;
		ph->rKeyRequest = false;
		bool dummyStop = false;
		RunFastGPURange(g, thId, tRangeStart, tRangeEnd, dummyStop);
		if (ownEngine) {
			delete g;
		}
		ph->isRunning = false;
		return;
	}

	int nbThread = g->GetNbThread();
	Point* p = new Point[nbThread];
	Int* keys = new Int[nbThread];
	std::vector<ITEM> found;

	getGPUStartingKeys(tRangeStart, tRangeEnd, g->GetGroupSize(), nbThread, keys, p);
	ok = g->SetKeys(p);

	ph->hasStarted = true;
	ph->rKeyRequest = false;

	// GPU Thread (Legacy modes)
	while (ok && !endOfSearch) {

		if (ph->rKeyRequest) {
			getGPUStartingKeys(tRangeStart, tRangeEnd, g->GetGroupSize(), nbThread, keys, p);
			ok = g->SetKeys(p);
			ph->rKeyRequest = false;
		}

		// Call kernel
		switch (searchMode) {
		case (int)SEARCH_MODE_MA:
			ok = g->LaunchSEARCH_MODE_MA(found, false);
			for (int i = 0; i < (int)found.size() && !endOfSearch; i++) {
				ITEM it = found[i];
				if (coinType == COIN_BTC) {
					std::string addr = secp->GetAddress(it.mode, it.hash);
					if (checkPrivKey(addr, keys[it.thId], it.incr, it.mode)) {
						nbFoundKey++;
					}
				}
				else {
					std::string addr = secp->GetAddressETH(it.hash);
					if (checkPrivKeyETH(addr, keys[it.thId], it.incr)) {
						nbFoundKey++;
					}
				}
			}
			break;
		case (int)SEARCH_MODE_MX:
			ok = g->LaunchSEARCH_MODE_MX(found, false);
			for (int i = 0; i < (int)found.size() && !endOfSearch; i++) {
				ITEM it = found[i];
				if (checkPrivKeyX(keys[it.thId], it.incr, it.mode)) {
					nbFoundKey++;
				}
			}
			break;
		case (int)SEARCH_MODE_SA:
			ok = g->LaunchSEARCH_MODE_SA(found, false);
			for (int i = 0; i < (int)found.size() && !endOfSearch; i++) {
				ITEM it = found[i];
				if (coinType == COIN_BTC) {
					std::string addr = secp->GetAddress(it.mode, it.hash);
					if (checkPrivKey(addr, keys[it.thId], it.incr, it.mode)) {
						nbFoundKey++;
					}
				}
				else {
					std::string addr = secp->GetAddressETH(it.hash);
					if (checkPrivKeyETH(addr, keys[it.thId], it.incr)) {
						nbFoundKey++;
					}
				}
			}
			break;
		case (int)SEARCH_MODE_SX:
			ok = g->LaunchSEARCH_MODE_SX(found, false);
			for (int i = 0; i < (int)found.size() && !endOfSearch; i++) {
				ITEM it = found[i];
				if (checkPrivKeyX(keys[it.thId], it.incr, it.mode)) {
					nbFoundKey++;
				}
			}
			break;
		default:
			break;
		}

		if (ok) {
			for (int i = 0; i < nbThread; i++) {
				keys[i].Add((uint64_t)STEP_SIZE);
			}
			counters[thId] += (uint64_t)(STEP_SIZE)*nbThread; // Point
		}

	}

	delete[] keys;
	delete[] p;
	if (ownEngine) {
		delete g;
	}

#else
	ph->hasStarted = true;
	printf("GPU code not compiled, use -DWITHGPU when compiling.\n");
#endif

	ph->isRunning = false;

}

// ----------------------------------------------------------------------------

bool KeyHunt::isAlive(TH_PARAM * p)
{

	int total = nbCPUThread + nbGPUThread;
	for (int i = 0; i < total; i++) {
		if (p[i].isRunning)
			return true;
	}

	return false;

}

// ----------------------------------------------------------------------------

bool KeyHunt::hasStarted(TH_PARAM * p)
{

	bool hasStarted = true;
	int total = nbCPUThread + nbGPUThread;
	for (int i = 0; i < total; i++)
		hasStarted = hasStarted && p[i].hasStarted;

	return hasStarted;

}

// ----------------------------------------------------------------------------

uint64_t KeyHunt::getGPUCount()
{

	uint64_t count = 0;
	for (int i = 0; i < nbGPUThread; i++)
		count += counters[0x80L + i];
	return count;

}

// ----------------------------------------------------------------------------

uint64_t KeyHunt::getCPUCount()
{

	uint64_t count = 0;
	for (int i = 0; i < nbCPUThread; i++)
		count += counters[i];
	return count;

}

// ----------------------------------------------------------------------------

void KeyHunt::rKeyRequest(TH_PARAM * p) {

	int total = nbCPUThread + nbGPUThread;
	for (int i = 0; i < total; i++)
		p[i].rKeyRequest = true;

}
// ----------------------------------------------------------------------------

void KeyHunt::SetupRanges(uint32_t totalThreads)
{
	Int threads;
	threads.SetInt32(totalThreads);
	rangeDiff.Set(&rangeEnd);
	rangeDiff.Sub(&rangeStart);
	rangeDiff.Div(&threads);
}

// ----------------------------------------------------------------------------

void KeyHunt::Search(int nbThread, std::vector<int> gpuId, std::vector<int> gridSize, bool& should_exit)
{

	double t0;
	double t1;
	endOfSearch = false;
	nbCPUThread = nbThread;
	nbGPUThread = (useGpu ? (int)gpuId.size() : 0);
	nbFoundKey = 0;

	int totalWorkers = nbCPUThread + nbGPUThread;
	if (totalWorkers <= 0) return;

	SetupRanges(totalWorkers);

	// Exact inclusive partitioning of [rangeStart, rangeEnd] across totalWorkers (zero dropped tail keys)
	Int totalKeys(&rangeEnd);
	totalKeys.Sub(&rangeStart);
	totalKeys.AddOne();
	Int threadsInt;
	threadsInt.SetInt32(totalWorkers);
	Int remInt;
	Int chunk(&totalKeys);
	chunk.Div(&threadsInt, &remInt);
	int remCount = (int)remInt.GetInt32();
	Int curStart(&rangeStart);

	memset(counters, 0, sizeof(counters));

	if (!useGpu)
		printf("\n");

	TH_PARAM* params = new TH_PARAM[totalWorkers];
	for (int i = 0; i < totalWorkers; i++) {
		params[i].obj = this;
		params[i].isRunning = false;
		params[i].hasStarted = false;
		params[i].threadLaunched = false;
		params[i].rKeyRequest = false;
		params[i].persistentEngine = NULL;
	}

	// Launch CPU threads
	for (int i = 0; i < nbCPUThread; i++) {
		params[i].threadId = i;
		Int wSpan(&chunk);
		if (i < remCount) wSpan.AddOne();
		if (wSpan.IsZero()) {
			params[i].hasStarted = true;
			params[i].isRunning = false;
			continue;
		}
		params[i].rangeStart.Set(&curStart);
		Int wEnd(&curStart);
		wEnd.Add(&wSpan);
		wEnd.SubOne();
		params[i].rangeEnd.Set(&wEnd);
		curStart.Add(&wSpan);
		params[i].isRunning = true;
		params[i].threadLaunched = true;

#ifdef WIN64
		DWORD thread_id;
		params[i].threadHandle = CreateThread(NULL, 0, _FindKeyCPU, (void*)(params + i), 0, &thread_id);
#else
		pthread_create(&params[i].threadHandle, NULL, &_FindKeyCPU, (void*)(params + i));
#endif
	}

	// Launch GPU threads
	for (int i = 0; i < nbGPUThread; i++) {
		int idx = nbCPUThread + i;
		params[idx].threadId = 0x80L + i;
		params[idx].gpuId = gpuId[i];
		params[idx].gridSizeX = gridSize[2 * i];
		params[idx].gridSizeY = gridSize[2 * i + 1];

		Int wSpan(&chunk);
		if (idx < remCount) wSpan.AddOne();
		if (wSpan.IsZero()) {
			params[idx].hasStarted = true;
			params[idx].isRunning = false;
			continue;
		}
		params[idx].rangeStart.Set(&curStart);
		Int wEnd(&curStart);
		wEnd.Add(&wSpan);
		wEnd.SubOne();
		params[idx].rangeEnd.Set(&wEnd);
		curStart.Add(&wSpan);
		params[idx].isRunning = true;
		params[idx].threadLaunched = true;

#ifdef WIN64
		DWORD thread_id;
		params[idx].threadHandle = CreateThread(NULL, 0, _FindKeyGPU, (void*)(params + idx), 0, &thread_id);
#else
		pthread_create(&params[idx].threadHandle, NULL, &_FindKeyGPU, (void*)(params + idx));
#endif
	}

#ifndef WIN64
	setvbuf(stdout, NULL, _IONBF, 0);
#endif
	printf("\n");

	uint64_t lastCount = 0;
	uint64_t gpuCount = 0;
	uint64_t lastGPUCount = 0;

	// Key rate smoothing filter
#define FILTER_SIZE 8
	double lastkeyRate[FILTER_SIZE];
	double lastGpukeyRate[FILTER_SIZE];
	uint32_t filterPos = 0;

	double keyRate = 0.0;
	double gpuKeyRate = 0.0;
	char timeStr[256];

	memset(lastkeyRate, 0, sizeof(lastkeyRate));
	memset(lastGpukeyRate, 0, sizeof(lastkeyRate));

	// Wait that all threads have started
	while (!hasStarted(params) && !should_exit) {
		Timer::SleepMillis(10);
	}

	// Reset timer
	Timer::Init();
	t0 = Timer::get_tick();
	startTime = t0;
	Int ICount;
	double completedPerc = 0;
	uint64_t rKeyCount = 0;
	bool isFastSingleTarget = (useGpu && nbCPUThread == 0 && searchMode == (int)SEARCH_MODE_SA &&
		coinType == (int)COIN_BTC && compMode == (int)SEARCH_COMPRESSED && rKey == 0);

	while (isAlive(params)) {

		int delay = 2000;
		while (isAlive(params) && !should_exit && delay > 0) {
			Timer::SleepMillis(50);
			delay -= 50;
		}

		gpuCount = getGPUCount();
		uint64_t count = getCPUCount() + gpuCount;
		ICount.SetInt64(count);
		int completedBits = ICount.GetBitLength();
		if (rKey <= 0) {
			completedPerc = CalcPercantage(ICount, rangeStart, rangeDiff2);
		}

		t1 = Timer::get_tick();
		double dt = t1 - t0;
		if (dt <= 0.0) dt = 1e-6;
		keyRate = (double)(count - lastCount) / dt;
		gpuKeyRate = (double)(gpuCount - lastGPUCount) / dt;
		lastkeyRate[filterPos % FILTER_SIZE] = keyRate;
		lastGpukeyRate[filterPos % FILTER_SIZE] = gpuKeyRate;
		filterPos++;

		// KeyRate smoothing
		double avgKeyRate = 0.0;
		double avgGpuKeyRate = 0.0;
		uint32_t nbSample;
		for (nbSample = 0; (nbSample < FILTER_SIZE) && (nbSample < filterPos); nbSample++) {
			avgKeyRate += lastkeyRate[nbSample];
			avgGpuKeyRate += lastGpukeyRate[nbSample];
		}
		avgKeyRate /= (double)(nbSample);
		avgGpuKeyRate /= (double)(nbSample);

		if (isAlive(params)) {
			memset(timeStr, '\0', 256);
			printf("\r[%s] [CPU+GPU: %.2f Mk/s] [GPU: %.2f Mk/s] [C: %lf %%] [R: %llu] [T: %s (%d bit)] [F: %d]  ",
				toTimeStr((int)t1, timeStr),
				avgKeyRate / 1000000.0,
				avgGpuKeyRate / 1000000.0,
				completedPerc,
				rKeyCount,
				formatThousands(count).c_str(),
				completedBits,
				nbFoundKey);
			fflush(stdout);
		}
		if (rKey > 0) {
			if ((count - lastrKey) > (1000000 * rKey)) {
				rKeyRequest(params);
				lastrKey = count;
				rKeyCount++;
			}
		}

		lastCount = count;
		lastGPUCount = gpuCount;
		t0 = t1;
		if (should_exit || nbFoundKey >= targetCounter || (!isFastSingleTarget && completedPerc > 100.5))
			endOfSearch = true;
	}

	for (int i = 0; i < totalWorkers; i++) {
		if (params[i].threadLaunched) {
#ifdef WIN64
			WaitForSingleObject(params[i].threadHandle, INFINITE);
			CloseHandle(params[i].threadHandle);
#else
			pthread_join(params[i].threadHandle, NULL);
#endif
		}
	}

	delete[] params;

	}

// ----------------------------------------------------------------------------

void KeyHunt::SearchRangeStdin(std::vector<int> gpuId, std::vector<int> gridSize, bool& should_exit)
{
#ifdef WITHGPU
	nbCPUThread = 0;
	nbGPUThread = (int)gpuId.size();
	if (nbGPUThread <= 0) {
		fprintf(stderr, "Error: --range-stdin requires at least one GPU\n");
		return;
	}

	std::vector<GPUEngine*> engines(nbGPUThread, NULL);
	for (int i = 0; i < nbGPUThread; i++) {
		engines[i] = new GPUEngine(secp, gridSize[2 * i], gridSize[2 * i + 1], gpuId[i],
			maxFound, searchMode, compMode, coinType, hash160Keccak, (rKey != 0));
		printf("GPU          : %s\n", engines[i]->deviceName.c_str());
	}
	printf("\n");
	fflush(stdout);

	auto stripHexPrefix = [](std::string s) {
		if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
			return s.substr(2);
		}
		return s;
	};

	struct StdinRangeItem {
		std::string startStr;
		std::string endStr;
		Int rStart;
		Int rEnd;
	};

	struct StdinQueueState {
		std::mutex mu;
		std::condition_variable cv;
		std::deque<std::string> rawLines;
		bool eof = false;
	};
	auto qState = std::make_shared<StdinQueueState>();

	std::thread readerThread([qState]() {
		std::string line;
		while (std::getline(std::cin, line)) {
			{
				std::lock_guard<std::mutex> lk(qState->mu);
				qState->rawLines.push_back(std::move(line));
			}
			qState->cv.notify_one();
		}
		{
			std::lock_guard<std::mutex> lk(qState->mu);
			qState->eof = true;
		}
		qState->cv.notify_all();
	});

	auto tryPopRange = [&](StdinRangeItem& out, bool waitForLine) -> bool {
		while (!should_exit) {
			std::string line;
			{
				std::unique_lock<std::mutex> lk(qState->mu);
				if (qState->rawLines.empty()) {
					if (qState->eof || !waitForLine) {
						return false;
					}
					qState->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
						return !qState->rawLines.empty() || qState->eof || should_exit;
					});
					if (should_exit || (qState->rawLines.empty() && qState->eof)) {
						return false;
					}
					if (qState->rawLines.empty()) {
						continue;
					}
				}
				line = std::move(qState->rawLines.front());
				qState->rawLines.pop_front();
			}

			size_t first = line.find_first_not_of(" \t\r\n");
			if (first == std::string::npos) continue;
			size_t last = line.find_last_not_of(" \t\r\n");
			std::string trimmed = line.substr(first, last - first + 1);

			size_t colon = trimmed.find(':');
			if (colon == std::string::npos) {
				fprintf(stderr, "[RANGE_ERR] Invalid range format (expected START_HEX:END_HEX): %s\n", trimmed.c_str());
				continue;
			}

			std::string startStr = stripHexPrefix(trimmed.substr(0, colon));
			std::string endStr = stripHexPrefix(trimmed.substr(colon + 1));
			if (startStr.empty() || endStr.empty()) {
				fprintf(stderr, "[RANGE_ERR] Empty range endpoint: %s\n", trimmed.c_str());
				continue;
			}

			Int rStart, rEnd;
			rStart.SetBase16(startStr.c_str());
			rEnd.SetBase16(endStr.c_str());
			if (rStart.IsZero() || rStart.IsGreater(&rEnd)) {
				fprintf(stderr, "[RANGE_ERR] Invalid range bounds: %s\n", trimmed.c_str());
				continue;
			}

			out.startStr = std::move(startStr);
			out.endStr = std::move(endStr);
			out.rStart.Set(&rStart);
			out.rEnd.Set(&rEnd);
			return true;
		}
		return false;
	};

	const bool useFastPipeline = (nbGPUThread == 1 && engines[0]->IsFastP2PKH());
	bool hasSeeded = false;
	StdinRangeItem seededItem;
	FastRangePrelaunch seededPrelaunch;
	seededPrelaunch.active = false;
	double seededStartTick = 0.0;

	Int fastW;
	Int fastOrderMinusW;
	if (useFastPipeline) {
		fastW.SetInt64((uint64_t)engines[0]->GetNbThread() * (uint64_t)engines[0]->GetFastGroupSize());
		fastOrderMinusW.Set(&secp->order);
		fastOrderMinusW.Sub(&fastW);
	}

	auto prelaunchNextRange = [&](int freeSlot, FastRangePrelaunch& seedOut) -> bool {
		if (!useFastPipeline || should_exit) return false;
		StdinRangeItem nextItem;
		if (!tryPopRange(nextItem, false)) {
			return false;
		}

		Int nextTotalWaves;
		Point nextBaseP;
		uint32_t nextBaseIsInf = 0u;
		if (!engines[0]->ComputeFastRangeParams(secp, nextItem.rStart, nextItem.rEnd,
			nextTotalWaves, nextBaseP, nextBaseIsInf)) {
			return false;
		}

		engines[0]->ResetFastMatches(freeSlot);
		if (!engines[0]->EnqueueFastRangeInit(nextBaseP, nextBaseIsInf)) {
			return false;
		}

		Int w0MaxK(&nextItem.rStart);
		w0MaxK.Add(&fastW);
		w0MaxK.SubOne();
		bool w0Guarded = nextItem.rStart.IsLowerOrEqual(&fastW) || w0MaxK.IsGreaterOrEqual(&fastOrderMinusW);

		uint32_t nWaves = 1u;
		if (!w0Guarded) {
			nWaves = 32u;
			if (nextTotalWaves.GetBitLength() <= 32 && nextTotalWaves.bits[0] < nWaves) {
				nWaves = nextTotalWaves.bits[0];
			}
			Int batchMaxK(&fastW);
			batchMaxK.Mult((uint64_t)nWaves);
			batchMaxK.Add(&nextItem.rStart);
			batchMaxK.SubOne();
			if (batchMaxK.IsGreaterOrEqual(&fastOrderMinusW)) {
				nWaves = 1u;
			}
		}

		if (!engines[0]->LaunchFastWavesAsync(freeSlot, 0u, nWaves, w0Guarded)) {
			return false;
		}
		engines[0]->RecordFastEvent(freeSlot);

		seedOut.active = true;
		seedOut.slot = freeSlot;
		seedOut.numWaves = nWaves;
		seedOut.totalWaves.Set(&nextTotalWaves);

		seededItem.startStr = std::move(nextItem.startStr);
		seededItem.endStr = std::move(nextItem.endStr);
		seededItem.rStart.Set(&nextItem.rStart);
		seededItem.rEnd.Set(&nextItem.rEnd);
		seededPrelaunch.active = true;
		seededPrelaunch.slot = freeSlot;
		seededPrelaunch.numWaves = nWaves;
		seededPrelaunch.totalWaves.Set(&nextTotalWaves);
		hasSeeded = true;
		return true;
	};

	while (!should_exit) {
		std::string startStr, endStr;
		Int rStart, rEnd;
		FastRangePrelaunch curSeed;
		curSeed.active = false;
		double t0 = 0.0;

		if (hasSeeded) {
			startStr = std::move(seededItem.startStr);
			endStr = std::move(seededItem.endStr);
			rStart.Set(&seededItem.rStart);
			rEnd.Set(&seededItem.rEnd);
			curSeed.active = seededPrelaunch.active;
			curSeed.slot = seededPrelaunch.slot;
			curSeed.numWaves = seededPrelaunch.numWaves;
			curSeed.totalWaves.Set(&seededPrelaunch.totalWaves);
			seededPrelaunch.active = false;
			hasSeeded = false;
			t0 = seededStartTick;
		}
		else {
			StdinRangeItem curItem;
			if (!tryPopRange(curItem, true)) {
				break;
			}
			startStr = std::move(curItem.startStr);
			endStr = std::move(curItem.endStr);
			rStart.Set(&curItem.rStart);
			rEnd.Set(&curItem.rEnd);
			t0 = Timer::get_tick();
		}

		endOfSearch = false;
		nbFoundKey = 0;
		memset(counters, 0, sizeof(counters));

		if (useFastPipeline) {
			RunFastGPURangePipelined(engines[0], 0x80L, rStart, rEnd, should_exit, true,
				curSeed.active ? &curSeed : nullptr, prelaunchNextRange);
		}
		else {
			Int totalKeys(&rEnd);
			totalKeys.Sub(&rStart);
			totalKeys.AddOne();
			Int threadsInt;
			threadsInt.SetInt32(nbGPUThread);
			Int remInt;
			Int chunk(&totalKeys);
			chunk.Div(&threadsInt, &remInt);
			int remCount = (int)remInt.GetInt32();
			Int curStart(&rStart);

			TH_PARAM* params = new TH_PARAM[nbGPUThread];
			for (int i = 0; i < nbGPUThread; i++) {
				params[i].obj = this;
				params[i].threadId = 0x80L + i;
				params[i].gpuId = gpuId[i];
				params[i].gridSizeX = gridSize[2 * i];
				params[i].gridSizeY = gridSize[2 * i + 1];
				params[i].persistentEngine = engines[i];
				params[i].rKeyRequest = false;

				Int wSpan(&chunk);
				if (i < remCount) wSpan.AddOne();
				if (wSpan.IsZero()) {
					params[i].hasStarted = true;
					params[i].isRunning = false;
					params[i].threadLaunched = false;
					continue;
				}
				params[i].rangeStart.Set(&curStart);
				Int wEnd(&curStart);
				wEnd.Add(&wSpan);
				wEnd.SubOne();
				params[i].rangeEnd.Set(&wEnd);
				curStart.Add(&wSpan);
				params[i].isRunning = true;
				params[i].hasStarted = false;
				params[i].threadLaunched = true;

#ifdef WIN64
				DWORD thread_id;
				params[i].threadHandle = CreateThread(NULL, 0, _FindKeyGPU, (void*)(params + i), 0, &thread_id);
#else
				pthread_create(&params[i].threadHandle, NULL, &_FindKeyGPU, (void*)(params + i));
#endif
			}

			for (int i = 0; i < nbGPUThread; i++) {
				if (params[i].threadLaunched) {
#ifdef WIN64
					WaitForSingleObject(params[i].threadHandle, INFINITE);
					CloseHandle(params[i].threadHandle);
#else
					pthread_join(params[i].threadHandle, NULL);
#endif
				}
			}
			delete[] params;
		}

		double t1 = Timer::get_tick();
		if (hasSeeded) {
			seededStartTick = t1;
		}
		double elapsed = t1 - t0;
		if (elapsed < 1e-6) elapsed = 1e-6;
		uint64_t totalScanned = getGPUCount();
		double speedGks = (double)totalScanned / (elapsed * 1e9);

		printf("[RANGE_DONE] %s:%s elapsed=%.6f speed=%.4f found=%d\n",
			startStr.c_str(), endStr.c_str(), elapsed, speedGks, (nbFoundKey > 0) ? 1 : 0);
		fflush(stdout);
	}

	if (hasSeeded && useFastPipeline) {
		engines[0]->SyncFastStream();
	}

	bool canJoinReader = false;
	{
		std::lock_guard<std::mutex> lk(qState->mu);
		canJoinReader = qState->eof;
	}
	if (canJoinReader) {
		readerThread.join();
	}
	else {
		readerThread.detach();
	}

	for (int i = 0; i < nbGPUThread; i++) {
		delete engines[i];
	}
#else
	printf("GPU code not compiled, use -DWITHGPU when compiling.\n");
#endif
}

// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------

std::string KeyHunt::GetHex(std::vector<unsigned char> &buffer)
{
	std::string ret;

	char tmp[128];
	for (int i = 0; i < (int)buffer.size(); i++) {
		sprintf(tmp, "%02X", buffer[i]);
		ret.append(tmp);
	}
	return ret;
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

int KeyHunt::CheckBloomBinary(const uint8_t * _xx, uint32_t K_LENGTH)
{
	if (bloom->check(_xx, K_LENGTH) > 0) {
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
			rcmp = memcmp(_xx, temp_read, K_LENGTH);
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
	return 0;
}

// ----------------------------------------------------------------------------

bool KeyHunt::MatchHash(uint32_t * _h)
{
	if (_h[0] == hash160Keccak[0] &&
		_h[1] == hash160Keccak[1] &&
		_h[2] == hash160Keccak[2] &&
		_h[3] == hash160Keccak[3] &&
		_h[4] == hash160Keccak[4]) {
		return true;
	}
	else {
		return false;
	}
}

// ----------------------------------------------------------------------------

bool KeyHunt::MatchXPoint(uint32_t * _h)
{
	if (_h[0] == xpoint[0] &&
		_h[1] == xpoint[1] &&
		_h[2] == xpoint[2] &&
		_h[3] == xpoint[3] &&
		_h[4] == xpoint[4] &&
		_h[5] == xpoint[5] &&
		_h[6] == xpoint[6] &&
		_h[7] == xpoint[7]) {
		return true;
	}
	else {
		return false;
	}
}

// ----------------------------------------------------------------------------

std::string KeyHunt::formatThousands(uint64_t x)
{
	char buf[32] = "";

	sprintf(buf, "%llu", x);

	std::string s(buf);

	int len = (int)s.length();

	int numCommas = (len - 1) / 3;

	if (numCommas == 0) {
		return s;
	}

	std::string result = "";

	int count = ((len % 3) == 0) ? 0 : (3 - (len % 3));

	for (int i = 0; i < len; i++) {
		result += s[i];

		if (count++ == 2 && i < len - 1) {
			result += ",";
			count = 0;
		}
	}
	return result;
}

// ----------------------------------------------------------------------------

char* KeyHunt::toTimeStr(int sec, char* timeStr)
{
	int h, m, s;
	h = (sec / 3600);
	m = (sec - (3600 * h)) / 60;
	s = (sec - (3600 * h) - (m * 60));
	sprintf(timeStr, "%0*d:%0*d:%0*d", 2, h, 2, m, 2, s);
	return (char*)timeStr;
}

// ----------------------------------------------------------------------------

//#include <gmp.h>
//#include <gmpxx.h>
// ((input - min) * 100) / (max - min)
//double KeyHunt::GetPercantage(uint64_t v)
//{
//	//Int val(v);
//	//mpz_class x(val.GetBase16().c_str(), 16);
//	//mpz_class r(rangeStart.GetBase16().c_str(), 16);
//	//x = x - mpz_class(rangeEnd.GetBase16().c_str(), 16);
//	//x = x * 100;
//	//mpf_class y(x);
//	//y = y / mpf_class(r);
//	return 0;// y.get_d();
//}




