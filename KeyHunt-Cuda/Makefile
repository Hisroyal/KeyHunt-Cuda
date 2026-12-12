#---------------------------------------------------------------------
# Makefile for KeyHunt-Cuda
# Supports single-arch (CCAP=86), multi-arch (CCAP=86,89,120),
# or full modern fatbin (ALL_ARCH=1). Parallel safe (make -j$(nproc)).

.PHONY: all clean

all: KeyHunt

OBJDIR = obj

ifdef gpu

OBJET = $(addprefix $(OBJDIR)/, \
        Base58.o IntGroup.o Main.o Bloom.o Random.o Timer.o Int.o \
        IntMod.o Point.o SECP256K1.o KeyHunt.o GPU/GPUGenerate.o \
        hash/ripemd160.o hash/sha256.o hash/sha512.o \
        hash/ripemd160_sse.o hash/sha256_sse.o hash/keccak160.o \
        GPU/GPUEngine.o GmpUtil.o CmdParse.o)

else

OBJET = $(addprefix $(OBJDIR)/, \
        Base58.o IntGroup.o Main.o Bloom.o Random.o Timer.o Int.o \
        IntMod.o Point.o SECP256K1.o KeyHunt.o GPU/GPUGenerate.o \
        hash/ripemd160.o hash/sha256.o hash/sha512.o \
        hash/ripemd160_sse.o hash/sha256_sse.o hash/keccak160.o \
        GmpUtil.o CmdParse.o)

endif

CXX        ?= g++
CUDA       ?= /usr/local/cuda
CXXCUDA    ?= $(CXX)
NVCC        = $(CUDA)/bin/nvcc

ifdef ALL_ARCH
CCAP       ?= 86,89,120
else
CCAP       ?= 86
endif

# Normalize CCAP list: strip dots and replace commas with spaces (e.g. "8.6,89,120" -> "86 89 120")
CCAP_LIST   = $(subst $(comma), ,$(subst .,,$(CCAP)))
comma      := ,
LAST_CCAP   = $(lastword $(CCAP_LIST))
GENCODE_FLAGS = $(foreach arch,$(CCAP_LIST),-gencode=arch=compute_$(arch),code=sm_$(arch)) \
                -gencode=arch=compute_$(LAST_CCAP),code=compute_$(LAST_CCAP)

ifdef gpu
ifdef debug
CXXFLAGS   = -DWITHGPU -m64 -mssse3 -Wno-write-strings -g -I. -I$(CUDA)/include
NVCCFLAGS  = -G -maxrregcount=0 -Xptxas -v --compile --compiler-options -fPIC -ccbin $(CXXCUDA) -m64 -g -I$(CUDA)/include $(GENCODE_FLAGS)
else
CXXFLAGS   = -DWITHGPU -m64 -mssse3 -Wno-write-strings -O3 -I. -I$(CUDA)/include
NVCCFLAGS  = -O3 -maxrregcount=0 -Xptxas -O3,-v,--warn-on-spills --compile --compiler-options -fPIC -ccbin $(CXXCUDA) -m64 -I$(CUDA)/include $(GENCODE_FLAGS)
endif
LFLAGS     = -lgmp -lpthread -L$(CUDA)/lib64 -lcudart
else
ifdef debug
CXXFLAGS   = -m64 -mssse3 -Wno-write-strings -g -I. -I$(CUDA)/include
else
CXXFLAGS   = -m64 -mssse3 -Wno-write-strings -O3 -I. -I$(CUDA)/include
endif
LFLAGS     = -lgmp -lpthread
endif

#--------------------------------------------------------------------

ifdef gpu
$(OBJDIR)/GPU/GPUEngine.o: GPU/GPUEngine.cu GPU/GPUP2PKHFast.cuh GPU/GPUCompute.h GPU/GPUMath.h GPU/GPUHash.h GPU/GPUEngine.h | $(OBJDIR)/GPU
	$(NVCC) $(NVCCFLAGS) -o $@ -c GPU/GPUEngine.cu
endif

$(OBJDIR)/GPU/%.o: GPU/%.cpp | $(OBJDIR)/GPU
	$(CXX) $(CXXFLAGS) -o $@ -c $<

$(OBJDIR)/hash/%.o: hash/%.cpp | $(OBJDIR)/hash
	$(CXX) $(CXXFLAGS) -o $@ -c $<

$(OBJDIR)/%.o: %.cpp | $(OBJDIR)
	$(CXX) $(CXXFLAGS) -o $@ -c $<

KeyHunt: $(OBJET)
	@echo Making KeyHunt...
	$(CXX) $(OBJET) $(LFLAGS) -o KeyHunt

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)/GPU:
	mkdir -p $(OBJDIR)/GPU

$(OBJDIR)/hash:
	mkdir -p $(OBJDIR)/hash

clean:
	@echo Cleaning...
	rm -rf $(OBJDIR) KeyHunt

