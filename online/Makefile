# SPDX-License-Identifier: BSD-3-Clause

APP := smartnic_ad
SRCS-y := $(wildcard src/*.c)
OBJ := $(SRCS-y:.c=.o)

PKGCONF ?= pkg-config

# Check DPDK is installed
ifneq ($(shell $(PKGCONF) --exists libdpdk && echo 0),0)
$(error "no installation of DPDK found. Set PKG_CONFIG_PATH to your DPDK pkgconfig directory.")
endif

PC_FILE := $(shell $(PKGCONF) --path libdpdk 2>/dev/null)

# XNNPACK built for aarch64 with CMake in $(XNNPACK_DIR)/build (needed by
# --model cnn). Current XNNPACK splits into several static libraries and has
# C++ parts; verified on the BF3 with XNNPACK commit 026c5e5. Same flags as
# bench/inference/Makefile.
XNNPACK_DIR   ?= $(HOME)/XNNPACK
XNNPACK_INC   ?= -I$(XNNPACK_DIR)/include -I$(XNNPACK_DIR)/build/pthreadpool-source/include
XNNPACK_LIB   ?= -L$(XNNPACK_DIR)/build -L$(XNNPACK_DIR)/build/pthreadpool \
                 -L$(XNNPACK_DIR)/build/cpuinfo -L$(XNNPACK_DIR)/build/kleidiai \
                 -Wl,--start-group -lXNNPACK -lxnnpack-microkernels-prod -lkleidiai \
                 -lpthreadpool -lcpuinfo -Wl,--end-group -lstdc++ -lpthread -lm
# `make XNN=0 ...` skips XNNPACK entirely (e.g. building without --model cnn).
XNN ?= 1

CFLAGS += -O3 -g -Wall -Wextra -Wno-unused-parameter -std=gnu11
CFLAGS += -Iinclude -Imodels
CFLAGS += $(shell $(PKGCONF) --cflags libdpdk)
CFLAGS += -mcpu=cortex-a78ae          # DPU ARM CPU
CFLAGS += -DALLOW_EXPERIMENTAL_API

LDFLAGS_SHARED = $(shell $(PKGCONF) --libs libdpdk) -lm
LDFLAGS_STATIC = $(shell $(PKGCONF) --static --libs libdpdk) -lm

ifeq ($(XNN),1)
CFLAGS += $(XNNPACK_INC) -DHAVE_XNNPACK
LDFLAGS_SHARED += $(XNNPACK_LIB)
LDFLAGS_STATIC += $(XNNPACK_LIB)
endif

# Default targets
all: shared
.PHONY: shared static perf log clean all

shared: build/$(APP)-shared
	ln -sf $(APP)-shared build/$(APP)

static: build/$(APP)-static
	ln -sf $(APP)-static build/$(APP)

build/$(APP)-shared: $(SRCS-y) Makefile $(PC_FILE) | build
	$(CC) $(CFLAGS) $(SRCS-y) -o $@ $(LDFLAGS_SHARED)

build/$(APP)-static: $(SRCS-y) Makefile $(PC_FILE) | build
	$(CC) $(CFLAGS) $(SRCS-y) -o $@ $(LDFLAGS_STATIC)

# Performance build (no logs, no debug)
perf: CFLAGS += -DAPP_ENABLE_LOGS=0 -DAPP_ENABLE_TIMING=0 -DAPP_ENABLE_CONTRACTS=0 -DNDEBUG
perf: clean shared

# Debug/log build
log: CFLAGS += -DAPP_ENABLE_LOGS=1 -DAPP_ENABLE_TIMING=1 -DAPP_ENABLE_CONTRACTS=1
log: clean shared

build:
	@mkdir -p $@

clean:
	rm -f $(OBJ)
	rm -f build/$(APP) build/$(APP)-shared build/$(APP)-static
	test -d build && rmdir -p build || true