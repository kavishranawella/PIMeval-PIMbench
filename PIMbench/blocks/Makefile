PROJ_ROOT = ../..
include $(PROJ_ROOT)/Makefile.common

# libpimeval uses std::thread. Older Linux systems need explicit pthread linkage.
CXXFLAGS += -pthread

# GCC 8 keeps std::filesystem in a separate library. Link it when the selected
# compiler provides it; Apple Clang/libc++ does not provide or require this archive.
STDCXXFS_ARCHIVE := $(shell $(CXX) -print-file-name=libstdc++fs.a)
ifneq ($(wildcard $(STDCXXFS_ARCHIVE)),)
LDLIBS += -lstdc++fs
endif

pim_block.out: pim_block.cpp fp16_round.h $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) $(LDLIBS) -o $@
perf debug: pim_block.out
dramsim3_integ: pim_block.out
clean:
	$(RM) pim_block.out
