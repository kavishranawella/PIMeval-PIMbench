PROJ_ROOT = ../..
include $(PROJ_ROOT)/Makefile.common
pim_block.out: pim_block.cpp fp16_round.h $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@
perf debug: pim_block.out
dramsim3_integ: pim_block.out
clean:
	$(RM) pim_block.out
