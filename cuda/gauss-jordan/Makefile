.PHONY: all gauss_sequential gauss_parallel test run_seq run_par clean
all:
	$(MAKE) -C .. gauss-jordan

gauss_sequential gauss_parallel:
	$(MAKE) -C .. $@

test:
	$(MAKE) -C .. check-gauss-gpu

run_seq:
	$(MAKE) -C .. run-gauss-cpu

run_par:
	$(MAKE) -C .. run-gauss-gpu

clean:
	$(MAKE) -C .. clean-gauss-jordan
