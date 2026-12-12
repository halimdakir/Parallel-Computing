.PHONY: all oddevensort_seq oddevensort_task1 oddevensort_task2 bench clean
all:
	$(MAKE) -C .. odd-even

oddevensort_seq oddevensort_task1 oddevensort_task2:
	$(MAKE) -C .. $@

bench:
	$(MAKE) -C .. bench-sort

clean:
	$(MAKE) -C .. clean-odd-even
