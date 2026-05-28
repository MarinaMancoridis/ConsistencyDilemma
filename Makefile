PYTHON ?= python

.PHONY: all main table_01 figure_03 figure_04 regression_01 clean

all:
	$(PYTHON) -m src.build_all

main:
	$(PYTHON) -m src.main_paper.build_all

table_01:
	$(PYTHON) -m src.main_paper.tables.table_01

figure_03:
	$(PYTHON) -m src.main_paper.figures.figure_03

figure_04:
	$(PYTHON) -m src.main_paper.figures.figure_04_tradeoff

regression_01:
	$(PYTHON) -m src.main_paper.regressions.regression_01

clean:
	rm -rf figs/main_paper/*.tex figs/main_paper/*.png figs/main_paper/*.json figs/main_paper/*.txt figs/main_paper/*.jsonl
