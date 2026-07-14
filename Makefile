.PHONY: install demo test figures validate clean

install:
	python -m pip install -e .

demo:
	python scripts/build_demo.py
	python scripts/run_experiment.py

test:
	python -m pytest -q

figures:
	python scripts/validate_install.py

validate:
	python scripts/validate_install.py

clean:
	rm -rf outputs/demo outputs/manuscript_figures .pytest_cache
