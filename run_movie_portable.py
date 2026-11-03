"""Portable experiment/test entry point without optional serving backends."""

import sys

from per_tuple_threshold.integrations.vcache import load_estimator

if __name__ == "__main__":
    load_estimator()
    if sys.argv[1:2] == ["test"]:
        import pytest

        raise SystemExit(
            pytest.main(["tests/test_per_tuple_threshold", "-q", *sys.argv[2:]])
        )
    from per_tuple_threshold.cli import main

    main()
