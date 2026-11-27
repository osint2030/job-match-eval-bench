import threading
import time

import pytest

from jobmatch.parallel import pmap


def test_preserves_input_order_regardless_of_finish_order():
    def slow_first(x):
        time.sleep(0.05 if x == 0 else 0.0)
        return x * 10

    assert pmap(slow_first, range(6), workers=4) == [0, 10, 20, 30, 40, 50]


def test_sequential_when_one_worker_or_few_items():
    main = threading.current_thread()
    assert pmap(lambda x: threading.current_thread() is main, [1, 2, 3], workers=1) == [True] * 3
    assert pmap(lambda x: threading.current_thread() is main, [1], workers=8) == [True]


def test_exception_propagates():
    def boom(x):
        if x == 2:
            raise RuntimeError("bad item")
        return x

    with pytest.raises(RuntimeError, match="bad item"):
        pmap(boom, range(5), workers=3)


def test_empty_input():
    assert pmap(lambda x: x, [], workers=4) == []
