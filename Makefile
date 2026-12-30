CC       := gcc
CFLAGS   := -O3 -Wall -Wextra -Werror -std=c99 -fPIC -Ic_core/include
SANFLAGS := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -std=c99 -Ic_core/include
PYTHON   ?= python3

CORE     := c_core/src/fft_q15.c             c_core/src/vib_features.c             c_core/src/envelope.c             c_core/src/fault_classifier.c             c_core/src/health_rul.c
SRCS     := $(CORE) c_core/src/pdm_ffi.c
OBJS     := $(SRCS:.c=.o)
LIB      := c_core/libpdm_fft.so
TESTBIN  := c_core/test_c_core
ASANBIN  := c_core/test_c_core_asan

.PHONY: all test asan train bench visuals check-heap size clean

all: $(LIB) $(TESTBIN)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(CC) -shared -o $@ $(OBJS)

$(TESTBIN): $(CORE) c_core/tests/test_c_core.c
	$(CC) $(CFLAGS) -o $@ c_core/tests/test_c_core.c $(CORE)

$(ASANBIN): $(CORE) c_core/tests/test_c_core.c
	$(CC) $(SANFLAGS) -o $@ c_core/tests/test_c_core.c $(CORE)

test: $(TESTBIN) $(LIB)
	./$(TESTBIN)
	PYTHONPATH=. $(PYTHON) -m pytest -q tests

asan: $(ASANBIN)
	./$(ASANBIN)
	rm -f $(ASANBIN)

train: $(LIB)
	PYTHONPATH=. $(PYTHON) python/train_classifier.py

bench: $(LIB)
	PYTHONPATH=. $(PYTHON) python/run_benchmark.py

visuals: $(LIB)
	PYTHONPATH=. $(PYTHON) python/generate_visuals.py

check-heap: $(LIB)
	@! nm -u $(LIB) | grep -E '\b(malloc|calloc|realloc|free)\b' && echo "OK: 0 heap symbols in $(LIB)"
	@ldd $(LIB)

size: $(OBJS) $(LIB)
	size -A $(OBJS)

clean:
	rm -f $(OBJS) $(LIB) $(TESTBIN) $(ASANBIN)
