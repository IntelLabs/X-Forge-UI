The reference accumulates in fp32 and casts once at the end; keep the accumulator in fp32
so the comparison measures the kernel, not a rounding difference.
