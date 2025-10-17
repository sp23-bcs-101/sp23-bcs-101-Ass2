# Q1: Why does choosing a block size that is not a multiple of 32 (warp size) lead to underutilization of GPU hardware resources?
#   •	GPUs execute threads in groups of 32 threads (a warp).
#   •	If block size is not a multiple of 32, some threads in the last warp remain inactive (idle) → leading to wasted execution capacity.
#   •	Example: If you launch 33 threads, two warps are created (32 + 1), but in the second warp, 31 threads are idle → only 1 active thread, 31 wasted.
# Answer: Choosing a block size not divisible by 32 causes incomplete warps, leaving hardware lanes idle and reducing GPU efficiency.


# Q2: Explain how occupancy of an SM (Streaming Multiprocessor) depends on block size and threads per block.
#   •	Occupancy = Ratio of active warps on an SM to the maximum possible warps.
#   •	It depends on:
#       o	Threads per block: Too few threads → underutilization, too many → resource exhaustion (registers/shared memory).
#       o	Block size: Must balance to allow multiple blocks to reside on the same SM.
#   •	Higher occupancy → better latency hiding and throughput (but maximum occupancy ≠ always max performance).
# Answer: SM occupancy depends on how well block size and threads per block align with GPU resources (registers, shared memory, warp scheduling). Optimal block sizes maximize active warps while avoiding resource bottlenecks.


# Practical / Coding Question
# Task: Write a CUDA program (with Numba in Python) to perform image inversion.
import numpy as np
from numba import cuda
import time

# CUDA kernel for image inversion
@cuda.jit
def invert_image(input_img, output_img):
    x, y = cuda.grid(2)  # 2D grid of threads
    if x < input_img.shape[0] and y < input_img.shape[1]:
        output_img[x, y] = 255 - input_img[x, y]

# Main function
def run_inversion(img, block_size):
    output_img = np.zeros_like(img)
    
    threadsperblock = block_size
    blockspergrid_x = int(np.ceil(img.shape[0] / threadsperblock[0]))
    blockspergrid_y = int(np.ceil(img.shape[1] / threadsperblock[1]))
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    start = time.time()
    invert_image[blockspergrid, threadsperblock](img, output_img)
    cuda.synchronize()
    end = time.time()

    return output_img, end - start

# Example usage
if __name__ == "__main__":
    # Sample grayscale image (512x512)
    img = np.random.randint(0, 256, (512, 512), dtype=np.uint8)

    for block in [(8,8), (16,16), (32,32)]:
        _, exec_time = run_inversion(img, block)
        print(f"Block size {block}, Execution time: {exec_time:.6f} sec")

# Expected Result:
#   •	(8,8) → 64 threads/block → too small, more scheduling overhead.
#   •	(16,16) → 256 threads/block → balanced, usually fastest.
#   •	(32,32) → 1024 threads/block → may cause register pressure and memory contention.
# Fastest: (16,16) (256 threads/block) usually gives best balance of occupancy and efficiency.


# Analysis Question
#   Case A: 64 threads/block
#       •	Too few threads, underutilizes GPU, many warps but less parallelism.
#   Case B: 256 threads/block
#       •	Balanced, fully utilizes warp scheduling, enough blocks per SM to hide memory latency.
#   Case C: 1024 threads/block
#       •	Maximum threads, but may exceed register/shared memory limits, reducing concurrent blocks per SM → lowering occupancy.
#   Why Case B is fastest?
#       •	Case A wastes GPU resources (low occupancy).
#       •	Case C saturates resources, leaving fewer active warps.
#       •	Case B strikes the optimal balance: good occupancy + efficient resource use.

# Generic Code to auto-select block size:
def optimal_block_size(img_shape):
    max_threads = 1024  # GPU hardware limit per block
    best_size = 16  # default
    for s in [8, 16, 32]:
        if s * s <= max_threads:
            best_size = s
    return (best_size, best_size)


# Discussion Question
# Q: Why does increasing the number of threads per block not always improve performance?
#   •	Register Pressure: More threads per block → more registers used → limits number of active warps per SM.
#   •	Shared Memory Limits: Larger blocks may exceed available shared memory per SM.
#   •	Scheduling: Larger blocks may reduce the number of concurrent blocks that can be scheduled, lowering overall occupancy.
#   •	Memory Coalescing Issues: Too many threads may access memory inefficiently, slowing performance.
# Answer: Increasing threads per block can harm performance due to register exhaustion, shared memory limits, and reduced scheduling flexibility. The optimal block size balances parallelism and resource availability.
