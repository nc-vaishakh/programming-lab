#include "CudaPipeline.hpp"

#include <cmath>

namespace {

constexpr unsigned int BLOCK_SIZE = 8;
constexpr unsigned int SOBEL_CACHE_SIZE = BLOCK_SIZE * BLOCK_SIZE;

__global__ void pipelineGreyKernel(const unsigned char *input,
		unsigned char *grey, unsigned int width, unsigned int height) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x >= width || y >= height) {
		return;
	}

	const unsigned int pixel = x + y * width;
	const unsigned int colorPixel = pixel * 3;
	grey[pixel] = static_cast<unsigned char>(
			0.0722 * input[colorPixel]
			+ 0.7152 * input[colorPixel + 1]
			+ 0.2126 * input[colorPixel + 2]);
}

__global__ void pipelineSobelKernel(const unsigned char *input,
		unsigned char *edge, unsigned int width, unsigned int height,
		float scale) {
	__shared__ float cache[SOBEL_CACHE_SIZE];

	const unsigned int cacheX = threadIdx.x;
	const unsigned int cacheY = threadIdx.y;
	const unsigned int outputsX = blockDim.x - 2;
	const unsigned int outputsY = blockDim.y - 2;
	const unsigned int x = blockIdx.x * outputsX + cacheX;
	const unsigned int y = blockIdx.y * outputsY + cacheY;
	const unsigned int cacheIndex = cacheX + cacheY * blockDim.x;

	cache[cacheIndex] =
			(x < width && y < height) ? input[x + y * width] : 0.0f;
	__syncthreads();

	if (x >= width || y >= height) {
		return;
	}

	if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
		edge[x + y * width] = 0;
		return;
	}

	if (cacheX == 0 || cacheY == 0
			|| cacheX == blockDim.x - 1
			|| cacheY == blockDim.y - 1) {
		return;
	}

	const unsigned int stride = blockDim.x;
	const float gx =
			-cache[cacheIndex - stride - 1]
			- 2.0f * cache[cacheIndex - 1]
			- cache[cacheIndex + stride - 1]
			+ cache[cacheIndex - stride + 1]
			+ 2.0f * cache[cacheIndex + 1]
			+ cache[cacheIndex + stride + 1];
	const float gy =
			-cache[cacheIndex - stride - 1]
			- 2.0f * cache[cacheIndex - stride]
			- cache[cacheIndex - stride + 1]
			+ cache[cacheIndex + stride - 1]
			+ 2.0f * cache[cacheIndex + stride]
			+ cache[cacheIndex + stride + 1];

	edge[x + y * width] = static_cast<unsigned char>(
			scale * sqrtf(gx * gx + gy * gy));
}

__global__ void pipelineEffectKernel(const unsigned char *input,
		const unsigned char *edge, unsigned char *effect,
		unsigned int width, unsigned int height, float threshold) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x >= width || y >= height) {
		return;
	}

	const unsigned int pixel = x + y * width;
	const unsigned int colorPixel = pixel * 3;
	const float gradient = static_cast<float>(
			static_cast<signed char>(edge[pixel]));
	const float multiplier = fabsf(gradient) > threshold ? 0.5f : 1.0f;

	effect[colorPixel] =
			static_cast<unsigned char>(input[colorPixel] * multiplier);
	effect[colorPixel + 1] =
			static_cast<unsigned char>(input[colorPixel + 1] * multiplier);
	effect[colorPixel + 2] =
			static_cast<unsigned char>(input[colorPixel + 2] * multiplier);
}

} // namespace

CudaPipeline::CudaPipeline() :
		dColor(nullptr), dGrey(nullptr), dEdge(nullptr), dEffect(nullptr),
		pixelCapacity(0) {
}

CudaPipeline::~CudaPipeline() {
	SAFE_CALL(cudaFree(dColor));
	SAFE_CALL(cudaFree(dGrey));
	SAFE_CALL(cudaFree(dEdge));
	SAFE_CALL(cudaFree(dEffect));
}

void CudaPipeline::resize(unsigned int width, unsigned int height) {
	const size_t pixels = static_cast<size_t>(width) * height;
	if (pixels <= pixelCapacity) {
		return;
	}

	SAFE_CALL(cudaFree(dColor));
	SAFE_CALL(cudaFree(dGrey));
	SAFE_CALL(cudaFree(dEdge));
	SAFE_CALL(cudaFree(dEffect));

	SAFE_CALL(cudaMalloc(reinterpret_cast<void **>(&dColor), pixels * 3));
	SAFE_CALL(cudaMalloc(reinterpret_cast<void **>(&dGrey), pixels));
	SAFE_CALL(cudaMalloc(reinterpret_cast<void **>(&dEdge), pixels));
	SAFE_CALL(cudaMalloc(reinterpret_cast<void **>(&dEffect), pixels * 3));
	pixelCapacity = pixels;
}

void CudaPipeline::process(const unsigned char *input,
		unsigned char *greyOutput, unsigned char *edgeOutput,
		unsigned char *effectOutput, unsigned int width,
		unsigned int height, float sobelScale, float effectThreshold) {
	resize(width, height);

	const size_t pixels = static_cast<size_t>(width) * height;
	const dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
	const dim3 imageGrid(
			(width + threads.x - 1) / threads.x,
			(height + threads.y - 1) / threads.y);
	const dim3 sobelGrid(
			(width + (threads.x - 2) - 1) / (threads.x - 2),
			(height + (threads.y - 2) - 1) / (threads.y - 2));

	// The only mandatory host-to-device transfer.
	SAFE_CALL(cudaMemcpy(dColor, input, pixels * 3, cudaMemcpyHostToDevice));

	pipelineGreyKernel<<<imageGrid, threads>>>(
			dColor, dGrey, width, height);
	SAFE_CALL(cudaGetLastError());

	pipelineSobelKernel<<<sobelGrid, threads>>>(
			dGrey, dEdge, width, height, sobelScale);
	SAFE_CALL(cudaGetLastError());

	pipelineEffectKernel<<<imageGrid, threads>>>(
			dColor, dEdge, dEffect, width, height, effectThreshold);
	SAFE_CALL(cudaGetLastError());

	// Intermediate downloads are optional diagnostics.
	if (greyOutput != nullptr) {
		SAFE_CALL(cudaMemcpy(greyOutput, dGrey, pixels,
				cudaMemcpyDeviceToHost));
	}
	if (edgeOutput != nullptr) {
		SAFE_CALL(cudaMemcpy(edgeOutput, dEdge, pixels,
				cudaMemcpyDeviceToHost));
	}

	// The only mandatory device-to-host transfer.
	SAFE_CALL(cudaMemcpy(effectOutput, dEffect, pixels * 3,
			cudaMemcpyDeviceToHost));
}
