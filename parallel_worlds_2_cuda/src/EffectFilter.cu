#include "EffectFilter.hpp"

__global__ void effectKernel(unsigned char *inOutImg,
		const unsigned char *edgeImg, unsigned int w, unsigned int h,
		float threshold) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x >= w || y >= h) {
		return;
	}

	const unsigned int pixel = x + y * w;

	// Preserve the OpenCL implementation's signed-char interpretation.
	const float gradient = static_cast<float>(
			static_cast<signed char>(edgeImg[pixel]));

	if (fabsf(gradient) > threshold) {
		const unsigned int colorPixel = pixel * 3;
		inOutImg[colorPixel] =
				static_cast<unsigned char>(inOutImg[colorPixel] * 0.5f);
		inOutImg[colorPixel + 1] =
				static_cast<unsigned char>(inOutImg[colorPixel + 1] * 0.5f);
		inOutImg[colorPixel + 2] =
				static_cast<unsigned char>(inOutImg[colorPixel + 2] * 0.5f);
	}
}

__host__ void EffectFilter::resizeBuffers(unsigned int currWidth,
		unsigned int currHeight) {
	if (currWidth * currHeight > width * height) {
		SAFE_CALL(cudaFree(dEdge));
		SAFE_CALL(cudaMalloc(reinterpret_cast<void **>(&dEdge),
				currWidth * currHeight * depthEdge));
	}

	ImageFilter::resizeBuffers(currWidth, currHeight);
}

__host__ void EffectFilter::operator()(const unsigned char *input,
		const unsigned char *edgeInput, unsigned char *output,
		unsigned int currWidth, unsigned int currHeight, float threshold) {
	prepareBuffers(currWidth, currHeight);

	SAFE_CALL(cudaMemcpy(dOutput, reinterpret_cast<const void *>(input),
			currWidth * currHeight * depthIn, cudaMemcpyHostToDevice));
	SAFE_CALL(cudaMemcpy(dEdge, reinterpret_cast<const void *>(edgeInput),
			currWidth * currHeight * depthEdge, cudaMemcpyHostToDevice));

	effectKernel<<<grid, threads>>>(dOutput, dEdge, currWidth, currHeight,
			threshold);
	SAFE_CALL(cudaGetLastError());

	SAFE_CALL(cudaMemcpy(reinterpret_cast<void *>(output), dOutput,
			currWidth * currHeight * depthOut, cudaMemcpyDeviceToHost));
}
