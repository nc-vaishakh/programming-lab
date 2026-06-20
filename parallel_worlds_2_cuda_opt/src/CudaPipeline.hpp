#ifndef CUDA_PIPELINE_HPP_
#define CUDA_PIPELINE_HPP_

#include "CUDAInterface.hpp"

class CudaPipeline {
private:
	unsigned char *dColor;
	unsigned char *dGrey;
	unsigned char *dEdge;
	unsigned char *dEffect;
	size_t pixelCapacity;

	void resize(unsigned int width, unsigned int height);

public:
	CudaPipeline();
	~CudaPipeline();

	CudaPipeline(const CudaPipeline &) = delete;
	CudaPipeline &operator=(const CudaPipeline &) = delete;

	// Intermediate outputs are optional. Passing nullptr keeps them on the GPU.
	void process(const unsigned char *input, unsigned char *greyOutput,
			unsigned char *edgeOutput, unsigned char *effectOutput,
			unsigned int width, unsigned int height, float sobelScale,
			float effectThreshold);
};

#endif /* CUDA_PIPELINE_HPP_ */
