#ifndef EFFECTFILTER_HPP_
#define EFFECTFILTER_HPP_

#include "ImageFilter.hpp"

/// Applies a color effect based on a single-channel edge image.
class EffectFilter : public ImageFilter {
protected:
	unsigned char *dEdge;
	unsigned int depthEdge;

public:
	EffectFilter(unsigned int dIn, unsigned int dEdge, unsigned int dOut) :
		ImageFilter(dIn, dOut), dEdge(nullptr), depthEdge(dEdge) {
	}

	virtual ~EffectFilter() {
		SAFE_CALL(cudaFree(dEdge));
	}

	virtual void resizeBuffers(unsigned int currWidth, unsigned int currHeight);

	void operator()(const unsigned char *input, const unsigned char *edgeInput,
			unsigned char *output, unsigned int currWidth,
			unsigned int currHeight, float threshold);
};

#endif /* EFFECTFILTER_HPP_ */
