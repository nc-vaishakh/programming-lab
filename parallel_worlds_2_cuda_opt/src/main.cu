#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>

#include "CUDAInterface.hpp"
#include "CudaPipeline.hpp"
#include "EffectFilter.hpp"
#include "GreyFilter.hpp"
#include "SobelFilter.hpp"

namespace {

bool hasFlag(int argc, const char **argv, const char *flag) {
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], flag) == 0) {
			return true;
		}
	}
	return false;
}

int benchmarkIterations(int argc, const char **argv) {
	for (int i = 1; i + 1 < argc; ++i) {
		if (std::strcmp(argv[i], "--benchmark") == 0) {
			return std::max(1, std::atoi(argv[i + 1]));
		}
	}
	return 0;
}

double elapsedMilliseconds(
		const std::chrono::steady_clock::time_point &start,
		const std::chrono::steady_clock::time_point &end) {
	return std::chrono::duration<double, std::milli>(end - start).count();
}

void runBenchmark(const cv::Mat &frame, int iterations) {
	const unsigned int width = frame.cols;
	const unsigned int height = frame.rows;
	const size_t pixels = static_cast<size_t>(width) * height;

	cv::Mat legacyGrey(height, width, CV_8UC1);
	cv::Mat legacyEdge(height, width, CV_8UC1);
	cv::Mat legacyEffect(height, width, CV_8UC3);
	cv::Mat optimizedEffect(height, width, CV_8UC3);

	GreyFilter greyFilter(3, 1);
	SobelFilter sobelFilter(1, 1);
	EffectFilter effectFilter(3, 1, 3);
	CudaPipeline pipeline;

	const int warmups = 10;
	for (int i = 0; i < warmups; ++i) {
		greyFilter(frame.data, legacyGrey.data, width, height);
		sobelFilter(legacyGrey.data, legacyEdge.data, width, height, 0.5f);
		effectFilter(frame.data, legacyEdge.data, legacyEffect.data,
				width, height, 90.0f);
		pipeline.process(frame.data, nullptr, nullptr, optimizedEffect.data,
				width, height, 0.5f, 90.0f);
	}

	SAFE_CALL(cudaDeviceSynchronize());
	const auto legacyStart = std::chrono::steady_clock::now();
	for (int i = 0; i < iterations; ++i) {
		greyFilter(frame.data, legacyGrey.data, width, height);
		sobelFilter(legacyGrey.data, legacyEdge.data, width, height, 0.5f);
		effectFilter(frame.data, legacyEdge.data, legacyEffect.data,
				width, height, 90.0f);
	}
	SAFE_CALL(cudaDeviceSynchronize());
	const auto legacyEnd = std::chrono::steady_clock::now();

	const auto optimizedStart = std::chrono::steady_clock::now();
	for (int i = 0; i < iterations; ++i) {
		pipeline.process(frame.data, nullptr, nullptr, optimizedEffect.data,
				width, height, 0.5f, 90.0f);
	}
	SAFE_CALL(cudaDeviceSynchronize());
	const auto optimizedEnd = std::chrono::steady_clock::now();

	const double legacyMs =
			elapsedMilliseconds(legacyStart, legacyEnd) / iterations;
	const double optimizedMs =
			elapsedMilliseconds(optimizedStart, optimizedEnd) / iterations;
	const double speedup = legacyMs / optimizedMs;
	const double reduction = (1.0 - optimizedMs / legacyMs) * 100.0;
	const double maxDifference =
			cv::norm(legacyEffect, optimizedEffect, cv::NORM_INF);

	cv::Mat optimizedGrey(height, width, CV_8UC1);
	cv::Mat optimizedEdge(height, width, CV_8UC1);
	pipeline.process(frame.data, optimizedGrey.data, optimizedEdge.data,
			optimizedEffect.data, width, height, 0.5f, 90.0f);
	const double greyDifference =
			cv::norm(legacyGrey, optimizedGrey, cv::NORM_INF);
	const double edgeDifference =
			cv::norm(legacyEdge, optimizedEdge, cv::NORM_INF);

	const size_t legacyTransferBytes = pixels * 13;
	const size_t optimizedTransferBytes = pixels * 6;

	std::cout << std::fixed << std::setprecision(3)
			<< "Benchmark image: " << width << "x" << height << "\n"
			<< "Iterations: " << iterations << "\n"
			<< "Legacy average: " << legacyMs << " ms/frame\n"
			<< "Optimized average: " << optimizedMs << " ms/frame\n"
			<< "Speedup: " << speedup << "x\n"
			<< "Frame-time reduction: " << reduction << "%\n"
			<< "Transfer bytes/frame: " << legacyTransferBytes
			<< " -> " << optimizedTransferBytes << " ("
			<< (100.0 * (legacyTransferBytes - optimizedTransferBytes)
					/ legacyTransferBytes) << "% less)\n"
			<< "Maximum grayscale difference: " << greyDifference << "\n"
			<< "Maximum edge difference: " << edgeDifference << "\n"
			<< "Maximum output difference: " << maxDifference << "\n";
}

} // namespace

__host__ int main(int argc, const char** argv) {
	cv::VideoCapture capture(0); //0=default, -1=any camera, 1..99=your camera
	cv::Mat frame;

	bool cameraOn = capture.isOpened() && false;
	if (cameraOn) {
		if (!capture.read(frame))
			exit(3);
	} else {
		std::cerr << "No camera detected" << std::endl;
		frame = cv::imread("preview.png");
		if(frame.data == NULL)
			exit(3);
	}

	const unsigned int w = frame.cols;
	const unsigned int h = frame.rows;

	const int iterations = benchmarkIterations(argc, argv);
	if (iterations > 0) {
		runBenchmark(frame, iterations);
		return 0;
	}

	const bool showStages = hasFlag(argc, argv, "--show-stages");
	CudaPipeline pipeline;

	cv::Mat convertedFrame(h, w, CV_8UC1);
	cv::Mat edgeFrame(h, w, CV_8UC1);
	cv::Mat effectFrame(h, w, CV_8UC3);

	cv::namedWindow("preview", 0);
	cv::namedWindow("effect", 0);
	if (showStages) {
		cv::namedWindow("converted", 0);
		cv::namedWindow("edge", 0);
	}

	while (((char)cv::waitKey(10)) <= -1) {
		if (cameraOn && !capture.read(frame))
			exit(3);

		pipeline.process(frame.data,
				showStages ? convertedFrame.data : nullptr,
				showStages ? edgeFrame.data : nullptr,
				effectFrame.data, w, h, 0.5f, 90.0f);

		cv::imshow("preview", frame);
		cv::imshow("effect", effectFrame);
		if (showStages) {
			cv::imshow("converted", convertedFrame);
			cv::imshow("edge", edgeFrame);
		}
	}

	cv::destroyWindow("preview");
	cv::destroyWindow("effect");
	if (showStages) {
		cv::destroyWindow("converted");
		cv::destroyWindow("edge");
	}

	return 0;
}
