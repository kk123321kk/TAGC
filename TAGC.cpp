#include<opencv2/opencv.hpp>
#include<cmath>
using namespace cv;
using namespace std;

void TAGC_enhancement(const cv::Mat& src, cv::Mat& dst) {
	CV_Assert(src.type() == CV_8UC3);
	Mat srcFloat;
	src.convertTo(srcFloat, CV_32FC3, 1.0 / 255.0);
	dst.create(src.size(), src.type());


	for (int y = 0;y < srcFloat.rows;y++) {
		const float* linePS = srcFloat.ptr<float>(y);
		uchar* linePD = dst.ptr<uchar>(y);
		for (int x = 0;x < srcFloat.cols;x++) {
			float blue = linePS[0];
			float green = linePS[1];
			float red = linePS[2];
			float L = 0.2126f * red + 0.7152f * green + 0.0722f * blue;
			float A = (blue + green + red) / 3.f;
			float Gamma = 5.0f + (0.5f - L) * (1.0f - A) - 2.0f * L;

			linePD[0] = cvRound(std::pow(blue, 2.0f / Gamma) * 255.0f);
			linePD[1] = cvRound(std::pow(green, 2.0f / Gamma) * 255.0f);
			linePD[2] = cvRound(std::pow(red, 2.0f / Gamma) * 255.0f);

			linePD += 3;
			linePS += 3;
		}
	}
}

int main()
{	
	std::vector<string> filenames;
	glob("F:\\A_JOB\\opencv\\data\\LIME_images\\imgs",filenames);
	string outdir = "F:\\A_JOB\\opencv\\data\\LIME_images\\imgs";
	for (auto filename : filenames) {
		cv::Mat src = imread(filename);
		cv::Mat dst;
		TAGC_enhancement(src, dst);

		size_t pos = filename.find_last_of("\\/");
		string nameWithExt = (pos == string::npos) ? filename : filename.substr(pos + 1);
		// 分离主文件名和扩展名
		size_t dotPos = nameWithExt.find_last_of('.');
		std::string baseName, ext;
		if (dotPos != std::string::npos) {
			baseName = nameWithExt.substr(0, dotPos);
			ext = nameWithExt.substr(dotPos);   // 包含点，如 ".png"
		}
		else {
			baseName = nameWithExt;
			ext = "";
		}
		// 添加输出后缀
		std::string outName = baseName + "_out" + ext;
		std::string savePath = outdir + "\\" + outName;
		imwrite(savePath, dst);
		cout << "已保存：" << savePath << endl;
		
	}
	return 0;
}