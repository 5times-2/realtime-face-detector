#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cv;
using std::cout;
using std::cerr;
using std::endl;

const int kCameraIndex = 0;
const int kFrameWidth = 1920;
const int kFrameHeight = 1080;
const Size kInputSize = Size(300, 300);
const float kConfidenceThreshold = 0.5f;
const Scalar kMeanValues = Scalar(104.0, 177.0, 123.0);

int main(int argc, char* argv[]) {
    const std::string programName = fs::path(argv[0]).filename().string();
    const fs::path executablePath = fs::absolute(fs::path(argv[0]));
    const fs::path executableDir = executablePath.parent_path();

    auto makeAbsolute = [&](const fs::path& path) {
        return path.is_absolute() ? path : fs::absolute(path);
    };

    auto fileExists = [&](const fs::path& path) {
        return fs::exists(path) && fs::is_regular_file(path);
    };

    auto printUsage = [&]() {
        cerr << "用法: " << programName << " [path/to/deploy.prototxt path/to/res10_300x300_ssd_iter_140000.caffemodel]" << endl;
        cerr << "例如: " << programName << " models/deploy.prototxt models/res10_300x300_ssd_iter_140000.caffemodel" << endl;
        cerr << "如果不提供參數，程式會在常見模型資料夾中尋找模型，例如 models/ 或 ../models/." << endl;
    };

    std::vector<fs::path> searchModelDirs = {
        fs::current_path() / "models",
        fs::current_path() / ".." / "models",
        executableDir / "models",
        executableDir / ".." / "models",
        executableDir / ".." / ".." / "models"
    };

    fs::path modelConfigurationPath;
    fs::path modelWeightsPath;
    std::vector<fs::path> triedProtoPaths;
    std::vector<fs::path> triedWeightsPaths;

    if (argc == 3) {
        modelConfigurationPath = makeAbsolute(argv[1]);
        modelWeightsPath = makeAbsolute(argv[2]);

        if (!fileExists(modelConfigurationPath) || !fileExists(modelWeightsPath)) {
            if (!fileExists(modelConfigurationPath)) {
                cerr << "找不到 prototxt 模型檔案: " << modelConfigurationPath << endl;
            }
            if (!fileExists(modelWeightsPath)) {
                cerr << "找不到 caffemodel 模型檔案: " << modelWeightsPath << endl;
            }
            cerr << endl;
            printUsage();
            return 1;
        }
    } else if (argc == 1) {
        const fs::path protoName = "deploy.prototxt";
        const fs::path weightsName = "res10_300x300_ssd_iter_140000.caffemodel";

        for (const auto& dir : searchModelDirs) {
            const fs::path candidate = makeAbsolute(dir / protoName);
            triedProtoPaths.push_back(candidate);
            if (modelConfigurationPath.empty() && fileExists(candidate)) {
                modelConfigurationPath = candidate;
            }
        }

        for (const auto& dir : searchModelDirs) {
            const fs::path candidate = makeAbsolute(dir / weightsName);
            triedWeightsPaths.push_back(candidate);
            if (modelWeightsPath.empty() && fileExists(candidate)) {
                modelWeightsPath = candidate;
            }
        }

        if (modelConfigurationPath.empty() || modelWeightsPath.empty()) {
            cerr << "模型檔案載入失敗。" << endl;

            if (modelConfigurationPath.empty()) {
                cerr << "找不到 prototxt 模型；已嘗試路徑：" << endl;
                for (const auto& path : triedProtoPaths) {
                    cerr << "  " << path << endl;
                }
            }

            if (modelWeightsPath.empty()) {
                cerr << "找不到 caffemodel 模型；已嘗試路徑：" << endl;
                for (const auto& path : triedWeightsPaths) {
                    cerr << "  " << path << endl;
                }
            }

            cerr << endl;
            printUsage();
            return 1;
        }
    } else {
        printUsage();
        return 1;
    }

    const std::string windowName = "OpenCV DNN Face Detector";
    cout << "使用 prototxt: " << modelConfigurationPath << endl;
    cout << "使用 caffemodel: " << modelWeightsPath << endl;

    cout << "Starting OpenCV DNN Face Detector..." << endl;

    cv::dnn::Net net;
    try {
        net = cv::dnn::readNet(modelWeightsPath.string(), modelConfigurationPath.string());
    } catch (const std::exception& e) {
        cerr << "Failed to load model: " << e.what() << endl;
        return 1;
    }

    VideoCapture cap(kCameraIndex);
    if (!cap.isOpened()) {
        cerr << "Cannot open webcam at index " << kCameraIndex << "." << endl;
        return 1;
    }

    cap.set(CAP_PROP_FRAME_WIDTH, kFrameWidth);
    cap.set(CAP_PROP_FRAME_HEIGHT, kFrameHeight);

    namedWindow(windowName, WINDOW_AUTOSIZE);
    cout << "Press Esc to exit, + to save a screenshot as photo.png." << endl;

    int frameIndex = 0;
    while (true) {
        Mat frame;
        cap >> frame;
        if (frame.empty()) {
            cerr << "Camera frame is empty. Exiting." << endl;
            break;
        }

        Mat inputBlob = cv::dnn::blobFromImage(frame, 1.0, kInputSize, kMeanValues, false, false);
        net.setInput(inputBlob);
        Mat detection = net.forward();

        Mat detectionMat(detection.size[2], detection.size[3], CV_32F, detection.ptr<float>());
        int detectionCount = 0;

        for (int i = 0; i < detectionMat.rows; ++i) {
            float confidence = detectionMat.at<float>(i, 2);
            if (confidence < kConfidenceThreshold)
                continue;

            int x0 = static_cast<int>(detectionMat.at<float>(i, 3) * frame.cols);
            int y0 = static_cast<int>(detectionMat.at<float>(i, 4) * frame.rows);
            int x1 = static_cast<int>(detectionMat.at<float>(i, 5) * frame.cols);
            int y1 = static_cast<int>(detectionMat.at<float>(i, 6) * frame.rows);

            x0 = std::clamp(x0, 0, frame.cols - 1);
            y0 = std::clamp(y0, 0, frame.rows - 1);
            x1 = std::clamp(x1, 0, frame.cols - 1);
            y1 = std::clamp(y1, 0, frame.rows - 1);

            Rect faceRect(Point(x0, y0), Point(x1, y1));
            Scalar boxColor(0, 255, 0);
            rectangle(frame, faceRect, boxColor, 2);

            std::string label = "Face " + std::to_string(detectionCount) + ": " + std::to_string(confidence).substr(0, 5);
            int baseLine = 0;
            Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            Point labelOrigin(x0, max(y0, labelSize.height + 5));
            rectangle(frame, Rect(labelOrigin - Point(0, labelSize.height), Size(labelSize.width, labelSize.height + baseLine)), boxColor, FILLED);
            putText(frame, label, labelOrigin, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);

            detectionCount++;
        }

        imshow(windowName, frame);

        int key = waitKey(1);
        if (key == 27) {
            break;
        } else if (key == '+' || key == 's' || key == 'S') {
            std::string filename = "photo_" + std::to_string(frameIndex) + ".png";
            if (imwrite(filename, frame)) {
                cout << "Saved screenshot: " << filename << endl;
            } else {
                cerr << "Failed to save screenshot." << endl;
            }
            frameIndex++;
        }
    }

    destroyAllWindows();
    return 0;
}
