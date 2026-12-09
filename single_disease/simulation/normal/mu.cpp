#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// =============================
// 工具函数
// =============================
std::string trim(const std::string& s) {
    const std::string whitespace = " \t\n\r";
    std::size_t start = s.find_first_not_of(whitespace);
    if (start == std::string::npos) return "";
    std::size_t end = s.find_last_not_of(whitespace);
    return s.substr(start, end - start + 1);
}

std::string format_double(double value, int precision = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

std::string replace_dot_with_p(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c == '.') c = 'p';
    }
    return out;
}

double parse_sigma_input(const std::string& raw_input) {
    std::string s = trim(raw_input);
    if (s.empty()) {
        throw std::runtime_error("sigma 输入为空。");
    }

    std::size_t slash_pos = s.find('/');
    if (slash_pos != std::string::npos) {
        std::string left = trim(s.substr(0, slash_pos));
        std::string right = trim(s.substr(slash_pos + 1));

        if (left.empty() || right.empty()) {
            throw std::runtime_error("分数格式错误，请输入如 1/3 这样的形式。");
        }

        double numerator = std::stod(left);
        double denominator = std::stod(right);

        if (denominator == 0.0) {
            throw std::runtime_error("分母不能为 0。");
        }

        double sigma = numerator / denominator;
        if (sigma < 0.0) {
            throw std::runtime_error("sigma 不能小于 0。");
        }
        return sigma;
    }

    double sigma = std::stod(s);
    if (sigma < 0.0) {
        throw std::runtime_error("sigma 不能小于 0。");
    }
    return sigma;
}

std::string make_sigma_label(const std::string& sigma_input, double sigma_value) {
    std::string cleaned = trim(sigma_input);

    // 特判：用户输入 1/3 时，希望目录名固定为 0p333
    if (cleaned == "1/3") {
        return "0p333";
    }

    // 输入 0 时，目录名保留为 0
    if (sigma_value == 0.0) {
        return "0";
    }

    // 其他情况统一按解析后的数值来命名，更稳定
    return replace_dot_with_p(format_double(sigma_value, 3));
}

double compute_mean(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    double sum = std::accumulate(data.begin(), data.end(), 0.0);
    return sum / static_cast<double>(data.size());
}

double compute_std(const std::vector<double>& data, double mean) {
    if (data.empty()) return 0.0;
    double accum = 0.0;
    for (double x : data) {
        double d = x - mean;
        accum += d * d;
    }
    return std::sqrt(accum / static_cast<double>(data.size()));  // ddof=0
}

// 生成截断正态样本（支持 sigma=0）
std::vector<double> sample_truncated_normal(
    double mu, double sigma,
    double lower, double upper,
    std::size_t n,
    std::mt19937_64& rng
) {
    if (sigma < 0.0) {
        throw std::runtime_error("sigma 不能小于 0。");
    }

    // sigma = 0：退化分布，所有样本都等于 mu
    if (sigma == 0.0) {
        if (mu < lower || mu > upper) {
            throw std::runtime_error("sigma=0 时，mu 不在截断区间内。");
        }
        return std::vector<double>(n, mu);
    }

    // sigma > 0：正常拒绝采样
    std::normal_distribution<double> normal_dist(mu, sigma);
    std::vector<double> samples;
    samples.reserve(n);

    while (samples.size() < n) {
        double x = normal_dist(rng);
        if (x >= lower && x <= upper) {
            samples.push_back(x);
        }
    }
    return samples;
}

// 保存 CSV（每行一个数值）
void save_csv(const fs::path& filepath, const std::vector<double>& data) {
    std::ofstream ofs(filepath);
    if (!ofs) {
        throw std::runtime_error("无法写入文件: " + filepath.string());
    }

    ofs << std::fixed << std::setprecision(6);
    for (double x : data) {
        ofs << x << '\n';
    }
}

int main() {
    try {
        // =============================
        // 参数设置
        // =============================
        std::vector<double> mu_list;
        for (int i = 0; i <= 1; ++i) {
            mu_list.push_back(1 + i * 1);
        }

        const double L = 1.0;
        const std::size_t n = 10000;

        // 让用户输入 sigma，支持：0、0.333、1/3
        std::string sigma_input;
        std::cout << "请输入 sigma（支持 0、0.333、1/3）：";
        std::getline(std::cin, sigma_input);

        double sigma = parse_sigma_input(sigma_input);
        std::string sigma_label = make_sigma_label(sigma_input, sigma);

        std::cout << "解析后的 sigma = "
                  << std::fixed << std::setprecision(6) << sigma << std::endl;

        // =============================
        // 输出目录（带 sigma）
        // =============================
        fs::path outdir = "R0.001\scan_mu_truncnorm_sigma_" + sigma_label;
        fs::create_directories(outdir);

        std::cout << "输出目录: " << outdir.string() << std::endl;

        // 随机数引擎
        std::random_device rd;
        std::mt19937_64 rng(rd());

        // =============================
        // 主循环
        // =============================
        for (double mu : mu_list) {
            double lower = mu - L;
            double upper = mu + L;

            // 生成样本
            std::vector<double> samples =
                sample_truncated_normal(mu, sigma, lower, upper, n, rng);

            // 排序
            std::vector<double> samples_sorted = samples;
            std::sort(samples_sorted.begin(), samples_sorted.end());

            // 保存 CSV（只保留随机值）
            std::ostringstream csv_name;
            csv_name << "mu_" << std::fixed << std::setprecision(3) << mu
                     << "_range_" << std::fixed << std::setprecision(3) << lower
                     << "_" << std::fixed << std::setprecision(3) << upper
                     << ".csv";

            fs::path csv_path = outdir / csv_name.str();
            save_csv(csv_path, samples_sorted);

            // 统计
            double sample_mean = compute_mean(samples);
            double sample_std = compute_std(samples, sample_mean);

            std::cout << "mu=" << std::fixed << std::setprecision(2) << mu
                      << " | 均值=" << std::setprecision(4) << sample_mean
                      << " | std=" << std::setprecision(4) << sample_std
                      << std::endl;
        }

        std::cout << "扫描完成，CSV已纯净化（仅数值）" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "程序出错: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
