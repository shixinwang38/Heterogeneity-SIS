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

// =========================================================
// 基础工具函数
// =========================================================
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

    if (cleaned == "1/3") return "0p333";
    if (sigma_value == 0.0) return "0";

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
    return std::sqrt(accum / static_cast<double>(data.size()));
}

double compute_min(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    return *std::min_element(data.begin(), data.end());
}

double compute_max(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    return *std::max_element(data.begin(), data.end());
}

void print_stats(const std::string& title, const std::vector<double>& data) {
    double mean = compute_mean(data);
    double stdv = compute_std(data, mean);
    double minv = compute_min(data);
    double maxv = compute_max(data);

    std::cout << "\n" << title << "\n";
    std::cout << "count = " << data.size() << "\n";
    std::cout << std::fixed << std::setprecision(12);
    std::cout << "mean  = " << mean << "\n";
    std::cout << "std   = " << stdv << "\n";
    std::cout << "min   = " << minv << "\n";
    std::cout << "max   = " << maxv << "\n";
}

// =========================================================
// 截断正态采样
// =========================================================
std::vector<double> sample_truncated_normal(
    double mu, double sigma,
    double lower, double upper,
    std::size_t n,
    std::mt19937_64& rng
) {
    if (sigma < 0.0) {
        throw std::runtime_error("sigma 不能小于 0。");
    }

    if (sigma == 0.0) {
        if (mu < lower || mu > upper) {
            throw std::runtime_error("sigma=0 时，mu 不在截断区间内。");
        }
        return std::vector<double>(n, mu);
    }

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

// =========================================================
// 文件读写
// =========================================================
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

std::vector<double> read_csv_values(const fs::path& filepath) {
    std::ifstream ifs(filepath);
    if (!ifs) {
        throw std::runtime_error("无法读取文件: " + filepath.string());
    }

    std::vector<double> values;
    std::string line;
    while (std::getline(ifs, line)) {
        line = trim(line);
        if (line.empty()) continue;
        values.push_back(std::stod(line));
    }
    return values;
}

// =========================================================
// 统一平移校正到 target_mean
// 所有值都加同一个 shift
// =========================================================
std::vector<double> uniform_shift_to_target_mean(
    const std::vector<double>& data,
    double target_mean,
    double& applied_shift
) {
    std::vector<double> shifted = data;
    double current_mean = compute_mean(data);
    applied_shift = target_mean - current_mean;

    for (double& x : shifted) {
        x += applied_shift;
    }
    return shifted;
}

// =========================================================
// 检查是否全部在区间内
// =========================================================
bool all_within_bounds(
    const std::vector<double>& data,
    double lower,
    double upper,
    double tol = 1e-12
) {
    for (double x : data) {
        if (x < lower - tol || x > upper + tol) {
            return false;
        }
    }
    return true;
}

// =========================================================
// 基于 mu=1 基础样本平移到其他 mu
// =========================================================
std::vector<double> shift_samples(const std::vector<double>& base_samples, double shift) {
    std::vector<double> shifted(base_samples.size());
    for (std::size_t i = 0; i < base_samples.size(); ++i) {
        shifted[i] = base_samples[i] + shift;
    }
    return shifted;
}

// =========================================================
// 主程序
// =========================================================
int main() {
    try {
        // =================================================
        // 1. 目标 mu 列表
        // 可按需要修改
        // =================================================
        std::vector<double> mu_list;
        for (int i = 0; i <= 99; ++i) {
            mu_list.push_back(1.5 + i * 0.001);
        }

        // =================================================
        // 2. 基本参数
        // =================================================
        const double BASE_MU = 1.0;
        const double L = 1.0;           // 截断半宽，[mu-L, mu+L]
        const std::size_t n = 10000;

        const bool REUSE_EXISTING_MU1_FILE = true;   // 若已有 mu=1 文件，先尝试读入
        const bool FORCE_BASE_MEAN_TO_TARGET = true; // 是否把 mu=1 基础样本均值强制校正到 1
        const bool OVERWRITE_BASE_FILE = true;       // 校正成功后是否覆盖保存 mu=1 文件
        const int MAX_RETRY = 1000;                  // 超界时最多重试次数

        // =================================================
        // 3. 输入 sigma
        // =================================================
        std::string sigma_input;
        std::cout << "请输入 sigma（支持 0、0.333、1/3）：";
        std::getline(std::cin, sigma_input);

        double sigma = parse_sigma_input(sigma_input);
        std::string sigma_label = make_sigma_label(sigma_input, sigma);

        fs::path outdir = fs::path("scan_mu_truncnorm_sigma_" + sigma_label);
        fs::create_directories(outdir);

        const double base_lower = BASE_MU - L;  // 0
        const double base_upper = BASE_MU + L;  // 2

        std::ostringstream base_name;
        base_name << "mu_" << std::fixed << std::setprecision(3) << BASE_MU
                  << "_range_" << std::fixed << std::setprecision(3) << base_lower
                  << "_" << std::fixed << std::setprecision(3) << base_upper
                  << ".csv";
        fs::path base_csv_path = outdir / base_name.str();

        std::random_device rd;
        std::mt19937_64 rng(rd());

        std::vector<double> accepted_base_samples;
        bool accepted = false;

        // =================================================
        // 4. 先尝试复用已有 mu=1 文件
        // =================================================
        if (REUSE_EXISTING_MU1_FILE && fs::exists(base_csv_path)) {
            std::cout << "检测到已有 mu=1 文件，先尝试读取并校正：" << base_csv_path.string() << "\n";

            std::vector<double> old_base = read_csv_values(base_csv_path);
            if (old_base.size() != n) {
                std::cout << "已有 mu=1 文件长度不是 " << n << "，忽略旧文件，重新生成。\n";
            } else {
                print_stats("旧 mu=1 基础样本（校正前）", old_base);

                double shift = 0.0;
                std::vector<double> shifted_base = old_base;

                if (FORCE_BASE_MEAN_TO_TARGET) {
                    shifted_base = uniform_shift_to_target_mean(old_base, BASE_MU, shift);
                    std::cout << "尝试统一平移 shift = " << std::fixed << std::setprecision(12)
                              << shift << "\n";
                }

                if (all_within_bounds(shifted_base, base_lower, base_upper)) {
                    accepted_base_samples = shifted_base;
                    accepted = true;
                    std::cout << "旧文件校正后未出界，直接采用。\n";
                } else {
                    std::cout << "旧文件统一平移后出界，将重新生成 mu=1 文件。\n";
                }
            }
        }

        // =================================================
        // 5. 如果旧文件不能用，就不断重新生成，直到“统一平移后不出界”
        // =================================================
        if (!accepted) {
            for (int attempt = 1; attempt <= MAX_RETRY; ++attempt) {
                std::vector<double> base_samples = sample_truncated_normal(
                    BASE_MU, sigma, base_lower, base_upper, n, rng
                );

                double shift = 0.0;
                std::vector<double> shifted_base = base_samples;

                if (FORCE_BASE_MEAN_TO_TARGET) {
                    shifted_base = uniform_shift_to_target_mean(base_samples, BASE_MU, shift);
                }

                bool ok = all_within_bounds(shifted_base, base_lower, base_upper);

                std::cout << "尝试第 " << attempt << " 次："
                          << " 原均值 = " << std::fixed << std::setprecision(12) << compute_mean(base_samples)
                          << ", shift = " << shift
                          << ", 校正后最小值 = " << compute_min(shifted_base)
                          << ", 校正后最大值 = " << compute_max(shifted_base)
                          << (ok ? " -> 成功\n" : " -> 出界，重生成\n");

                if (ok) {
                    accepted_base_samples = shifted_base;
                    accepted = true;
                    break;
                }
            }
        }

        if (!accepted) {
            throw std::runtime_error("达到最大重试次数，仍无法得到“统一平移后不出界”的 mu=1 基础样本。");
        }

        print_stats("最终接受的 mu=1 基础样本（校正后）", accepted_base_samples);

        // 保存 mu=1 文件
        if (OVERWRITE_BASE_FILE) {
            std::vector<double> sorted_base = accepted_base_samples;
            std::sort(sorted_base.begin(), sorted_base.end());
            save_csv(base_csv_path, sorted_base);
            std::cout << "已保存 mu=1 文件：" << base_csv_path.string() << "\n";
        }

        // =================================================
        // 6. 基于校正后的 mu=1 样本，生成其他 mu 文件
        // =================================================
        for (double mu : mu_list) {
            double shift = mu - BASE_MU;
            double lower = mu - L;
            double upper = mu + L;

            std::vector<double> shifted_samples = shift_samples(accepted_base_samples, shift);

            // 保险检查
            if (!all_within_bounds(shifted_samples, lower, upper)) {
                throw std::runtime_error("生成其他 mu 文件时发生越界，请检查基础样本。");
            }

            std::vector<double> sorted_shifted = shifted_samples;
            std::sort(sorted_shifted.begin(), sorted_shifted.end());

            std::ostringstream filename;
            filename << "mu_" << std::fixed << std::setprecision(3) << mu
                     << "_range_" << std::fixed << std::setprecision(3) << lower
                     << "_" << std::fixed << std::setprecision(3) << upper
                     << ".csv";

            fs::path filepath = outdir / filename.str();
            save_csv(filepath, sorted_shifted);
        }

        std::cout << "\n全部生成完成。\n";
        std::cout << "输出目录：" << outdir.string() << "\n";

    } catch (const std::exception& e) {
        std::cerr << "\n程序出错：" << e.what() << "\n";
        return 1;
    }

    return 0;
}