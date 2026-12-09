#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ===============================
// 参数
// ===============================
const int L = 100;
const int N = L * L;

const int T_RELAX = 3000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;

const int REALIZATION = 20;
const int SAVE_INTERVAL = 1;

// 固定恢复率参数：直接修改这里即可
const double RECOVERY_RATE = 0.5;

// 输入根目录：程序会自动扫描其下所有 scan_mu_truncnorm_sigma_xxx 文件夹
const std::string input_root_dir = ".";

// 输出根目录
const std::string base_output_dir = "sis_lattice_mu_output";

// ===============================
// 工具函数
// ===============================
std::string trim(const std::string& s) {
    const char* whitespace = " \t\n\r\f\v";
    size_t start = s.find_first_not_of(whitespace);
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(whitespace);
    return s.substr(start, end - start + 1);
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> tokens;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) {
        item = trim(item);
        if (!item.empty()) tokens.push_back(item);
    }
    return tokens;
}

bool is_integer_string(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

std::string format_mu(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << mu;
    return oss.str();
}

std::string format_sigma(double sigma) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << sigma;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

double compute_mean(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    return sum / static_cast<double>(values.size());
}

double compute_std(const std::vector<double>& values, double mean_value) {
    if (values.size() <= 1) return 0.0;

    double sq_sum = 0.0;
    for (double v : values) {
        double diff = v - mean_value;
        sq_sum += diff * diff;
    }

    return std::sqrt(sq_sum / static_cast<double>(values.size() - 1));
}

// ===============================
// 构建邻居
// ===============================
std::vector<std::array<int, 4>> build_neighbors(int L) {
    std::vector<std::array<int, 4>> neighbors;
    neighbors.reserve(L * L);

    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            int up = ((i - 1 + L) % L) * L + j;
            int down = ((i + 1) % L) * L + j;
            int left = i * L + (j - 1 + L) % L;
            int right = i * L + (j + 1) % L;
            neighbors.push_back({up, down, left, right});
        }
    }
    return neighbors;
}

// ===============================
// 提取 μ
// 从文件名里提取 mu_xx.xx
// ===============================
bool extract_mu(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_(\d+\.\d+))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        mu = std::stod(match[1].str());
        return true;
    }
    return false;
}

// ===============================
// 提取 sigma
// 从目录名里提取 scan_mu_truncnorm_sigma_xxx
// 支持 0 / 1 / 0p333 / 1p500 等
// ===============================
bool extract_sigma(const std::string& folder_name, double& sigma) {
    static const std::regex pattern(R"(scan_mu_truncnorm_sigma_([0-9]+(?:p[0-9]+)?))");
    std::smatch match;
    if (!std::regex_search(folder_name, match, pattern)) return false;

    std::string sigma_str = match[1].str();
    std::replace(sigma_str.begin(), sigma_str.end(), 'p', '.');
    try {
        sigma = std::stod(sigma_str);
        return true;
    } catch (...) {
        return false;
    }
}

// ===============================
// 读取数据
// 支持每行一个数，或逗号分隔
// ===============================
std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        throw std::runtime_error("无法打开文件: " + path.string());
    }

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;

        std::vector<std::string> parts = split(line, ',');
        for (const auto& p : parts) {
            values.push_back(std::stod(p));
        }
    }
    return values;
}

// ===============================
// 扫描输入 sigma 文件夹
// 返回 [(sigma, folder_path), ...]
// ===============================
std::vector<std::pair<double, fs::path>> scan_sigma_folders(const std::string& root_dir) {
    std::vector<std::pair<double, fs::path>> sigma_folder_list;

    if (!fs::exists(root_dir)) {
        std::cerr << "输入根目录不存在: " << root_dir << std::endl;
        return sigma_folder_list;
    }

    for (const auto& entry : fs::directory_iterator(root_dir)) {
        if (!entry.is_directory()) continue;

        double sigma;
        std::string folder_name = entry.path().filename().string();
        if (!extract_sigma(folder_name, sigma)) continue;

        sigma_folder_list.push_back({sigma, entry.path()});
    }

    std::sort(sigma_folder_list.begin(), sigma_folder_list.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    return sigma_folder_list;
}

// ===============================
// 选择 sigma 文件夹
// 支持：
// 1. all
// 2. 序号：1,3,5
// 3. sigma值：0,0.333,1
// 注意：输入 "1" 会按序号处理，不按 sigma=1
// ===============================
std::vector<std::pair<double, fs::path>>
choose_sigma_folders(const std::vector<std::pair<double, fs::path>>& sigma_folder_list) {
    std::vector<std::pair<double, fs::path>> selected;

    if (sigma_folder_list.empty()) return selected;

    std::cout << "\n扫描到以下 sigma 文件夹：\n";
    for (size_t i = 0; i < sigma_folder_list.size(); ++i) {
        std::cout << std::setw(2) << (i + 1)
                  << ". sigma = " << format_sigma(sigma_folder_list[i].first)
                  << "   ->   " << sigma_folder_list[i].second.filename().string()
                  << "\n";
    }

    while (true) {
        std::cout << "\n请输入要处理的 sigma（输入 all，或输入序号/sigma值，如 1,3,5 或 0,0.333,1）：\n> ";
        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "输入为空，请重新输入。\n";
            continue;
        }

        if (selection_line == "all" || selection_line == "ALL") {
            selected = sigma_folder_list;
            break;
        }

        std::vector<std::string> tokens = split(selection_line, ',');
        std::vector<std::pair<double, fs::path>> tmp_selected;
        bool ok = true;

        for (const auto& token : tokens) {
            if (is_integer_string(token)) {
                int idx = std::stoi(token);
                if (idx >= 1 && idx <= static_cast<int>(sigma_folder_list.size())) {
                    tmp_selected.push_back(sigma_folder_list[idx - 1]);
                } else {
                    std::cout << "序号超范围: " << token << "\n";
                    ok = false;
                    break;
                }
            } else {
                try {
                    double target_sigma = std::stod(token);
                    bool found = false;
                    for (const auto& item : sigma_folder_list) {
                        if (std::abs(item.first - target_sigma) < 1e-12) {
                            tmp_selected.push_back(item);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        std::cout << "未找到 sigma = " << format_sigma(target_sigma) << "\n";
                        ok = false;
                        break;
                    }
                } catch (...) {
                    std::cout << "无法识别输入: " << token << "\n";
                    ok = false;
                    break;
                }
            }
        }

        if (ok) {
            std::sort(tmp_selected.begin(), tmp_selected.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            std::vector<std::pair<double, fs::path>> deduped;
            std::set<std::string> seen;
            for (const auto& item : tmp_selected) {
                std::string key = format_sigma(item.first);
                if (!seen.count(key)) {
                    deduped.push_back(item);
                    seen.insert(key);
                }
            }

            selected = deduped;
            break;
        }
    }

    std::cout << "\n最终选择处理的 sigma：\n";
    for (const auto& item : selected) {
        std::cout << "sigma = " << format_sigma(item.first)
                  << "   ->   " << item.second.filename().string() << "\n";
    }

    return selected;
}

// ===============================
// 扫描输入文件
// 返回 [(mu, filepath), ...]
// ===============================
std::vector<std::pair<double, fs::path>> scan_input_files(const fs::path& input_dir) {
    std::vector<std::pair<double, fs::path>> mu_file_list;

    if (!fs::exists(input_dir)) {
        std::cerr << "输入目录不存在: " << input_dir << std::endl;
        return mu_file_list;
    }

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;

        double mu;
        std::string filename = entry.path().filename().string();
        if (!extract_mu(filename, mu)) {
            std::cout << "跳过无法识别 μ 的文件: " << filename << std::endl;
            continue;
        }

        mu_file_list.push_back({mu, entry.path()});
    }

    std::sort(mu_file_list.begin(), mu_file_list.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    return mu_file_list;
}

struct SigmaMuInfo {
    double sigma;
    fs::path sigma_input_dir;
    std::vector<std::pair<double, fs::path>> mu_file_list;
};

// ===============================
// 根据已选择的 sigma，一次性扫描所有 mu 信息
// ===============================
std::vector<SigmaMuInfo> build_selected_sigma_infos(
    const std::vector<std::pair<double, fs::path>>& selected_sigma_folders
) {
    std::vector<SigmaMuInfo> infos;
    infos.reserve(selected_sigma_folders.size());

    for (const auto& item : selected_sigma_folders) {
        SigmaMuInfo info;
        info.sigma = item.first;
        info.sigma_input_dir = item.second;
        info.mu_file_list = scan_input_files(item.second);
        infos.push_back(info);
    }
    return infos;
}

std::vector<double> extract_sorted_mu_values(const std::vector<std::pair<double, fs::path>>& mu_file_list) {
    std::vector<double> mu_values;
    mu_values.reserve(mu_file_list.size());
    for (const auto& item : mu_file_list) {
        mu_values.push_back(item.first);
    }
    std::sort(mu_values.begin(), mu_values.end());
    mu_values.erase(std::unique(mu_values.begin(), mu_values.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), mu_values.end());
    return mu_values;
}

std::vector<double> compute_common_mu_values(const std::vector<SigmaMuInfo>& sigma_infos) {
    if (sigma_infos.empty()) return {};

    std::vector<double> common = extract_sorted_mu_values(sigma_infos.front().mu_file_list);
    for (size_t i = 1; i < sigma_infos.size(); ++i) {
        std::vector<double> current = extract_sorted_mu_values(sigma_infos[i].mu_file_list);
        std::vector<double> intersection;
        size_t p1 = 0, p2 = 0;
        while (p1 < common.size() && p2 < current.size()) {
            if (std::abs(common[p1] - current[p2]) < 1e-12) {
                intersection.push_back(common[p1]);
                ++p1;
                ++p2;
            } else if (common[p1] < current[p2]) {
                ++p1;
            } else {
                ++p2;
            }
        }
        common.swap(intersection);
        if (common.empty()) break;
    }
    return common;
}

std::vector<double> compute_union_mu_values(const std::vector<SigmaMuInfo>& sigma_infos) {
    std::vector<double> all_mu;
    for (const auto& info : sigma_infos) {
        for (const auto& item : info.mu_file_list) {
            all_mu.push_back(item.first);
        }
    }
    std::sort(all_mu.begin(), all_mu.end());
    all_mu.erase(std::unique(all_mu.begin(), all_mu.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), all_mu.end());
    return all_mu;
}

void print_mu_coverage_summary(const std::vector<SigmaMuInfo>& sigma_infos) {
    std::cout << "\n已选 sigma 文件夹中的 μ 文件情况：\n";
    for (const auto& info : sigma_infos) {
        std::cout << "sigma = " << format_sigma(info.sigma)
                  << "   ->   μ 文件数 = " << info.mu_file_list.size() << "\n";
    }
}


bool starts_with_ignore_case(const std::string& text_value, const std::string& prefix) {
    if (text_value.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        unsigned char c1 = static_cast<unsigned char>(text_value[i]);
        unsigned char c2 = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(c1) != std::tolower(c2)) return false;
    }
    return true;
}

bool find_mu_in_available_values(
    double target_mu,
    const std::vector<double>& displayed_mu_values,
    double& matched_mu
) {
    for (double mu_value : displayed_mu_values) {
        if (std::abs(mu_value - target_mu) < 1e-12) {
            matched_mu = mu_value;
            return true;
        }
    }
    return false;
}

bool parse_mu_range_selection(
    const std::string& selection_line,
    const std::vector<double>& displayed_mu_values,
    std::vector<double>& tmp_selected
) {
    std::string rest = trim(selection_line);
    if (starts_with_ignore_case(rest, "range")) {
        rest = trim(rest.substr(5));
    } else if (starts_with_ignore_case(rest, "r")) {
        rest = trim(rest.substr(1));
    } else {
        return false;
    }

    std::vector<std::string> parts = split(rest, ',');
    if (parts.size() != 3) {
        throw std::runtime_error("范围输入格式应为: range 起始μ,结束μ,间隔");
    }

    double mu_start = std::stod(parts[0]);
    double mu_end = std::stod(parts[1]);
    double mu_step = std::stod(parts[2]);

    if (mu_step <= 0.0) {
        throw std::runtime_error("μ 间隔必须大于 0。");
    }

    if (mu_end < mu_start) {
        throw std::runtime_error("结束 μ 不能小于起始 μ。");
    }

    tmp_selected.clear();
    const double eps = 1e-10;
    for (double mu = mu_start; mu <= mu_end + eps; mu += mu_step) {
        double matched_mu = 0.0;
        if (!find_mu_in_available_values(mu, displayed_mu_values, matched_mu)) {
            throw std::runtime_error("未找到 μ = " + format_mu(mu));
        }
        tmp_selected.push_back(matched_mu);
    }

    std::sort(tmp_selected.begin(), tmp_selected.end());
    tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), tmp_selected.end());

    return true;
}

// ===============================
// 一次性全局选择 μ
// 优先列出所有已选 sigma 共同拥有的 μ，避免处理中途重复询问
// ===============================
std::vector<double> choose_global_mu_values(const std::vector<SigmaMuInfo>& sigma_infos) {
    std::vector<double> selected_mu_values;
    if (sigma_infos.empty()) return selected_mu_values;

    print_mu_coverage_summary(sigma_infos);

    std::vector<double> common_mu_values = compute_common_mu_values(sigma_infos);
    std::vector<double> displayed_mu_values = common_mu_values;
    bool using_common_set = true;

    if (displayed_mu_values.empty()) {
        displayed_mu_values = compute_union_mu_values(sigma_infos);
        using_common_set = false;
    }

    if (displayed_mu_values.empty()) return selected_mu_values;

    if (using_common_set) {
        std::cout << "\n以下 μ 在所有已选 sigma 文件夹中都存在：\n";
    } else {
        std::cout << "\n警告：已选 sigma 文件夹没有共同的 μ。\n";
        std::cout << "下面列出的是所有 μ 的并集；若某个 sigma 缺少某个 μ，会自动跳过。\n";
    }

    for (size_t i = 0; i < displayed_mu_values.size(); ++i) {
        std::cout << std::setw(2) << (i + 1)
                  << ". μ = " << format_mu(displayed_mu_values[i]) << "\n";
    }

    while (true) {
        std::cout << "\n请输入要处理的 μ（输入 all；或输入序号/μ值，如 1,3,5 或 1.400,1.402；\n"
                     << "也可输入范围，如 range 1.400,1.500,0.005）：\n> ";
        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "输入为空，请重新输入。\n";
            continue;
        }

        if (selection_line == "all" || selection_line == "ALL") {
            selected_mu_values = displayed_mu_values;
            break;
        }

        std::vector<double> tmp_selected;
        bool ok = true;

        try {
            if (!parse_mu_range_selection(selection_line, displayed_mu_values, tmp_selected)) {
                std::vector<std::string> tokens = split(selection_line, ',');
                for (const auto& token : tokens) {
                    if (is_integer_string(token)) {
                        int idx = std::stoi(token);
                        if (idx >= 1 && idx <= static_cast<int>(displayed_mu_values.size())) {
                            tmp_selected.push_back(displayed_mu_values[idx - 1]);
                        } else {
                            std::cout << "序号超范围: " << token << "\n";
                            ok = false;
                            break;
                        }
                    } else {
                        double target_mu = std::stod(token);
                        double matched_mu = 0.0;
                        if (find_mu_in_available_values(target_mu, displayed_mu_values, matched_mu)) {
                            tmp_selected.push_back(matched_mu);
                        } else {
                            std::cout << "未找到 μ = " << format_mu(target_mu) << "\n";
                            ok = false;
                            break;
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (ok) {
            std::sort(tmp_selected.begin(), tmp_selected.end());
            tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-12;
            }), tmp_selected.end());

            selected_mu_values = tmp_selected;
            break;
        }
    }

    std::cout << "\n最终统一处理的 μ：\n";
    for (double mu_value : selected_mu_values) {
        std::cout << "μ = " << format_mu(mu_value) << "\n";
    }

    return selected_mu_values;
}

std::vector<std::pair<double, fs::path>> filter_mu_files_by_selected_values(
    const std::vector<std::pair<double, fs::path>>& mu_file_list,
    const std::vector<double>& selected_mu_values
) {
    std::vector<std::pair<double, fs::path>> selected_files;
    for (double target_mu : selected_mu_values) {
        for (const auto& item : mu_file_list) {
            if (std::abs(item.first - target_mu) < 1e-12) {
                selected_files.push_back(item);
                break;
            }
        }
    }
    return selected_files;
}

void print_missing_mu_for_sigma(
    double sigma,
    const std::vector<std::pair<double, fs::path>>& mu_file_list,
    const std::vector<double>& selected_mu_values
) {
    std::vector<double> missing_mu_values;
    for (double target_mu : selected_mu_values) {
        bool found = false;
        for (const auto& item : mu_file_list) {
            if (std::abs(item.first - target_mu) < 1e-12) {
                found = true;
                break;
            }
        }
        if (!found) missing_mu_values.push_back(target_mu);
    }

    if (!missing_mu_values.empty()) {
        std::cout << "[sigma = " << format_sigma(sigma) << "] 缺少以下 μ，将自动跳过： ";
        for (size_t i = 0; i < missing_mu_values.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << format_mu(missing_mu_values[i]);
        }
        std::cout << "\n";
    }
}

// ===============================
// 仿真结果结构体
// ===============================
struct SimulationResult {
    double overall_avg_rho = std::numeric_limits<double>::quiet_NaN();
    double overall_std_rho_all_points = std::numeric_limits<double>::quiet_NaN();
    double mean_std_rho_over_realizations = std::numeric_limits<double>::quiet_NaN();
    double std_avg_rho_across_realizations = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> realization_avg_rho;
    std::vector<double> realization_std_rho;
};

// ===============================
// 仿真函数
// ===============================
SimulationResult run_simulation(
    const std::vector<double>& R_values,
    double mu,
    double recovery_rate,
    std::ofstream& fout_timeseries,
    std::ofstream& fout_avg_each_realization,
    int file_idx,
    int total_files,
    const std::vector<std::array<int, 4>>& neighbors,
    std::mt19937_64& rng,
    double sigma
) {
    std::vector<double> rho_collect_all;
    rho_collect_all.reserve(static_cast<size_t>(T_MEASURE) * REALIZATION);

    SimulationResult result;
    result.realization_avg_rho.reserve(REALIZATION);
    result.realization_std_rho.reserve(REALIZATION);

    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> rand_node(0, N - 1);

    for (int r_id = 0; r_id < REALIZATION; ++r_id) {
        std::cout << "[sigma=" << format_sigma(sigma) << "] [" << file_idx << "/" << total_files
                  << "] μ=" << format_mu(mu)
                  << " | realization " << (r_id + 1) << "/" << REALIZATION << "\n";

        std::vector<double> R_perm = R_values;
        std::shuffle(R_perm.begin(), R_perm.end(), rng);

        std::vector<double> lambdas(N);
        for (int i = 0; i < N; ++i) {
            lambdas[i] = R_perm[i] * recovery_rate / 4.0;
        }

        std::vector<unsigned char> state(N, 1);
        std::vector<unsigned char> new_infected_flag(N, 0);
        std::vector<unsigned char> new_state(N, 0);
        std::vector<double> rho_collect_one;
        rho_collect_one.reserve(T_MEASURE);

        for (int t = 0; t < T_MAX; ++t) {
            if (t % 10000 == 0) {
                double progress = 100.0 * static_cast<double>(t) / static_cast<double>(T_MAX);
                std::cout << "    step " << t << "/" << T_MAX
                          << " (" << std::fixed << std::setprecision(1) << progress << "%)\n";
            }

            int infected_count = 0;
            for (int i = 0; i < N; ++i) infected_count += state[i];

            if (infected_count == 0) {
                state[rand_node(rng)] = 1;
            }

            std::fill(new_infected_flag.begin(), new_infected_flag.end(), 0);

            for (int i = 0; i < N; ++i) {
                if (state[i] == 0) {
                    int infected_neighbors = 0;
                    infected_neighbors += state[neighbors[i][0]];
                    infected_neighbors += state[neighbors[i][1]];
                    infected_neighbors += state[neighbors[i][2]];
                    infected_neighbors += state[neighbors[i][3]];

                    if (infected_neighbors > 0) {
                        double prob = 1.0 - std::pow(1.0 - lambdas[i], infected_neighbors);
                        if (uni01(rng) < prob) new_infected_flag[i] = 1;
                    }
                }
            }

            std::fill(new_state.begin(), new_state.end(), 0);
            for (int i = 0; i < N; ++i) {
                if (state[i] == 1) {
                    if (uni01(rng) >= recovery_rate) {
                        new_state[i] = 1;
                    }
                }
                if (new_infected_flag[i] == 1) {
                    new_state[i] = 1;
                }
            }
            state.swap(new_state);

            int infected_now = 0;
            for (int i = 0; i < N; ++i) infected_now += state[i];
            double rho = static_cast<double>(infected_now) / static_cast<double>(N);

            if (t >= T_RELAX) {
                rho_collect_all.push_back(rho);
                rho_collect_one.push_back(rho);

                if ((t - T_RELAX) % SAVE_INTERVAL == 0) {
                    fout_timeseries << std::fixed << std::setprecision(3) << mu
                                    << "," << (r_id + 1)
                                    << "," << t
                                    << "," << std::setprecision(10) << rho << "\n";
                }
            }
        }

        double avg_one = compute_mean(rho_collect_one);
        double std_one = compute_std(rho_collect_one, avg_one);
        result.realization_avg_rho.push_back(avg_one);
        result.realization_std_rho.push_back(std_one);

        fout_avg_each_realization << std::fixed << std::setprecision(3) << mu
                                  << "," << (r_id + 1)
                                  << "," << std::setprecision(10) << avg_one
                                  << "," << std::setprecision(10) << std_one << "\n";
    }

    if (!rho_collect_all.empty()) {
        result.overall_avg_rho = compute_mean(rho_collect_all);
        result.overall_std_rho_all_points = compute_std(rho_collect_all, result.overall_avg_rho);
    }

    if (!result.realization_std_rho.empty()) {
        result.mean_std_rho_over_realizations = compute_mean(result.realization_std_rho);
    }

    if (!result.realization_avg_rho.empty()) {
        result.std_avg_rho_across_realizations = compute_std(
            result.realization_avg_rho,
            compute_mean(result.realization_avg_rho)
        );
    }

    return result;
}

// ===============================
// 处理单个 sigma 文件夹
// 这里不再中途询问 μ，而是使用一开始统一选好的 μ
// ===============================
void process_one_sigma_folder(
    const SigmaMuInfo& sigma_info,
    const std::vector<double>& selected_mu_values,
    const std::vector<std::array<int, 4>>& neighbors,
    std::mt19937_64& rng,
    double recovery_rate
) {
    double sigma = sigma_info.sigma;
    const fs::path& sigma_input_dir = sigma_info.sigma_input_dir;
    const auto& mu_file_list = sigma_info.mu_file_list;

    if (mu_file_list.empty()) {
        std::cout << "\n[sigma = " << format_sigma(sigma) << "] 没有找到可用的 μ 文件，跳过。\n";
        return;
    }

    auto selected_files = filter_mu_files_by_selected_values(mu_file_list, selected_mu_values);
    print_missing_mu_for_sigma(sigma, mu_file_list, selected_mu_values);

    if (selected_files.empty()) {
        std::cout << "[sigma = " << format_sigma(sigma) << "] 当前统一选择的 μ 在该文件夹中一个都不存在，跳过。\n";
        return;
    }

    fs::path output_dir = fs::path(base_output_dir) / sigma_input_dir.filename();
    fs::create_directories(output_dir);

    fs::path file1_path = output_dir / "timeseries_all_mu.csv";
    fs::path file2_path = output_dir / "avg_all_mu.csv";
    fs::path file3_path = output_dir / "avg_each_realization_mu.csv";

    std::cout << "\n========================================\n";
    std::cout << "开始处理 sigma = " << format_sigma(sigma) << "\n";
    std::cout << "输入目录: " << sigma_input_dir.string() << "\n";
    std::cout << "输出目录: " << output_dir.string() << "\n";
    std::cout << "该 sigma 下 μ 文件数: " << mu_file_list.size() << "\n";
    std::cout << "本次实际处理的 μ 数: " << selected_files.size() << "\n";

    std::ofstream fout_timeseries(file1_path);
    std::ofstream fout_avg(file2_path);
    std::ofstream fout_avg_each_realization(file3_path);

    if (!fout_timeseries.is_open() || !fout_avg.is_open() || !fout_avg_each_realization.is_open()) {
        throw std::runtime_error("无法创建输出文件: " + output_dir.string());
    }

    fout_timeseries << "mu,realization,step,rho\n";
    fout_avg << "mu,avg_rho,std_rho_all_points,mean_std_rho_over_realizations,std_avg_rho_across_realizations\n";
    fout_avg_each_realization << "mu,realization,avg_rho,std_rho\n";

    int total_files = static_cast<int>(selected_files.size());

    for (int idx = 0; idx < total_files; ++idx) {
        double mu = selected_files[idx].first;
        const fs::path& file = selected_files[idx].second;

        std::cout << "\n==== [sigma=" << format_sigma(sigma) << "] 开始处理 μ = "
                  << format_mu(mu) << " ====\n";

        auto R_values = load_R_values(file);
        if (static_cast<int>(R_values.size()) != N) {
            std::cout << "数据错误: " << file.string() << "\n";
            std::cout << "读取长度 = " << R_values.size() << "，要求长度 = " << N << "\n";
            continue;
        }

        SimulationResult sim_result = run_simulation(
            R_values,
            mu,
            recovery_rate,
            fout_timeseries,
            fout_avg_each_realization,
            idx + 1,
            total_files,
            neighbors,
            rng,
            sigma
        );

        fout_avg << std::fixed << std::setprecision(3) << mu
                 << "," << std::setprecision(10) << sim_result.overall_avg_rho
                 << "," << std::setprecision(10) << sim_result.overall_std_rho_all_points
                 << "," << std::setprecision(10) << sim_result.mean_std_rho_over_realizations
                 << "," << std::setprecision(10) << sim_result.std_avg_rho_across_realizations << "\n";
    }

    std::cout << "\n[sigma = " << format_sigma(sigma) << "] 处理完成。\n";
    std::cout << "已输出：\n";
    std::cout << "1. timeseries_all_mu.csv\n";
    std::cout << "2. avg_each_realization_mu.csv\n";
    std::cout << "3. avg_all_mu.csv\n";
}

// ===============================
// 主程序
// ===============================
int main() {
    try {
        const double recovery_rate = RECOVERY_RATE;
        if (recovery_rate < 0.0 || recovery_rate > 1.0) {
            throw std::runtime_error("恢复率 RECOVERY_RATE 必须在 [0, 1] 范围内。");
        }

        const auto neighbors = build_neighbors(L);
        fs::create_directories(base_output_dir);

        auto sigma_folder_list = scan_sigma_folders(input_root_dir);
        if (sigma_folder_list.empty()) {
            std::cout << "没有扫描到任何 sigma 输入文件夹。\n";
            std::cout << "请确认当前目录下存在类似 scan_mu_truncnorm_sigma_0p333 的文件夹。\n";
            return 0;
        }

        std::cout << "输入根目录: " << fs::absolute(input_root_dir).string() << "\n";
        std::cout << "输出根目录: " << fs::absolute(base_output_dir).string() << "\n";
        std::cout << "当前恢复率 recovery_rate = " << recovery_rate << "\n";
        std::cout << "扫描到 sigma 文件夹数量: " << sigma_folder_list.size() << "\n";

        auto selected_sigma_folders = choose_sigma_folders(sigma_folder_list);
        if (selected_sigma_folders.empty()) {
            std::cout << "没有选择任何 sigma，程序结束。\n";
            return 0;
        }

        auto sigma_infos = build_selected_sigma_infos(selected_sigma_folders);
        bool has_any_mu = false;
        for (const auto& info : sigma_infos) {
            if (!info.mu_file_list.empty()) {
                has_any_mu = true;
                break;
            }
        }
        if (!has_any_mu) {
            std::cout << "已选 sigma 文件夹中没有找到任何可用的 μ 文件，程序结束。\n";
            return 0;
        }

        auto selected_mu_values = choose_global_mu_values(sigma_infos);
        if (selected_mu_values.empty()) {
            std::cout << "没有选择任何 μ，程序结束。\n";
            return 0;
        }

        std::cout << "\n即将开始批量处理，不会在处理中途再次询问 sigma 或 μ。\n";

        std::random_device rd;
        std::mt19937_64 rng(rd());

        for (const auto& info : sigma_infos) {
            process_one_sigma_folder(info, selected_mu_values, neighbors, rng, recovery_rate);
        }

        std::cout << "\n全部 sigma 处理完成！\n";
    } catch (const std::exception& e) {
        std::cerr << "程序出错: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
