#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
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

// 恢复率
const double RECOVERY_RATE = 0.5;

// 输入根目录：当前目录
const std::string input_root_dir = ".";

// 输出根目录
const std::string base_output_dir = "sis_lattice_R_output";

// ===============================
// 工具函数
// ===============================
std::string trim(const std::string& s) {
    const char* ws = " \t\r\n";
    size_t start = s.find_first_not_of(ws);
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(ws);
    return s.substr(start, end - start + 1);
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) {
        item = trim(item);
        if (!item.empty()) out.push_back(item);
    }
    return out;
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

std::string format_mu_for_filename(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << mu;
    std::string s = oss.str();
    std::replace(s.begin(), s.end(), '.', 'p');
    return s;
}

bool nearly_equal(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) < eps;
}

std::vector<double> generate_mu_range(double mu_start, double mu_end, double mu_step) {
    std::vector<double> result;

    if (mu_step <= 0.0) {
        return result;
    }

    if (mu_start > mu_end) {
        std::swap(mu_start, mu_end);
    }

    double current = mu_start;
    while (current <= mu_end + 1e-9) {
        double rounded = std::round(current * 1000.0) / 1000.0;
        result.push_back(rounded);
        current += mu_step;
    }

    return result;
}

double extract_sigma_value_from_dirname(const std::string& dirname) {
    static const std::regex pattern(R"(sigma_([0-9]+(?:p[0-9]+)?))");
    std::smatch match;
    if (std::regex_search(dirname, match, pattern)) {
        std::string s = match[1].str();
        std::replace(s.begin(), s.end(), 'p', '.');
        return std::stod(s);
    }
    return std::numeric_limits<double>::infinity();
}

std::string format_R_key(double R) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(10) << R;
    return oss.str();
}

double calc_mean(const std::vector<double>& v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    return sum / static_cast<double>(v.size());
}

// ===============================
// 任务结构体：先收集任务，再统一运行
// ===============================
struct TaskGroup {
    std::string sigma_name;
    double sigma_value;
    fs::path sigma_dir;
    std::vector<std::pair<double, fs::path>> selected_mu_files;
};

// ===============================
// 构建二维周期格点4邻居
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
// 从文件名提取 mu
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
// 扫描当前目录下的 sigma 文件夹
// ===============================
std::vector<fs::path> scan_sigma_dirs(const std::string& root_dir) {
    std::vector<fs::path> sigma_dirs;

    if (!fs::exists(root_dir)) {
        std::cerr << "目录不存在: " << root_dir << "\n";
        return sigma_dirs;
    }

    for (const auto& entry : fs::directory_iterator(root_dir)) {
        if (!entry.is_directory()) continue;

        std::string folder_name = entry.path().filename().string();
        if (folder_name.find("scan_mu_truncnorm_sigma_") != std::string::npos) {
            sigma_dirs.push_back(entry.path());
        }
    }

    std::sort(sigma_dirs.begin(), sigma_dirs.end(),
              [](const fs::path& a, const fs::path& b) {
                  double sa = extract_sigma_value_from_dirname(a.filename().string());
                  double sb = extract_sigma_value_from_dirname(b.filename().string());
                  if (std::isfinite(sa) && std::isfinite(sb)) return sa < sb;
                  return a.filename().string() < b.filename().string();
              });

    return sigma_dirs;
}

// ===============================
// 选择 sigma 文件夹
// ===============================
std::vector<fs::path> choose_sigma_dirs(const std::vector<fs::path>& sigma_dirs) {
    std::vector<fs::path> selected;

    if (sigma_dirs.empty()) return selected;

    std::cout << "\n扫描到以下 sigma 文件夹：\n";
    for (size_t i = 0; i < sigma_dirs.size(); ++i) {
        std::cout << std::setw(2) << (i + 1) << ". "
                  << sigma_dirs[i].filename().string() << "\n";
    }

    while (true) {
        std::cout << "\n请输入要处理的 sigma（可输入 all，或逗号分隔的序号/文件夹名，如 1,3 或 scan_mu_truncnorm_sigma_0p333）：\n> ";
        std::string input;
        std::getline(std::cin, input);
        input = trim(input);

        if (input.empty()) {
            std::cout << "输入为空，请重新输入。\n";
            continue;
        }

        if (input == "all" || input == "ALL") {
            selected = sigma_dirs;
            break;
        }

        auto tokens = split(input, ',');
        std::vector<fs::path> tmp;
        bool ok = true;

        for (const auto& token : tokens) {
            if (is_integer_string(token)) {
                int idx = std::stoi(token);
                if (idx >= 1 && idx <= static_cast<int>(sigma_dirs.size())) {
                    tmp.push_back(sigma_dirs[idx - 1]);
                } else {
                    std::cout << "序号超范围: " << token << "\n";
                    ok = false;
                    break;
                }
            } else {
                bool found = false;
                for (const auto& dir : sigma_dirs) {
                    if (dir.filename().string() == token) {
                        tmp.push_back(dir);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    std::cout << "未找到 sigma 文件夹: " << token << "\n";
                    ok = false;
                    break;
                }
            }
        }

        if (ok) {
            std::set<std::string> seen;
            for (const auto& p : tmp) {
                std::string name = p.filename().string();
                if (!seen.count(name)) {
                    selected.push_back(p);
                    seen.insert(name);
                }
            }
            break;
        }
    }

    std::cout << "\n最终选择处理的 sigma：\n";
    for (const auto& dir : selected) {
        std::cout << dir.filename().string() << "\n";
    }

    return selected;
}

// ===============================
// 读取 R 值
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

        if (line.find(',') != std::string::npos) {
            auto parts = split(line, ',');
            for (const auto& p : parts) {
                values.push_back(std::stod(p));
            }
        } else {
            values.push_back(std::stod(line));
        }
    }
    return values;
}

// ===============================
// 扫描某个 sigma 目录中的 mu 文件
// ===============================
std::vector<std::pair<double, fs::path>> scan_mu_files(const fs::path& sigma_dir) {
    std::vector<std::pair<double, fs::path>> mu_file_list;

    if (!fs::exists(sigma_dir)) {
        std::cerr << "sigma目录不存在: " << sigma_dir << "\n";
        return mu_file_list;
    }

    for (const auto& entry : fs::directory_iterator(sigma_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;

        double mu;
        std::string filename = entry.path().filename().string();
        if (!extract_mu(filename, mu)) {
            std::cout << "跳过无法识别 μ 的文件: " << filename << "\n";
            continue;
        }

        mu_file_list.push_back({mu, entry.path()});
    }

    std::sort(mu_file_list.begin(), mu_file_list.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    return mu_file_list;
}

// ===============================
// 选择 mu 文件
// 新增支持：range:起始点,终点,步长
// 例如：range:1.420,1.480,0.020
// ===============================
std::vector<std::pair<double, fs::path>>
choose_mu_files(const std::vector<std::pair<double, fs::path>>& mu_file_list) {
    std::vector<std::pair<double, fs::path>> selected_files;

    if (mu_file_list.empty()) return selected_files;

    std::cout << "\n扫描到以下 μ 文件：\n";
    for (size_t idx = 0; idx < mu_file_list.size(); ++idx) {
        std::cout << std::setw(2) << (idx + 1)
                  << ". μ = " << format_mu(mu_file_list[idx].first)
                  << "   ->   " << mu_file_list[idx].second.filename().string()
                  << "\n";
    }

    while (true) {
        std::cout << "\n请输入要处理的 μ：\n";
        std::cout << "  1. all\n";
        std::cout << "  2. 逗号分隔的 μ 值，如 1.420,1.440,1.480\n";
        std::cout << "  3. 逗号分隔的序号，如 1,3,5\n";
        std::cout << "  4. 范围输入，如 range:1.420,1.480,0.020\n";
        std::cout << "> ";

        std::string selection;
        std::getline(std::cin, selection);
        selection = trim(selection);

        if (selection.empty()) {
            std::cout << "输入为空，请重新输入。\n";
            continue;
        }

        if (selection == "all" || selection == "ALL") {
            selected_files = mu_file_list;
            break;
        }

        std::vector<std::pair<double, fs::path>> tmp_selected;
        bool ok = true;

        if (selection.rfind("range:", 0) == 0 || selection.rfind("RANGE:", 0) == 0) {
            std::string range_part = selection.substr(selection.find(':') + 1);
            auto parts = split(range_part, ',');

            if (parts.size() != 3) {
                std::cout << "范围输入格式错误，应为：range:起始μ,终止μ,步长\n";
                continue;
            }

            double mu_start = 0.0, mu_end = 0.0, mu_step = 0.0;
            try {
                mu_start = std::stod(parts[0]);
                mu_end = std::stod(parts[1]);
                mu_step = std::stod(parts[2]);
            } catch (...) {
                std::cout << "范围输入中含有无法识别的数字，请重新输入。\n";
                continue;
            }

            if (mu_step <= 0.0) {
                std::cout << "步长必须大于 0。\n";
                continue;
            }

            auto mu_targets = generate_mu_range(mu_start, mu_end, mu_step);
            if (mu_targets.empty()) {
                std::cout << "未生成任何 μ，请检查输入。\n";
                continue;
            }

            for (double target_mu : mu_targets) {
                bool found = false;
                for (const auto& item : mu_file_list) {
                    if (nearly_equal(item.first, target_mu)) {
                        tmp_selected.push_back(item);
                        found = true;
                        break;
                    }
                }

                if (!found) {
                    std::cout << "未找到 μ = " << format_mu(target_mu)
                              << " 对应的文件，请检查范围是否与现有文件一致。\n";
                    ok = false;
                    break;
                }
            }
        } else {
            auto tokens = split(selection, ',');

            for (const auto& token : tokens) {
                if (is_integer_string(token)) {
                    int idx = std::stoi(token);
                    if (idx >= 1 && idx <= static_cast<int>(mu_file_list.size())) {
                        tmp_selected.push_back(mu_file_list[idx - 1]);
                    } else {
                        std::cout << "序号超范围: " << token << "\n";
                        ok = false;
                        break;
                    }
                } else {
                    try {
                        double target_mu = std::stod(token);
                        bool found = false;
                        for (const auto& item : mu_file_list) {
                            if (nearly_equal(item.first, target_mu)) {
                                tmp_selected.push_back(item);
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            std::cout << "未找到 μ = " << format_mu(target_mu) << "\n";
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
        }

        if (ok) {
            std::sort(tmp_selected.begin(), tmp_selected.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            std::set<std::string> seen;
            for (const auto& item : tmp_selected) {
                std::string key = format_mu(item.first);
                if (!seen.count(key)) {
                    selected_files.push_back(item);
                    seen.insert(key);
                }
            }
            break;
        }
    }

    std::cout << "\n最终选择处理的 μ：\n";
    for (const auto& item : selected_files) {
        std::cout << "μ = " << format_mu(item.first)
                  << "   ->   " << item.second.filename().string() << "\n";
    }

    return selected_files;
}

// ===============================
// 核心模拟 + 输出
//
// 文件1：node_id,R,R_density,R_density_std_this_realization
// 文件2：R,R_density,R_density_std
//
// sigma=0 时：第二个文件按格点统计（10000行）
// sigma!=0 时：第二个文件按R统计
// ===============================
void run_simulation_and_write_outputs(
    const std::vector<double>& R_values,
    double mu,
    double sigma_value,
    const std::vector<std::array<int, 4>>& neighbors,
    std::mt19937_64& rng,
    std::ofstream& file_R_detail,
    std::ofstream& file_R_stats,
    const std::string& sigma_name,
    int mu_idx,
    int total_mu
) {
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> rand_node(0, N - 1);

    // sigma != 0：按 R 汇总
    std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> R_summary;

    // sigma == 0：按格点编号汇总
    std::vector<std::vector<double>> node_density_all;
    std::vector<std::vector<double>> node_std_all;
    std::vector<double> representative_R_for_node;

    if (sigma_value == 0.0) {
        node_density_all.resize(N);
        node_std_all.resize(N);
        representative_R_for_node.resize(N, 0.0);
    }

    for (int r_id = 0; r_id < REALIZATION; ++r_id) {
        int realization_id = r_id + 1;

        std::cout << "[" << sigma_name << "] "
                  << "μ文件 " << mu_idx << "/" << total_mu
                  << " | μ=" << format_mu(mu)
                  << " | realization " << realization_id << "/" << REALIZATION << "\n";

        std::vector<double> R_perm = R_values;
        std::shuffle(R_perm.begin(), R_perm.end(), rng);

        std::vector<double> lambdas(N);
        for (int i = 0; i < N; ++i) {
            // 保持当前写法：R ~ beta/mu 风格
            lambdas[i] = R_perm[i] * RECOVERY_RATE / 4.0;
        }

        // 初态：全感染
        std::vector<unsigned char> state(N, 1);
        std::vector<unsigned char> new_infected_flag(N, 0);
        std::vector<unsigned char> new_state(N, 0);

        std::vector<int> saved_infected_count(N, 0);
        int local_saved_count = 0;

        for (int t = 0; t < T_MAX; ++t) {
            if (t % 10000 == 0) {
                double progress = static_cast<double>(t) / static_cast<double>(T_MAX) * 100.0;
                std::cout << "    step " << t << "/" << T_MAX
                          << " (" << std::fixed << std::setprecision(1) << progress << "%)\n";
            }

            int infected_count = 0;
            for (int i = 0; i < N; ++i) infected_count += state[i];

            // 防吸收态
            if (infected_count == 0) {
                state[rand_node(rng)] = 1;
            }

            std::fill(new_infected_flag.begin(), new_infected_flag.end(), 0);

            // 易感点感染
            for (int i = 0; i < N; ++i) {
                if (state[i] == 0) {
                    int infected_neighbors = 0;
                    infected_neighbors += state[neighbors[i][0]];
                    infected_neighbors += state[neighbors[i][1]];
                    infected_neighbors += state[neighbors[i][2]];
                    infected_neighbors += state[neighbors[i][3]];

                    if (infected_neighbors > 0) {
                        double prob = 1.0 - std::pow(1.0 - lambdas[i], infected_neighbors);
                        if (uni01(rng) < prob) {
                            new_infected_flag[i] = 1;
                        }
                    }
                }
            }

            // 恢复 + 保持感染 + 新感染
            std::fill(new_state.begin(), new_state.end(), 0);
            for (int i = 0; i < N; ++i) {
                if (state[i] == 1) {
                    if (uni01(rng) >= RECOVERY_RATE) {
                        new_state[i] = 1;
                    }
                }
                if (new_infected_flag[i] == 1) {
                    new_state[i] = 1;
                }
            }

            state.swap(new_state);

            if (t >= T_RELAX && ((t - T_RELAX) % SAVE_INTERVAL == 0)) {
                for (int i = 0; i < N; ++i) {
                    saved_infected_count[i] += static_cast<int>(state[i]);
                }
                ++local_saved_count;
            }
        }

        // 每个格点本次 realization 的统计量
        for (int i = 0; i < N; ++i) {
            double R_density = 0.0;
            double R_density_std_this_realization = 0.0;

            if (local_saved_count > 0) {
                R_density = static_cast<double>(saved_infected_count[i]) /
                            static_cast<double>(local_saved_count);
                R_density_std_this_realization = std::sqrt(R_density * (1.0 - R_density));
            }

            // 第一个文件：每次循环、每个格点一行
            file_R_detail
                << i << ","
                << std::fixed << std::setprecision(10) << R_perm[i] << ","
                << std::setprecision(10) << R_density << ","
                << std::setprecision(10) << R_density_std_this_realization << "\n";

            if (sigma_value == 0.0) {
                // sigma=0：第二个文件按格点统计
                node_density_all[i].push_back(R_density);
                node_std_all[i].push_back(R_density_std_this_realization);
                representative_R_for_node[i] = R_perm[i];
            } else {
                // sigma!=0：第二个文件按R统计
                std::string R_key = format_R_key(R_perm[i]);
                R_summary[R_key].first.push_back(R_density);
                R_summary[R_key].second.push_back(R_density_std_this_realization);
            }
        }

        std::cout << "    realization " << realization_id
                  << " 完成，保存时刻数 = " << local_saved_count << "\n";
    }

    // ---------- 第二个文件输出 ----------
    if (sigma_value == 0.0) {
        // 输出 10000 行，按格点统计
        for (int i = 0; i < N; ++i) {
            double R_density_mean = calc_mean(node_density_all[i]);
            double R_density_std_mean = calc_mean(node_std_all[i]);

            file_R_stats
                << std::fixed << std::setprecision(10) << representative_R_for_node[i] << ","
                << std::setprecision(10) << R_density_mean << ","
                << std::setprecision(10) << R_density_std_mean << "\n";
        }
    } else {
        // 按 R 汇总
        for (const auto& kv : R_summary) {
            const std::string& R_key = kv.first;
            const std::vector<double>& all_R_density = kv.second.first;
            const std::vector<double>& all_R_density_std = kv.second.second;

            double R_density = calc_mean(all_R_density);
            double R_density_std = calc_mean(all_R_density_std);

            file_R_stats
                << R_key << ","
                << std::fixed << std::setprecision(10) << R_density << ","
                << std::setprecision(10) << R_density_std << "\n";
        }
    }
}

// ===============================
// 主程序
// ===============================
int main() {
    try {
        auto neighbors = build_neighbors(L);

        fs::path output_root = fs::path(base_output_dir);
        fs::create_directories(output_root);

        auto sigma_dirs = scan_sigma_dirs(input_root_dir);
        if (sigma_dirs.empty()) {
            std::cout << "当前目录下没有找到任何 sigma 文件夹。\n";
            return 0;
        }

        // ---------- 第一步：先选 sigma ----------
        auto selected_sigma_dirs = choose_sigma_dirs(sigma_dirs);
        if (selected_sigma_dirs.empty()) {
            std::cout << "没有选择任何 sigma 文件夹，程序结束。\n";
            return 0;
        }

        // ---------- 第二步：把所有 sigma 下的 μ 都先问完 ----------
        std::vector<TaskGroup> all_tasks;

        std::cout << "\n========================================\n";
        std::cout << "开始收集所有要处理的 sigma 和 μ 文件...\n";
        std::cout << "========================================\n";

        for (const auto& sigma_dir : selected_sigma_dirs) {
            std::string sigma_name = sigma_dir.filename().string();
            double sigma_value = extract_sigma_value_from_dirname(sigma_name);

            std::cout << "\n----------------------------------------\n";
            std::cout << "选择 [" << sigma_name << "] 下要处理的 μ 文件\n";
            std::cout << "----------------------------------------\n";

            auto mu_file_list = scan_mu_files(sigma_dir);
            if (mu_file_list.empty()) {
                std::cout << "该 sigma 文件夹中没有可用的 μ 文件，跳过。\n";
                continue;
            }

            auto selected_mu_files = choose_mu_files(mu_file_list);
            if (selected_mu_files.empty()) {
                std::cout << "没有选择 μ，跳过该 sigma 文件夹。\n";
                continue;
            }

            TaskGroup tg;
            tg.sigma_name = sigma_name;
            tg.sigma_value = sigma_value;
            tg.sigma_dir = sigma_dir;
            tg.selected_mu_files = selected_mu_files;

            all_tasks.push_back(tg);
        }

        if (all_tasks.empty()) {
            std::cout << "\n没有任何有效任务，程序结束。\n";
            return 0;
        }

        // ---------- 第三步：统一打印任务清单 ----------
        std::cout << "\n========================================\n";
        std::cout << "已完成所有询问，以下任务将开始运行：\n";
        std::cout << "========================================\n";

        for (const auto& task : all_tasks) {
            std::cout << "\n[" << task.sigma_name << "]\n";
            for (const auto& item : task.selected_mu_files) {
                std::cout << "  μ = " << format_mu(item.first)
                          << "   ->   " << item.second.filename().string() << "\n";
            }
        }

        // ---------- 第四步：统一开始运行 ----------
        std::random_device rd;
        std::mt19937_64 rng(rd());

        std::cout << "\n========================================\n";
        std::cout << "开始正式运行...\n";
        std::cout << "输出根目录: " << output_root.string() << "\n";
        std::cout << "========================================\n";

        for (const auto& task : all_tasks) {
            fs::path sigma_output_dir = output_root / task.sigma_name;
            fs::create_directories(sigma_output_dir);

            int total_mu = static_cast<int>(task.selected_mu_files.size());

            std::cout << "\n========================================\n";
            std::cout << "开始处理 sigma 文件夹: " << task.sigma_name << "\n";
            std::cout << "========================================\n";

            for (int idx = 0; idx < total_mu; ++idx) {
                double mu = task.selected_mu_files[idx].first;
                fs::path file = task.selected_mu_files[idx].second;

                std::cout << "\n---- 开始处理 [" << task.sigma_name
                          << "] μ = " << format_mu(mu) << " ----\n";

                auto R_values = load_R_values(file);

                if (static_cast<int>(R_values.size()) != N) {
                    std::cout << "数据长度错误，跳过: " << file.string() << "\n";
                    std::cout << "读取到长度 = " << R_values.size()
                              << "，但要求 N = " << N << "\n";
                    continue;
                }

                fs::path file1_path =
                    sigma_output_dir / ("R_detail_mu_" + format_mu_for_filename(mu) + ".csv");
                fs::path file2_path =
                    sigma_output_dir / ("R_stats_mu_" + format_mu_for_filename(mu) + ".csv");

                std::ofstream f1(file1_path);
                std::ofstream f2(file2_path);

                if (!f1.is_open() || !f2.is_open()) {
                    throw std::runtime_error("无法创建输出文件。");
                }

                f1 << "node_id,R,R_density,R_density_std_this_realization\n";
                f2 << "R,R_density,R_density_std\n";

                run_simulation_and_write_outputs(
                    R_values,
                    mu,
                    task.sigma_value,
                    neighbors,
                    rng,
                    f1,
                    f2,
                    task.sigma_name,
                    idx + 1,
                    total_mu
                );

                std::cout << "μ = " << format_mu(mu) << " 完成\n";
                std::cout << "文件1: " << file1_path.string() << "\n";
                std::cout << "文件2: " << file2_path.string() << "\n";
            }
        }

        std::cout << "\n全部完成！\n";
    } catch (const std::exception& e) {
        std::cerr << "程序出错: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
