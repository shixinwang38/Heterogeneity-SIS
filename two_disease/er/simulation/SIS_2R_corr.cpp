#ifdef _MSC_VER
#pragma execution_character_set("utf-8")
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <clocale>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <limits>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <ctime>
#include <cstdlib>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif

void configure_console_encoding() {
#ifdef _WIN32
    // 源代码按 UTF-8 保存；Windows 控制台也切到 UTF-8，避免中文输出乱码。
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    if (!std::setlocale(LC_ALL, ".UTF-8")) {
        std::setlocale(LC_ALL, "C.UTF-8");
    }
}



namespace fs = std::filesystem;

// ===============================
// 参数
// ===============================
// ER 网络节点数
const int N = 10000;

// ER 网络平均度。这里使用 G(N, M) 形式构造简单无向 ER 网络，
// 令 M = N * ER_MEAN_DEGREE / 2，因此实际平均度就是 4。
const double ER_MEAN_DEGREE = 4.0;

const int T_RELAX = 10000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;

const int DEFAULT_REALIZATION = 20;
const int SAVE_INTERVAL = 1;

// 固定恢复率参数：直接修改这里即可
const double RECOVERY_RATE = 0.5;

// 双疾病协同感染参数 ξ：
// ξ = 1 表示 A/B 相互独立；ξ > 1 表示已感染一种疾病会提高感染另一种疾病的概率。
// 程序会在你选择完 sigma 后，继续询问要运行的 ξ 值。

// 固定随机种子：保证每次运行生成的 ER 网络完全相同。
// 如果想换一个固定网络，只需要修改 ER_NETWORK_SEED。
const unsigned long long ER_NETWORK_SEED = 20240508ULL;

// 仿真随机种子：默认也固定，方便结果可重复。
// 如果你只想固定 ER 网络、但让每次传播随机过程不同，可以把 FIX_SIMULATION_SEED 改成 false。
const bool FIX_SIMULATION_SEED = false;
const unsigned long long SIMULATION_SEED = 20240509ULL;

// 是否使用“激活种子”。
// true ：当 A 或 B 任意一种在系统中消失时，随机放入 1 个 AB 节点，继续运行到结束。
// false：不补激活种子；一旦系统只剩 A、只剩 B 或全灭，就立刻结束当前 realization，
//        并把该 realization 的感染密度记为 0。
const bool USE_ACTIVATION_SEED = false;

// zero-density 阈值规则：
// 当前版本保留“超过一半 realization 灭绝，就把整个 mu 的感染密度记为 0”的规则。
// 阈值不再写死为 10，而是根据本次输入的 realization_count 动态计算：
// zero_density_realizations > realization_count / 2  =>  当前 mu 的 avg_rho_* 全部记为 0。
// 同时仍然输出 P_coexist、zero_count、nonzero_count，用于判断成功/灭绝比例。

// 输入根目录：程序会自动扫描其下：
// 1) scan_mu_truncnorm_sigma_xxx 文件夹；
// 2) uniform 文件夹。
const std::string input_root_dir = ".";

// 输出根目录
const std::string base_output_dir = "sis_double_er_k4_mu_output";

// ===============================
// 初始感染状态设置
// ===============================
enum class InitialConditionMode {
    ALL_AB = 1,              // 全部节点初始为 AB
    RANDOM_AB_FRACTION = 2   // 随机 0.2% 节点初始为 AB，其余节点为 S
};

struct InitialConditionConfig {
    InitialConditionMode mode = InitialConditionMode::ALL_AB;
    double ab_fraction = 1.0;
    std::string label = "all_ab";
    std::string description = "all nodes are initially AB";
};

InitialConditionConfig make_all_ab_initial_condition() {
    InitialConditionConfig config;
    config.mode = InitialConditionMode::ALL_AB;
    config.ab_fraction = 1.0;
    config.label = "init_all_ab";
    config.description = "all nodes are initially AB";
    return config;
}

InitialConditionConfig make_random_ab_fraction_initial_condition() {
    InitialConditionConfig config;
    config.mode = InitialConditionMode::RANDOM_AB_FRACTION;
    config.ab_fraction = 0.002;  // 0.2%
    config.label = "init_ab_0p2percent";
    config.description = "random 0.2% nodes are initially AB; the others are susceptible";
    return config;
}

// ===============================
// 双疾病 R 值分配方式设置
// ===============================
enum class RAssignmentMode {
    SHARED_R = 1,       // 疾病 A 和疾病 B 使用同一套 R 值分配
    INDEPENDENT_R = 2   // 疾病 A 和疾病 B 分别随机分配一套 R 值
};

struct RAssignmentConfig {
    RAssignmentMode mode = RAssignmentMode::SHARED_R;
    std::string label = "shared_R";
    std::string description = "disease A and disease B use the same shuffled R assignment";

    // Only used by the correlated uniform_independent batch version.
    // target_correlation = 0: approximately independent node-level R_A/R_B
    // target_correlation = 1: R_A and R_B are the same assignment, close to uniform_shared
    // target_correlation can also be negative if you want anti-correlated assignments.
    bool use_target_correlation = false;
    double target_correlation = 0.0;
};

RAssignmentConfig make_shared_r_assignment() {
    RAssignmentConfig config;
    config.mode = RAssignmentMode::SHARED_R;
    config.label = "shared_R";
    config.description = "disease A and disease B use the same shuffled R assignment";
    return config;
}

RAssignmentConfig make_independent_r_assignment() {
    RAssignmentConfig config;
    config.mode = RAssignmentMode::INDEPENDENT_R;
    config.label = "independent_R";
    config.description = "disease A and disease B use two independently shuffled R assignments";
    config.use_target_correlation = false;
    config.target_correlation = 0.0;
    return config;
}

RAssignmentConfig make_correlated_independent_r_assignment(double target_correlation) {
    RAssignmentConfig config;
    config.mode = RAssignmentMode::INDEPENDENT_R;
    config.use_target_correlation = true;
    config.target_correlation = std::clamp(target_correlation, -1.0, 1.0);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << config.target_correlation;
    config.label = "independent_R_corr_" + oss.str();

    std::ostringstream desc;
    desc << "disease A and disease B use two uniform R assignments with target node-level correlation "
         << std::fixed << std::setprecision(6) << config.target_correlation;
    config.description = desc.str();
    return config;
}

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

std::string path_token_from_double(double value) {
    std::string token = format_sigma(value);
    std::replace(token.begin(), token.end(), '.', 'p');
    std::replace(token.begin(), token.end(), '-', 'm');
    return token;
}

std::string path_token_from_mu(double mu) {
    std::string token = format_mu(mu);
    std::replace(token.begin(), token.end(), '.', 'p');
    std::replace(token.begin(), token.end(), '-', 'm');
    return token;
}

std::string current_time_string() {
    std::time_t now = std::time(nullptr);
    std::tm tm_value{};
#ifdef _WIN32
    localtime_s(&tm_value, &now);
#else
    localtime_r(&now, &tm_value);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_value, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

std::string csv_join_mu_values(const std::vector<std::pair<double, fs::path>>& selected_files) {
    std::ostringstream oss;
    for (size_t i = 0; i < selected_files.size(); ++i) {
        if (i > 0) oss << ";";
        oss << format_mu(selected_files[i].first);
    }
    return oss.str();
}

std::vector<std::string> split_csv_simple(const std::string& line) {
    return split(line, ',');
}

int find_column_index(const std::vector<std::string>& header_parts, const std::string& column_name) {
    for (size_t i = 0; i < header_parts.size(); ++i) {
        if (trim(header_parts[i]) == column_name) return static_cast<int>(i);
    }
    return -1;
}

std::string avg_all_header() {
    return "R_distribution,xi,mu,"
           "avg_rho_total,avg_rho_A,avg_rho_B,avg_rho_AB,"
           "P_coexist,zero_count,nonzero_count";
}

std::string avg_each_realization_header() {
    return "R_distribution,xi,mu,realization,"
           "avg_rho_total,avg_rho_A,avg_rho_B,avg_rho_AB";
}

std::string safe_timestamp_for_filename() {
    std::string s = current_time_string();
    for (char& c : s) {
        if (c == ' ' || c == ':' || c == '/' || c == '\\') c = '_';
    }
    return s;
}

struct AvgAllLineRecord {
    double mu = 0.0;
    std::string line;
};

void merge_avg_all_mu_file(
    const fs::path& avg_all_mu_path,
    const std::vector<AvgAllLineRecord>& new_records
) {
    std::map<std::string, AvgAllLineRecord> merged_records;

    if (fs::exists(avg_all_mu_path)) {
        std::ifstream fin(avg_all_mu_path);
        if (fin.is_open()) {
            std::string header_line;
            if (std::getline(fin, header_line)) {
                header_line = trim(header_line);
                if (header_line == avg_all_header()) {
                    auto header_parts = split_csv_simple(header_line);
                    int mu_col = find_column_index(header_parts, "mu");
                    if (mu_col >= 0) {
                        std::string line;
                        while (std::getline(fin, line)) {
                            line = trim(line);
                            if (line.empty()) continue;
                            auto parts = split_csv_simple(line);
                            if (static_cast<int>(parts.size()) <= mu_col) continue;
                            try {
                                double old_mu = std::stod(parts[mu_col]);
                                merged_records[path_token_from_mu(old_mu)] = {old_mu, line};
                            } catch (...) {
                                continue;
                            }
                        }
                    }
                } else {
                    fs::path backup_path = avg_all_mu_path;
                    backup_path += ".legacy_backup_" + safe_timestamp_for_filename();
                    try {
                        fs::copy_file(avg_all_mu_path, backup_path, fs::copy_options::overwrite_existing);
                        std::cout << "Existing avg_all_mu.csv has an old/incompatible header. "
                                  << "It was backed up to: " << backup_path.string() << "\n"
                                  << "A new simplified avg_all_mu.csv will be created.\n";
                    } catch (...) {
                        std::cout << "Existing avg_all_mu.csv has an old/incompatible header. "
                                  << "A new simplified avg_all_mu.csv will be created, but backup failed.\n";
                    }
                }
            }
        }
    }

    for (const auto& rec : new_records) {
        // If the same mu already exists, the newly generated row replaces the old row.
        // Non-overlapping old mu rows are kept.
        merged_records[path_token_from_mu(rec.mu)] = rec;
    }

    std::vector<AvgAllLineRecord> sorted_records;
    sorted_records.reserve(merged_records.size());
    for (const auto& item : merged_records) sorted_records.push_back(item.second);
    std::sort(sorted_records.begin(), sorted_records.end(), [](const auto& a, const auto& b) {
        return a.mu < b.mu;
    });

    std::ofstream fout(avg_all_mu_path);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot create or update aggregate avg_all_mu file: " + avg_all_mu_path.string());
    }

    fout << avg_all_header() << "\n";
    for (const auto& rec : sorted_records) {
        fout << rec.line << "\n";
    }
}

unsigned long long fnv1a_64(const std::string& text) {
    unsigned long long hash = 1469598103934665603ULL;
    for (unsigned char c : text) {
        hash ^= static_cast<unsigned long long>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

unsigned long long make_deterministic_run_seed(
    unsigned long long base_seed,
    double sigma,
    double cooperativity_xi,
    double mu,
    int file_idx
) {
    std::ostringstream oss;
    oss << std::setprecision(17)
        << base_seed
        << "|sigma=" << sigma
        << "|xi=" << cooperativity_xi
        << "|mu=" << mu
        << "|file_idx=" << file_idx;
    return fnv1a_64(oss.str());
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

// 计算 n 阶矩 <rho^power>，用于 Binder 累积量。
double compute_moment(const std::vector<double>& values, int power) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();

    double sum = 0.0;
    for (double v : values) {
        sum += std::pow(v, power);
    }
    return sum / static_cast<double>(values.size());
}

// 四阶 Binder 累积量：U4 = 1 - <rho^4> / (3 * <rho^2>^2)。
// 当 <rho^2> 为 0 或无有效数据时，返回 NaN。
double compute_binder_u4(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();

    double moment2 = compute_moment(values, 2);
    double moment4 = compute_moment(values, 4);
    if (!std::isfinite(moment2) || moment2 <= 0.0 || !std::isfinite(moment4)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return 1.0 - moment4 / (3.0 * moment2 * moment2);
}

// ===============================
// 构建 ER 网络邻居表
// ===============================
std::vector<std::vector<int>> build_er_neighbors(
    int node_count,
    double mean_degree,
    std::mt19937_64& rng
) {
    if (node_count <= 0) {
        throw std::runtime_error("Node count must be positive.");
    }
    if (mean_degree < 0.0 || mean_degree >= static_cast<double>(node_count)) {
        throw std::runtime_error("ER_MEAN_DEGREE must satisfy 0 <= k < N.");
    }

    const long long target_edges = static_cast<long long>(
        std::llround(static_cast<double>(node_count) * mean_degree / 2.0)
    );

    std::vector<std::vector<int>> neighbors(node_count);
    std::set<std::pair<int, int>> edges;
    std::uniform_int_distribution<int> rand_node(0, node_count - 1);

    while (static_cast<long long>(edges.size()) < target_edges) {
        int u = rand_node(rng);
        int v = rand_node(rng);
        if (u == v) continue;
        if (u > v) std::swap(u, v);

        auto inserted = edges.insert({u, v});
        if (inserted.second) {
            neighbors[u].push_back(v);
            neighbors[v].push_back(u);
        }
    }

    return neighbors;
}

double compute_average_degree(const std::vector<std::vector<int>>& neighbors) {
    if (neighbors.empty()) return 0.0;
    long long degree_sum = 0;
    for (const auto& nbs : neighbors) {
        degree_sum += static_cast<long long>(nbs.size());
    }
    return static_cast<double>(degree_sum) / static_cast<double>(neighbors.size());
}

std::pair<int, int> compute_min_max_degree(const std::vector<std::vector<int>>& neighbors) {
    if (neighbors.empty()) return {0, 0};
    int min_degree = static_cast<int>(neighbors.front().size());
    int max_degree = min_degree;
    for (const auto& nbs : neighbors) {
        int d = static_cast<int>(nbs.size());
        min_degree = std::min(min_degree, d);
        max_degree = std::max(max_degree, d);
    }
    return {min_degree, max_degree};
}

// ===============================
// 提取 μ
// 从文件名里提取 mu_xx.xx
// ===============================
bool extract_mu(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_(\d+(?:\.\d+)?))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        mu = std::stod(match[1].str());
        return true;
    }
    return false;
}

// ===============================
// 提取输入文件夹信息
// 1) 从目录名里提取 scan_mu_truncnorm_sigma_xxx
// 2) 额外支持名为 uniform 的文件夹。uniform 被作为单独分布类型处理，输出路径会多一层 uniform。
// 支持 0 / 1 / 0p333 / 1p500 等
// ===============================
bool is_uniform_folder_name(const std::string& folder_name) {
    std::string lower = folder_name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower == "uniform";
}

bool extract_sigma(const std::string& folder_name, double& sigma) {
    if (is_uniform_folder_name(folder_name)) {
        sigma = 0.0;
        return true;
    }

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

std::string r_assignment_short_label(const RAssignmentConfig& r_assignment_config) {
    if (r_assignment_config.mode == RAssignmentMode::SHARED_R) return "shared";
    if (r_assignment_config.use_target_correlation) {
        return "independent_corr_" + path_token_from_double(r_assignment_config.target_correlation);
    }
    return "independent";
}

std::string group_label_for_output(
    bool is_uniform_input,
    double sigma,
    const RAssignmentConfig& r_assignment_config
) {
    const std::string r_label = r_assignment_short_label(r_assignment_config);
    if (is_uniform_input) {
        return "uniform_" + r_label;
    }
    if (std::abs(sigma) < 1e-12) {
        // For sigma=0 all nodes have the same R value, so shared_R and independent_R are equivalent.
        // Keep one fixed group name to match the intended 3-group comparison:
        // sigma0_shared, uniform_shared, uniform_independent.
        return "sigma0_shared";
    }
    return "sigma_" + path_token_from_double(sigma) + "_" + r_label;
}

std::string branch_label_for_output(const InitialConditionConfig& initial_config) {
    if (initial_config.mode == InitialConditionMode::ALL_AB) {
        return "extinction";
    }
    return "outbreak";
}

std::string distribution_label_for_output(bool is_uniform_input, double sigma) {
    if (is_uniform_input) return "uniform";
    if (std::abs(sigma) < 1e-12) return "sigma0";
    return "sigma_" + path_token_from_double(sigma);
}

void append_run_history(
    const fs::path& run_history_path,
    double sigma,
    double cooperativity_xi,
    bool is_uniform_input,
    const std::string& group_label,
    const std::string& branch_label,
    const InitialConditionConfig& initial_config,
    const RAssignmentConfig& r_assignment_config,
    const std::vector<std::pair<double, fs::path>>& selected_files,
    int success_count,
    int failed_count,
    int realization_count,
    int mu_parallel_workers
) {
    const bool need_header = !fs::exists(run_history_path) || fs::file_size(run_history_path) == 0;
    std::ofstream fout(run_history_path, std::ios::app);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot create or update run_history file: " + run_history_path.string());
    }

    if (need_header) {
        fout << "time,xi,group,branch,distribution,R_mode,init_type,sigma,mu_count,mu_min,mu_max,mu_values,"
             << "success_count,failed_count,realization,T_RELAX,T_MEASURE,recovery_rate,mu_parallel_workers\n";
    }

    double mu_min = selected_files.empty() ? std::numeric_limits<double>::quiet_NaN() : selected_files.front().first;
    double mu_max = selected_files.empty() ? std::numeric_limits<double>::quiet_NaN() : selected_files.front().first;
    for (const auto& item : selected_files) {
        mu_min = std::min(mu_min, item.first);
        mu_max = std::max(mu_max, item.first);
    }

    fout << current_time_string()
         << "," << std::fixed << std::setprecision(6) << cooperativity_xi
         << "," << group_label
         << "," << branch_label
         << "," << distribution_label_for_output(is_uniform_input, sigma)
         << "," << r_assignment_config.label
         << "," << initial_config.label
         << "," << std::setprecision(6) << sigma
         << "," << selected_files.size()
         << "," << std::setprecision(3) << mu_min
         << "," << std::setprecision(3) << mu_max
         << "," << csv_join_mu_values(selected_files)
         << "," << success_count
         << "," << failed_count
         << "," << realization_count
         << "," << T_RELAX
         << "," << T_MEASURE
         << "," << std::setprecision(6) << RECOVERY_RATE
         << "," << mu_parallel_workers
         << "\n";
}

// ===============================
// 读取数据
// 支持每行一个数，或逗号分隔
// ===============================
std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        throw std::runtime_error("Cannot open file: " + path.string());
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
// 扫描输入文件夹
// 返回 [(sigma, folder_path), ...]，其中 uniform 文件夹会被单独识别
// ===============================
std::vector<std::pair<double, fs::path>> scan_sigma_folders(const std::string& root_dir) {
    std::vector<std::pair<double, fs::path>> sigma_folder_list;

    if (!fs::exists(root_dir)) {
        std::cerr << "Input root directory does not exist: " << root_dir << std::endl;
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

    std::cout << "\nDetected input folders:\n";
    for (size_t i = 0; i < sigma_folder_list.size(); ++i) {
        std::cout << std::setw(2) << (i + 1)
                  << ". "
                  << (is_uniform_folder_name(sigma_folder_list[i].second.filename().string())
                        ? "distribution = uniform"
                        : "sigma = " + format_sigma(sigma_folder_list[i].first))
                  << "   ->   " << sigma_folder_list[i].second.filename().string()
                  << "\n";
    }

    while (true) {
        std::cout << "\nSelect input folders to process (enter all, or indices/sigma values, e.g. 1,3,5 or 0,0.333,1; use index for uniform):\n> ";
        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "Empty input. Please try again.\n";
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
                    std::cout << "Index out of range: " << token << "\n";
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
                        std::cout << "sigma not found: " << format_sigma(target_sigma) << "\n";
                        ok = false;
                        break;
                    }
                } catch (...) {
                    std::cout << "Unrecognized input: " << token << "\n";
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
                std::string key = item.second.filename().string() + "|" + format_sigma(item.first);
                if (!seen.count(key)) {
                    deduped.push_back(item);
                    seen.insert(key);
                }
            }

            selected = deduped;
            break;
        }
    }

    std::cout << "\nFinal selected input folders:\n";
    for (const auto& item : selected) {
        std::cout << (is_uniform_folder_name(item.second.filename().string())
                        ? "distribution = uniform"
                        : "sigma = " + format_sigma(item.first))
                  << "   ->   " << item.second.filename().string() << "\n";
    }

    return selected;
}


bool starts_with_ignore_case(const std::string& text_value, const std::string& prefix);

// ===============================
// 选择协同系数 ξ
// 支持：
// 1. 单个值：1
// 2. 多个值：1,5,10
// 3. 范围：range 1,10,1
// ξ 必须 >= 0
// ===============================
std::vector<double> choose_cooperativity_xi_values(const std::string& context_label = "") {
    std::vector<double> selected_xi_values;

    while (true) {
        if (!context_label.empty()) {
            std::cout << "\n[" << context_label << "]\n";
        }
        std::cout << "Select cooperativity coefficient xi (single value, e.g. 1; multiple values, e.g. 1,5,10;\n"
                  << "or a range, e.g. range 1,10,1):\n> ";

        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        std::vector<double> tmp_selected;
        bool ok = true;

        try {
            if (starts_with_ignore_case(selection_line, "range") || starts_with_ignore_case(selection_line, "r")) {
                std::string rest = trim(selection_line);
                if (starts_with_ignore_case(rest, "range")) {
                    rest = trim(rest.substr(5));
                } else {
                    rest = trim(rest.substr(1));
                }

                std::replace(rest.begin(), rest.end(), ',', ' ');
                std::replace(rest.begin(), rest.end(), ';', ' ');
                std::stringstream range_ss(rest);
                std::vector<std::string> parts;
                std::string part;
                while (range_ss >> part) parts.push_back(part);
                if (parts.size() != 3) {
                    throw std::runtime_error("Range format should be: range start_xi,end_xi,step or range start_xi end_xi step");
                }

                size_t pos0 = 0, pos1 = 0, pos2 = 0;
                double xi_start = std::stod(parts[0], &pos0);
                double xi_end = std::stod(parts[1], &pos1);
                double xi_step = std::stod(parts[2], &pos2);
                if (pos0 != parts[0].size() || pos1 != parts[1].size() || pos2 != parts[2].size()) {
                    throw std::runtime_error("Range contains an invalid xi number.");
                }

                if (xi_start < 0.0 || xi_end < 0.0) {
                    throw std::runtime_error("xi must not be negative.");
                }
                if (xi_step <= 0.0) {
                    throw std::runtime_error("xi step must be greater than 0.");
                }
                if (xi_end < xi_start) {
                    throw std::runtime_error("end_xi must not be smaller than start_xi.");
                }

                const double eps = 1e-10;
                for (double xi = xi_start; xi <= xi_end + eps; xi += xi_step) {
                    tmp_selected.push_back(xi);
                }
            } else {
                std::string normalized = selection_line;
                std::replace(normalized.begin(), normalized.end(), ',', ' ');
                std::replace(normalized.begin(), normalized.end(), ';', ' ');
                std::stringstream xi_ss(normalized);
                std::vector<std::string> tokens;
                std::string token;
                while (xi_ss >> token) tokens.push_back(token);
                for (const auto& token : tokens) {
                    size_t pos = 0;
                    double xi = std::stod(token, &pos);
                    if (pos != token.size()) {
                        throw std::runtime_error("Invalid xi value: " + token);
                    }
                    if (xi < 0.0) {
                        std::cout << "xi must not be negative: " << token << "\n";
                        ok = false;
                        break;
                    }
                    tmp_selected.push_back(xi);
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (ok && !tmp_selected.empty()) {
            std::sort(tmp_selected.begin(), tmp_selected.end());
            tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-12;
            }), tmp_selected.end());

            selected_xi_values = tmp_selected;
            break;
        }

        if (ok && tmp_selected.empty()) {
            std::cout << "No xi value was selected. Please try again.\n";
        }
    }

    if (!context_label.empty()) {
        std::cout << "\n[" << context_label << "] Final selected xi values:\n";
    } else {
        std::cout << "\nFinal selected xi values:\n";
    }
    for (double xi : selected_xi_values) {
        std::cout << "xi = " << format_sigma(xi) << "\n";
    }

    return selected_xi_values;
}

std::vector<double> choose_target_correlation_values(const std::string& context_label = "") {
    std::vector<double> selected_corr_values;

    while (true) {
        if (!context_label.empty()) {
            std::cout << "\n[" << context_label << "]\n";
        }
        std::cout << "Select target node-level correlation corr(R_A,R_B) for uniform_independent\n"
                  << "Allowed range is [-1, 1]. Examples: 0; 0,0.25,0.5,0.75,1; range 0,1,0.25\n> ";

        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "Empty input. Please enter correlation values.\n";
            continue;
        }

        std::vector<double> tmp_selected;
        bool ok = true;

        try {
            if (starts_with_ignore_case(selection_line, "range") || starts_with_ignore_case(selection_line, "r")) {
                std::string rest = trim(selection_line);
                if (starts_with_ignore_case(rest, "range")) {
                    rest = trim(rest.substr(5));
                } else {
                    rest = trim(rest.substr(1));
                }

                std::replace(rest.begin(), rest.end(), ',', ' ');
                std::replace(rest.begin(), rest.end(), ';', ' ');
                std::stringstream range_ss(rest);
                std::vector<std::string> parts;
                std::string part;
                while (range_ss >> part) parts.push_back(part);
                if (parts.size() != 3) {
                    throw std::runtime_error("Range format should be: range start_corr,end_corr,step");
                }

                double start = std::stod(parts[0]);
                double end = std::stod(parts[1]);
                double step = std::stod(parts[2]);
                if (start < -1.0 || start > 1.0 || end < -1.0 || end > 1.0) {
                    throw std::runtime_error("correlation values must be in [-1, 1].");
                }
                if (step <= 0.0) {
                    throw std::runtime_error("correlation step must be greater than 0.");
                }
                if (end < start) {
                    throw std::runtime_error("end_corr must not be smaller than start_corr.");
                }

                const double eps = 1e-10;
                for (double c = start; c <= end + eps; c += step) {
                    tmp_selected.push_back(std::round(c * 10000000000.0) / 10000000000.0);
                }
            } else {
                std::string normalized = selection_line;
                std::replace(normalized.begin(), normalized.end(), ',', ' ');
                std::replace(normalized.begin(), normalized.end(), ';', ' ');
                std::stringstream ss(normalized);
                std::string token;
                while (ss >> token) {
                    size_t pos = 0;
                    double c = std::stod(token, &pos);
                    if (pos != token.size()) {
                        throw std::runtime_error("Invalid correlation value: " + token);
                    }
                    if (c < -1.0 || c > 1.0) {
                        throw std::runtime_error("correlation value must be in [-1, 1]: " + token);
                    }
                    tmp_selected.push_back(c);
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (ok && !tmp_selected.empty()) {
            std::sort(tmp_selected.begin(), tmp_selected.end());
            tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-12;
            }), tmp_selected.end());
            selected_corr_values = tmp_selected;
            break;
        }

        if (ok && tmp_selected.empty()) {
            std::cout << "No correlation value was selected. Please try again.\n";
        }
    }

    std::cout << "\nFinal selected target correlations:\n";
    for (double c : selected_corr_values) {
        std::cout << "corr = " << format_sigma(c) << "\n";
    }
    return selected_corr_values;
}

// ===============================
// 扫描输入文件
// 返回 [(mu, filepath), ...]
// ===============================
std::vector<std::pair<double, fs::path>> scan_input_files(const fs::path& input_dir) {
    std::vector<std::pair<double, fs::path>> mu_file_list;

    if (!fs::exists(input_dir)) {
        std::cerr << "Input directory does not exist: " << input_dir << std::endl;
        return mu_file_list;
    }

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;

        double mu;
        std::string filename = entry.path().filename().string();
        if (!extract_mu(filename, mu)) {
            std::cout << "Skipping file with unrecognized mu: " << filename << std::endl;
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
        throw std::runtime_error("Range format should be: range start_mu,end_mu,step");
    }

    double mu_start = std::stod(parts[0]);
    double mu_end = std::stod(parts[1]);
    double mu_step = std::stod(parts[2]);

    if (mu_step <= 0.0) {
        throw std::runtime_error("mu step must be greater than 0.");
    }

    if (mu_end < mu_start) {
        throw std::runtime_error("end_mu must not be smaller than start_mu.");
    }

    tmp_selected.clear();
    const double eps = 1e-10;
    for (double mu = mu_start; mu <= mu_end + eps; mu += mu_step) {
        double matched_mu = 0.0;
        if (!find_mu_in_available_values(mu, displayed_mu_values, matched_mu)) {
            throw std::runtime_error("mu not found: " + format_mu(mu));
        }
        tmp_selected.push_back(matched_mu);
    }

    std::sort(tmp_selected.begin(), tmp_selected.end());
    tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), tmp_selected.end());

    return true;
}

std::vector<double> choose_mu_values_for_one_sigma(const SigmaMuInfo& sigma_info, const std::string& context_label = "") {
    std::vector<double> selected_mu_values;
    std::vector<double> displayed_mu_values = extract_sorted_mu_values(sigma_info.mu_file_list);

    std::cout << "\n========================================\n";
    std::cout << "Select mu files for sigma = " << format_sigma(sigma_info.sigma) << "\n";
    std::cout << "Input directory: " << sigma_info.sigma_input_dir.string() << "\n";
    std::cout << "Available mu file count: " << displayed_mu_values.size() << "\n";

    if (displayed_mu_values.empty()) {
        std::cout << "No usable mu files under this sigma. This sigma will be skipped.\n";
        return selected_mu_values;
    }

    for (size_t i = 0; i < displayed_mu_values.size(); ++i) {
        std::cout << std::setw(2) << (i + 1)
                  << ". mu = " << format_mu(displayed_mu_values[i]) << "\n";
    }

    while (true) {
        std::cout << "\n[sigma = " << format_sigma(sigma_info.sigma) << "] Select mu values to process "
                  << "(enter all; or enter indices/mu values, e.g. 1,3,5 or 1.400,1.402;\n"
                  << "or enter a range, e.g. range 1.400,1.500,0.005):\n> ";
        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line.empty()) {
            std::cout << "Empty input. Please try again.\n";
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
                            std::cout << "Index out of range: " << token << "\n";
                            ok = false;
                            break;
                        }
                    } else {
                        double target_mu = std::stod(token);
                        double matched_mu = 0.0;
                        if (find_mu_in_available_values(target_mu, displayed_mu_values, matched_mu)) {
                            tmp_selected.push_back(matched_mu);
                        } else {
                            std::cout << "mu not found under this sigma: " << format_mu(target_mu) << "\n";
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

        if (ok && !tmp_selected.empty()) {
            std::sort(tmp_selected.begin(), tmp_selected.end());
            tmp_selected.erase(std::unique(tmp_selected.begin(), tmp_selected.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-12;
            }), tmp_selected.end());

            selected_mu_values = tmp_selected;
            break;
        }

        if (ok && tmp_selected.empty()) {
            std::cout << "No mu value was selected. Please try again.\n";
        }
    }

    std::cout << "\n[sigma = " << format_sigma(sigma_info.sigma) << "] Final selected mu values:\n";
    for (double mu_value : selected_mu_values) {
        std::cout << "mu = " << format_mu(mu_value) << "\n";
    }

    return selected_mu_values;
}

struct SigmaRunPlan {
    SigmaMuInfo sigma_info;
    std::vector<double> selected_mu_values;
    std::vector<double> selected_xi_values;
};

std::vector<SigmaRunPlan> collect_sigma_run_plans(const std::vector<SigmaMuInfo>& sigma_infos) {
    std::vector<SigmaRunPlan> plans;
    plans.reserve(sigma_infos.size());

    std::cout << "\nThe program will now ask per selected sigma: first this sigma's own mu files, then this sigma's xi values.\n";
    std::cout << "It will not show only the common mu values across sigma folders, and it will not ask again during processing.\n";

    for (const auto& info : sigma_infos) {
        if (info.mu_file_list.empty()) {
            std::cout << "\n[sigma = " << format_sigma(info.sigma) << "] No usable mu files. Skipping this sigma.\n";
            continue;
        }

        SigmaRunPlan plan;
        plan.sigma_info = info;
        plan.selected_mu_values = choose_mu_values_for_one_sigma(info);
        if (plan.selected_mu_values.empty()) {
            std::cout << "[sigma = " << format_sigma(info.sigma) << "] No mu selected. Skipping this sigma.\n";
            continue;
        }

        std::string xi_context = "sigma = " + format_sigma(info.sigma) + " xi selection";
        plan.selected_xi_values = choose_cooperativity_xi_values(xi_context);
        if (plan.selected_xi_values.empty()) {
            std::cout << "[sigma = " << format_sigma(info.sigma) << "] No xi selected. Skipping this sigma.\n";
            continue;
        }

        plans.push_back(plan);
    }

    return plans;
}

void print_run_plan_summary(const std::vector<SigmaRunPlan>& plans) {
    std::cout << "\n========================================\n";
    std::cout << "Run plan summary:\n";
    if (plans.empty()) {
        std::cout << "No runnable sigma / xi / mu combinations.\n";
        return;
    }

    long long total_combinations = 0;
    for (const auto& plan : plans) {
        long long combinations = static_cast<long long>(plan.selected_mu_values.size())
                               * static_cast<long long>(plan.selected_xi_values.size());
        total_combinations += combinations;

        std::cout << "\nsigma = " << format_sigma(plan.sigma_info.sigma) << "\n";
        std::cout << "  mu count: " << plan.selected_mu_values.size() << " -> ";
        for (size_t i = 0; i < plan.selected_mu_values.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << format_mu(plan.selected_mu_values[i]);
        }
        std::cout << "\n";

        std::cout << "  xi count: " << plan.selected_xi_values.size() << " -> ";
        for (size_t i = 0; i < plan.selected_xi_values.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << format_sigma(plan.selected_xi_values[i]);
        }
        std::cout << "\n";
        std::cout << "  combinations under this sigma: " << combinations << "\n";
    }

    std::cout << "\nTotal sigma / xi / mu combinations to process: " << total_combinations << "\n";
    std::cout << "========================================\n";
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
        std::cout << "[sigma = " << format_sigma(sigma) << "] missing the following mu values; they will be skipped: ";
        for (size_t i = 0; i < missing_mu_values.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << format_mu(missing_mu_values[i]);
        }
        std::cout << "\n";
    }
}

int get_openmp_max_threads_safe() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_openmp_thread_count_safe(int thread_count) {
#ifdef _OPENMP
    omp_set_num_threads(thread_count);
#else
    (void)thread_count;
#endif
}

int choose_mu_parallel_workers() {
    const int max_threads = std::max(1, get_openmp_max_threads_safe());
    const int default_workers = std::min(8, max_threads);

#ifndef _OPENMP
    std::cout << "\nOpenMP is not enabled in this build. Mu parallelism will run serially with 1 worker.\n";
    std::cout << "To enable mu parallelism, compile with -fopenmp.\n";
    return 1;
#endif

    while (true) {
        std::cout << "\nHow many mu files should run in parallel inside each sigma folder?\n"
                  << "Detected OpenMP max threads = " << max_threads
                  << ". Recommended: 4 or 8 on a shared 24-core server.\n"
                  << "Press Enter to use default " << default_workers << ", or enter a number:\n> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);

        if (line.empty()) {
            std::cout << "Using default mu parallel workers = " << default_workers << "\n";
            return default_workers;
        }

        try {
            int workers = std::stoi(line);
            if (workers < 1) {
                std::cout << "Parallel worker count must be at least 1. Please try again.\n";
                continue;
            }
            if (workers > max_threads) {
                std::cout << "You entered " << workers << ", but OpenMP max threads is " << max_threads
                          << ". Please choose a value <= " << max_threads << ".\n";
                continue;
            }
            return workers;
        } catch (...) {
            std::cout << "Unrecognized input. Please enter a positive integer.\n";
        }
    }
}

// ===============================
// 仿真结果结构体：双疾病 A/B/AB
// ===============================
struct DensitySnapshot {
    double rho_A = 0.0;      // 携带 A 的节点比例：A + AB
    double rho_B = 0.0;      // 携带 B 的节点比例：B + AB
    double rho_AB = 0.0;     // 双感染 AB 的节点比例
    double rho_total = 0.0;  // 至少感染一种疾病的节点比例：A + B + AB
};

struct MetricSummary {
    double overall_avg = std::numeric_limits<double>::quiet_NaN();
    double overall_std_all_points = std::numeric_limits<double>::quiet_NaN();
    double mean_std_over_realizations = std::numeric_limits<double>::quiet_NaN();
    double std_avg_across_realizations = std::numeric_limits<double>::quiet_NaN();

    // Binder 相关统计量，均在测量阶段 t >= T_RELAX 的 rho 时间序列上计算。
    double moment2 = std::numeric_limits<double>::quiet_NaN();       // <rho^2>
    double moment4 = std::numeric_limits<double>::quiet_NaN();       // <rho^4>
    double binder_u4 = std::numeric_limits<double>::quiet_NaN();     // 1 - <rho^4> / (3 <rho^2>^2)

    std::vector<double> realization_avg;
    std::vector<double> realization_std;
    std::vector<double> realization_moment2;
    std::vector<double> realization_moment4;
    std::vector<double> realization_binder_u4;
};

struct SimulationResult {
    MetricSummary total;
    MetricSummary A;
    MetricSummary B;
    MetricSummary AB;

    int zero_density_realizations = 0;
    int nonzero_density_realizations = 0;
};

std::string avg_all_row_from_result(
    const std::string& R_distribution,
    double cooperativity_xi,
    double mu,
    const SimulationResult& sim_result
) {
    const int total_realizations = sim_result.zero_density_realizations + sim_result.nonzero_density_realizations;
    const double P_coexist = (total_realizations > 0)
        ? static_cast<double>(sim_result.nonzero_density_realizations) / static_cast<double>(total_realizations)
        : 0.0;

    std::ostringstream oss;
    oss << R_distribution
        << "," << std::fixed << std::setprecision(6) << cooperativity_xi
        << "," << std::setprecision(3) << mu
        << "," << std::setprecision(10) << sim_result.total.overall_avg
        << "," << std::setprecision(10) << sim_result.A.overall_avg
        << "," << std::setprecision(10) << sim_result.B.overall_avg
        << "," << std::setprecision(10) << sim_result.AB.overall_avg
        << "," << std::setprecision(10) << P_coexist
        << "," << sim_result.zero_density_realizations
        << "," << sim_result.nonzero_density_realizations;
    return oss.str();
}


MetricSummary make_zero_metric_summary() {
    MetricSummary summary;
    summary.overall_avg = 0.0;
    summary.overall_std_all_points = 0.0;
    summary.mean_std_over_realizations = 0.0;
    summary.std_avg_across_realizations = 0.0;
    summary.moment2 = 0.0;
    summary.moment4 = 0.0;
    summary.binder_u4 = 0.0;
    return summary;
}

SimulationResult make_zero_simulation_result(int zero_density_realizations, int nonzero_density_realizations) {
    SimulationResult result;
    result.total = make_zero_metric_summary();
    result.A = make_zero_metric_summary();
    result.B = make_zero_metric_summary();
    result.AB = make_zero_metric_summary();
    result.zero_density_realizations = zero_density_realizations;
    result.nonzero_density_realizations = nonzero_density_realizations;
    return result;
}

MetricSummary summarize_metric(
    const std::vector<double>& all_values,
    const std::vector<double>& realization_avg,
    const std::vector<double>& realization_std,
    const std::vector<double>& realization_moment2,
    const std::vector<double>& realization_moment4,
    const std::vector<double>& realization_binder_u4
) {
    MetricSummary summary;
    summary.realization_avg = realization_avg;
    summary.realization_std = realization_std;
    summary.realization_moment2 = realization_moment2;
    summary.realization_moment4 = realization_moment4;
    summary.realization_binder_u4 = realization_binder_u4;

    if (!all_values.empty()) {
        summary.overall_avg = compute_mean(all_values);
        summary.overall_std_all_points = compute_std(all_values, summary.overall_avg);
        summary.moment2 = compute_moment(all_values, 2);
        summary.moment4 = compute_moment(all_values, 4);
        summary.binder_u4 = compute_binder_u4(all_values);
    }
    if (!realization_std.empty()) {
        summary.mean_std_over_realizations = compute_mean(realization_std);
    }
    if (!realization_avg.empty()) {
        summary.std_avg_across_realizations = compute_std(
            realization_avg,
            compute_mean(realization_avg)
        );
    }
    return summary;
}

DensitySnapshot count_density(const std::vector<unsigned char>& state) {
    int count_A = 0;
    int count_B = 0;
    int count_AB = 0;
    int count_total = 0;

    for (unsigned char x : state) {
        bool hasA = (x & 1) != 0;
        bool hasB = (x & 2) != 0;
        if (hasA) ++count_A;
        if (hasB) ++count_B;
        if (hasA && hasB) ++count_AB;
        if (hasA || hasB) ++count_total;
    }

    DensitySnapshot d;
    d.rho_A = static_cast<double>(count_A) / static_cast<double>(N);
    d.rho_B = static_cast<double>(count_B) / static_cast<double>(N);
    d.rho_AB = static_cast<double>(count_AB) / static_cast<double>(N);
    d.rho_total = static_cast<double>(count_total) / static_cast<double>(N);
    return d;
}

// 原代码使用的是离散时间 Bernoulli 感染逻辑：
// P = 1 - (1 - lambda)^m。
// 因此 lambda 必须作为“单边感染概率”使用，理论上应在 [0, 1]。
// 为了避免你以后手动改参数时出现非法概率，这里做截断保护。
// 如果你想严格检查参数，也可以把 std::clamp 改成抛出异常。
double bounded_edge_probability(double p) {
    return std::clamp(p, 0.0, 1.0);
}

double infection_probability(double edge_prob, int infected_neighbors) {
    if (infected_neighbors <= 0) return 0.0;
    edge_prob = bounded_edge_probability(edge_prob);
    return 1.0 - std::pow(1.0 - edge_prob, infected_neighbors);
}

double pearson_correlation(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size() || x.empty()) return 0.0;
    double mean_x = compute_mean(x);
    double mean_y = compute_mean(y);
    double cov = 0.0;
    double var_x = 0.0;
    double var_y = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double dx = x[i] - mean_x;
        double dy = y[i] - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    if (var_x <= 0.0 || var_y <= 0.0) return 0.0;
    return cov / std::sqrt(var_x * var_y);
}

std::vector<double> make_correlated_R_perm_B(
    const std::vector<double>& R_values,
    const std::vector<double>& R_perm_A,
    double target_correlation,
    std::mt19937_64& rng
) {
    const double corr = std::clamp(target_correlation, -1.0, 1.0);

    if (corr >= 1.0 - 1e-12) {
        return R_perm_A;
    }

    // Rank-based Gaussian-copula style construction:
    // score_B = corr * z(R_A) + sqrt(1-corr^2) * noise.
    // Then the sorted uniform R values are assigned by score_B rank.
    // This keeps the exact same one-dimensional uniform R distribution, while making
    // corr(R_A, R_B) close to the requested node-level correlation.
    std::vector<double> sorted_R = R_values;
    std::sort(sorted_R.begin(), sorted_R.end());

    const double mean_A = compute_mean(R_perm_A);
    double var_A = 0.0;
    for (double v : R_perm_A) {
        double dv = v - mean_A;
        var_A += dv * dv;
    }
    double std_A = (R_perm_A.empty() || var_A <= 0.0)
        ? 1.0
        : std::sqrt(var_A / static_cast<double>(R_perm_A.size()));

    std::normal_distribution<double> normal01(0.0, 1.0);
    const double noise_weight = std::sqrt(std::max(0.0, 1.0 - corr * corr));

    std::vector<std::pair<double, int>> score_index;
    score_index.reserve(R_perm_A.size());
    for (int i = 0; i < static_cast<int>(R_perm_A.size()); ++i) {
        double zA = (R_perm_A[i] - mean_A) / std_A;
        double score = corr * zA + noise_weight * normal01(rng);
        score_index.push_back({score, i});
    }

    std::sort(score_index.begin(), score_index.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    std::vector<double> R_perm_B(R_perm_A.size(), 0.0);
    for (size_t rank = 0; rank < score_index.size(); ++rank) {
        R_perm_B[score_index[rank].second] = sorted_R[rank];
    }

    return R_perm_B;
}

struct DiseaseCounts {
    int count_A = 0;
    int count_B = 0;
    int count_AB = 0;
    int count_total = 0;

    bool both_diseases_present() const {
        return count_A > 0 && count_B > 0;
    }

    bool single_disease_only() const {
        return (count_A > 0 && count_B == 0) || (count_A == 0 && count_B > 0);
    }

    bool fully_extinct() const {
        return count_total == 0;
    }
};

DiseaseCounts count_diseases(const std::vector<unsigned char>& state) {
    DiseaseCounts c;
    for (unsigned char x : state) {
        bool hasA = (x & 1) != 0;
        bool hasB = (x & 2) != 0;
        if (hasA) ++c.count_A;
        if (hasB) ++c.count_B;
        if (hasA && hasB) ++c.count_AB;
        if (hasA || hasB) ++c.count_total;
    }
    return c;
}

void place_ab_activation_seed(
    std::vector<unsigned char>& state,
    std::mt19937_64& rng,
    std::uniform_int_distribution<int>& rand_node
) {
    // 放入一个 AB 节点。若随机位置原来已有 A 或 B，直接覆盖成 AB。
    // 这样可以保证激活后 A 和 B 两种疾病都再次存在。
    state[rand_node(rng)] = 3;  // 3 = AB
}

InitialConditionConfig choose_initial_condition_config() {
    while (true) {
        std::cout << "\nSelect initial infection state:\n";
        std::cout << "  1. All nodes are initially infected as AB\n";
        std::cout << "  2. Random 0.2% nodes are initially infected as AB; all other nodes are susceptible\n";
        std::cout << "> ";

        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line == "1") {
            auto config = make_all_ab_initial_condition();
            std::cout << "Initial condition selected: " << config.description << "\n";
            return config;
        }
        if (selection_line == "2") {
            auto config = make_random_ab_fraction_initial_condition();
            int seed_count = std::max(1, static_cast<int>(std::round(N * config.ab_fraction)));
            std::cout << "Initial condition selected: " << config.description
                      << " (AB seed count = " << seed_count << " / " << N << ")\n";
            return config;
        }

        std::cout << "Invalid input. Please enter 1 or 2.\n";
    }
}

RAssignmentConfig choose_r_assignment_config() {
    while (true) {
        std::cout << "\nSelect R assignment mode for the two diseases:\n";
        std::cout << "  1. Disease A and disease B use the same R assignment\n";
        std::cout << "  2. Disease A and disease B use different R assignments; R values are randomly assigned twice\n";
        std::cout << "> ";

        std::string selection_line;
        std::getline(std::cin, selection_line);
        selection_line = trim(selection_line);

        if (selection_line == "1") {
            auto config = make_shared_r_assignment();
            std::cout << "R assignment selected: " << config.description << "\n";
            return config;
        }
        if (selection_line == "2") {
            auto config = make_independent_r_assignment();
            std::cout << "R assignment selected: " << config.description << "\n";
            return config;
        }

        std::cout << "Invalid input. Please enter 1 or 2.\n";
    }
}

void initialize_state(
    std::vector<unsigned char>& state,
    const InitialConditionConfig& initial_config,
    std::mt19937_64& rng
) {
    if (initial_config.mode == InitialConditionMode::ALL_AB) {
        std::fill(state.begin(), state.end(), static_cast<unsigned char>(3));
        return;
    }

    std::fill(state.begin(), state.end(), static_cast<unsigned char>(0));
    int seed_count = std::max(1, static_cast<int>(std::round(static_cast<double>(N) * initial_config.ab_fraction)));
    seed_count = std::min(seed_count, N);

    std::vector<int> node_indices(N);
    std::iota(node_indices.begin(), node_indices.end(), 0);
    std::shuffle(node_indices.begin(), node_indices.end(), rng);

    for (int i = 0; i < seed_count; ++i) {
        state[node_indices[i]] = 3;  // 3 = AB
    }
}

// ===============================
// 仿真函数：双疾病协同 SIS
// 状态编码：0=S, 1=A, 2=B, 3=AB
// ===============================
SimulationResult run_simulation(
    const std::vector<double>& R_values,
    double mu,
    double recovery_rate,
    double cooperativity_xi,
    int realization_count,
    std::ofstream& fout_avg_each_realization,
    int file_idx,
    int total_files,
    const std::vector<std::vector<int>>& neighbors,
    std::mt19937_64& rng,
    double sigma,
    const std::string& R_distribution,
    bool use_activation_seed,
    const InitialConditionConfig& initial_config,
    const RAssignmentConfig& r_assignment_config
) {
    std::vector<double> total_collect_all;
    std::vector<double> A_collect_all;
    std::vector<double> B_collect_all;
    std::vector<double> AB_collect_all;

    total_collect_all.reserve(static_cast<size_t>(T_MEASURE) * realization_count);
    A_collect_all.reserve(static_cast<size_t>(T_MEASURE) * realization_count);
    B_collect_all.reserve(static_cast<size_t>(T_MEASURE) * realization_count);
    AB_collect_all.reserve(static_cast<size_t>(T_MEASURE) * realization_count);

    std::vector<double> total_avg_each, total_std_each;
    std::vector<double> A_avg_each, A_std_each;
    std::vector<double> B_avg_each, B_std_each;
    std::vector<double> AB_avg_each, AB_std_each;

    std::vector<double> total_m2_each, total_m4_each, total_binder_each;
    std::vector<double> A_m2_each, A_m4_each, A_binder_each;
    std::vector<double> B_m2_each, B_m4_each, B_binder_each;
    std::vector<double> AB_m2_each, AB_m4_each, AB_binder_each;

    total_avg_each.reserve(realization_count);
    total_std_each.reserve(realization_count);
    total_m2_each.reserve(realization_count);
    total_m4_each.reserve(realization_count);
    total_binder_each.reserve(realization_count);
    A_avg_each.reserve(realization_count);
    A_std_each.reserve(realization_count);
    A_m2_each.reserve(realization_count);
    A_m4_each.reserve(realization_count);
    A_binder_each.reserve(realization_count);
    B_avg_each.reserve(realization_count);
    B_std_each.reserve(realization_count);
    B_m2_each.reserve(realization_count);
    B_m4_each.reserve(realization_count);
    B_binder_each.reserve(realization_count);
    AB_avg_each.reserve(realization_count);
    AB_std_each.reserve(realization_count);
    AB_m2_each.reserve(realization_count);
    AB_m4_each.reserve(realization_count);
    AB_binder_each.reserve(realization_count);

    int zero_density_realizations = 0;
    int nonzero_density_realizations = 0;

    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> rand_node(0, N - 1);

    auto push_zero_realization_stats = [&]() {
        total_avg_each.push_back(0.0);
        total_std_each.push_back(0.0);
        total_m2_each.push_back(0.0);
        total_m4_each.push_back(0.0);
        total_binder_each.push_back(0.0);

        A_avg_each.push_back(0.0);
        A_std_each.push_back(0.0);
        A_m2_each.push_back(0.0);
        A_m4_each.push_back(0.0);
        A_binder_each.push_back(0.0);

        B_avg_each.push_back(0.0);
        B_std_each.push_back(0.0);
        B_m2_each.push_back(0.0);
        B_m4_each.push_back(0.0);
        B_binder_each.push_back(0.0);

        AB_avg_each.push_back(0.0);
        AB_std_each.push_back(0.0);
        AB_m2_each.push_back(0.0);
        AB_m4_each.push_back(0.0);
        AB_binder_each.push_back(0.0);
    };

    auto write_avg_each_realization_row = [&] (int realization_index) {
        fout_avg_each_realization << R_distribution
                                  << "," << std::fixed << std::setprecision(6) << cooperativity_xi
                                  << "," << std::setprecision(3) << mu
                                  << "," << realization_index
                                  << "," << std::setprecision(10) << total_avg_each.back()
                                  << "," << std::setprecision(10) << A_avg_each.back()
                                  << "," << std::setprecision(10) << B_avg_each.back()
                                  << "," << std::setprecision(10) << AB_avg_each.back() << "\n";
    };

    auto push_one_realization_stats = [](
        const std::vector<double>& values,
        std::vector<double>& avg_vec,
        std::vector<double>& std_vec,
        std::vector<double>& moment2_vec,
        std::vector<double>& moment4_vec,
        std::vector<double>& binder_vec
    ) {
        double avg = compute_mean(values);
        double stdv = compute_std(values, avg);
        double m2 = compute_moment(values, 2);
        double m4 = compute_moment(values, 4);
        double u4 = compute_binder_u4(values);
        avg_vec.push_back(avg);
        std_vec.push_back(stdv);
        moment2_vec.push_back(m2);
        moment4_vec.push_back(m4);
        binder_vec.push_back(u4);
    };

    for (int r_id = 0; r_id < realization_count; ++r_id) {
        std::cout << "[sigma=" << format_sigma(sigma) << "] [" << file_idx << "/" << total_files
                  << "] mu=" << format_mu(mu)
                  << " | realization " << (r_id + 1) << "/" << realization_count << "\n";

        std::vector<double> R_perm_A = R_values;
        std::shuffle(R_perm_A.begin(), R_perm_A.end(), rng);

        std::vector<double> R_perm_B;
        if (r_assignment_config.mode == RAssignmentMode::SHARED_R) {
            // Disease A and disease B use the same R assignment.
            R_perm_B = R_perm_A;
        } else if (r_assignment_config.use_target_correlation) {
            // Correlated uniform_independent mode:
            // keep the exact same uniform R distribution for A and B, but control
            // the node-level Pearson correlation between R_A[i] and R_B[i].
            R_perm_B = make_correlated_R_perm_B(
                R_values,
                R_perm_A,
                r_assignment_config.target_correlation,
                rng
            );

            if (r_id == 0) {
                double actual_corr = pearson_correlation(R_perm_A, R_perm_B);
                std::cout << "    target corr(R_A,R_B)="
                          << std::fixed << std::setprecision(4) << r_assignment_config.target_correlation
                          << ", sample actual corr=" << std::setprecision(4) << actual_corr << "\n";
            }
        } else {
            // Original independent mode: same R_values file, independently shuffled twice.
            R_perm_B = R_values;
            std::shuffle(R_perm_B.begin(), R_perm_B.end(), rng);
        }

        // lambda_A_i / lambda_B_i 是节点 i 对疾病 A/B 的基础单边感染概率。
        // ER 网络平均度为 ER_MEAN_DEGREE = 4，因此沿用文献网络模拟的归一化：
        // R_i = <k> * lambda_i / beta  =>  lambda_i = R_i * beta / <k>。
        // 协同感染时，单边感染概率分别为 xi * lambda_A_i 或 xi * lambda_B_i。
        std::vector<double> lambdas_A(N);
        std::vector<double> lambdas_B(N);
        for (int i = 0; i < N; ++i) {
            lambdas_A[i] = R_perm_A[i] * recovery_rate / ER_MEAN_DEGREE;
            lambdas_B[i] = R_perm_B[i] * recovery_rate / ER_MEAN_DEGREE;
        }

        // 初始条件由程序启动时选择：
        // 1) 全部节点为 AB；
        // 2) 随机 0.2% 节点为 AB，其余为 S。
        std::vector<unsigned char> state(N, 0);
        initialize_state(state, initial_config, rng);
        std::vector<unsigned char> new_state(N, 0);

        std::vector<double> total_collect_one;
        std::vector<double> A_collect_one;
        std::vector<double> B_collect_one;
        std::vector<double> AB_collect_one;
        total_collect_one.reserve(T_MEASURE);
        A_collect_one.reserve(T_MEASURE);
        B_collect_one.reserve(T_MEASURE);
        AB_collect_one.reserve(T_MEASURE);

        bool zero_density_realization = false;
        int stop_time = -1;
        DiseaseCounts stop_counts;

        for (int t = 0; t < T_MAX; ++t) {
            if (t % 10000 == 0) {
                double progress = 100.0 * static_cast<double>(t) / static_cast<double>(T_MAX);
                std::cout << "    step " << t << "/" << T_MAX
                          << " (" << std::fixed << std::setprecision(1) << progress << "%)\n";
            }

            std::fill(new_state.begin(), new_state.end(), 0);

            for (int i = 0; i < N; ++i) {
                const unsigned char current = state[i];
                const bool hasA = (current & 1) != 0;
                const bool hasB = (current & 2) != 0;

                int neighbors_with_A = 0;
                int neighbors_with_B = 0;
                for (int nb : neighbors[i]) {
                    if ((state[nb] & 1) != 0) ++neighbors_with_A;  // A 或 AB 邻居
                    if ((state[nb] & 2) != 0) ++neighbors_with_B;  // B 或 AB 邻居
                }

                // 1) 恢复：A 和 B 两种感染独立恢复，概率均为 beta。
                bool nextA = hasA;
                bool nextB = hasB;
                if (hasA && uni01(rng) < recovery_rate) nextA = false;
                if (hasB && uni01(rng) < recovery_rate) nextB = false;

                // 2) 感染：使用当前状态判断是基础感染还是协同感染。
                // - S 感染 A：lambda_A_i
                // - S 感染 B：lambda_B_i
                // - B 感染 A 变 AB：xi * lambda_A_i
                // - A 感染 B 变 AB：xi * lambda_B_i
                if (!hasA && neighbors_with_A > 0) {
                    double edge_prob_A = hasB ? cooperativity_xi * lambdas_A[i] : lambdas_A[i];
                    double prob_A = infection_probability(edge_prob_A, neighbors_with_A);
                    if (uni01(rng) < prob_A) nextA = true;
                }

                if (!hasB && neighbors_with_B > 0) {
                    double edge_prob_B = hasA ? cooperativity_xi * lambdas_B[i] : lambdas_B[i];
                    double prob_B = infection_probability(edge_prob_B, neighbors_with_B);
                    if (uni01(rng) < prob_B) nextB = true;
                }

                unsigned char updated = 0;
                if (nextA) updated |= 1;
                if (nextB) updated |= 2;
                new_state[i] = updated;
            }
            state.swap(new_state);

            DiseaseCounts counts = count_diseases(state);
            if (!counts.both_diseases_present()) {
                if (use_activation_seed) {
                    // 激活种子模式：A 或 B 任意一种消失时，随机补入一个 AB 节点，继续运行。
                    // 这覆盖两种情况：全灭 count_total=0，以及只剩单疾病 single_disease_only=true。
                    place_ab_activation_seed(state, rng, rand_node);
                } else {
                    // 非激活种子模式：只要系统只剩 A、只剩 B 或全灭，就立刻结束当前 realization。
                    // 该 realization 在 avg_each_realization 中记为 0，不再重跑。
                    zero_density_realization = true;
                    stop_time = t;
                    stop_counts = counts;
                    break;
                }
            }

            DensitySnapshot d = count_density(state);

            if (t >= T_RELAX) {
                total_collect_one.push_back(d.rho_total);
                A_collect_one.push_back(d.rho_A);
                B_collect_one.push_back(d.rho_B);
                AB_collect_one.push_back(d.rho_AB);

            }
        }

        if (zero_density_realization) {
            ++zero_density_realizations;
            push_zero_realization_stats();
            write_avg_each_realization_row(r_id + 1);

            std::cout << "    Realization " << (r_id + 1)
                      << " stopped and recorded as zero density: t=" << stop_time
                      << ", count_A=" << stop_counts.count_A
                      << ", count_B=" << stop_counts.count_B
                      << ", count_AB=" << stop_counts.count_AB
                      << ", count_total=" << stop_counts.count_total << "\n";
            continue;
        }

        total_collect_all.insert(total_collect_all.end(), total_collect_one.begin(), total_collect_one.end());
        A_collect_all.insert(A_collect_all.end(), A_collect_one.begin(), A_collect_one.end());
        B_collect_all.insert(B_collect_all.end(), B_collect_one.begin(), B_collect_one.end());
        AB_collect_all.insert(AB_collect_all.end(), AB_collect_one.begin(), AB_collect_one.end());


        push_one_realization_stats(total_collect_one, total_avg_each, total_std_each, total_m2_each, total_m4_each, total_binder_each);
        push_one_realization_stats(A_collect_one, A_avg_each, A_std_each, A_m2_each, A_m4_each, A_binder_each);
        push_one_realization_stats(B_collect_one, B_avg_each, B_std_each, B_m2_each, B_m4_each, B_binder_each);
        push_one_realization_stats(AB_collect_one, AB_avg_each, AB_std_each, AB_m2_each, AB_m4_each, AB_binder_each);
        write_avg_each_realization_row(r_id + 1);
        ++nonzero_density_realizations;
    }

    const int zero_threshold_count = realization_count / 2;
    if (zero_density_realizations > zero_threshold_count) {
        std::cout << "    mu=" << format_mu(mu)
                  << " has zero-density realizations above half threshold: "
                  << zero_density_realizations << "/" << realization_count
                  << " > " << zero_threshold_count
                  << ". The mu-level avg_rho_* values are set to zero.\n";
        return make_zero_simulation_result(zero_density_realizations, nonzero_density_realizations);
    }

    if (nonzero_density_realizations == 0) {
        std::cout << "    mu=" << format_mu(mu)
                  << " has no non-zero realizations. The mu-level result is set to zero.\n";
        return make_zero_simulation_result(zero_density_realizations, nonzero_density_realizations);
    }

    SimulationResult result;
    result.total = summarize_metric(total_collect_all, total_avg_each, total_std_each, total_m2_each, total_m4_each, total_binder_each);
    result.A = summarize_metric(A_collect_all, A_avg_each, A_std_each, A_m2_each, A_m4_each, A_binder_each);
    result.B = summarize_metric(B_collect_all, B_avg_each, B_std_each, B_m2_each, B_m4_each, B_binder_each);
    result.AB = summarize_metric(AB_collect_all, AB_avg_each, AB_std_each, AB_m2_each, AB_m4_each, AB_binder_each);
    result.zero_density_realizations = zero_density_realizations;
    result.nonzero_density_realizations = nonzero_density_realizations;
    return result;
}


// ===============================
// avg_all_mu.csv parsing for auto skip / auto scan
// ===============================
struct AvgAllParsedRecord {
    double mu = 0.0;
    double avg_rho_total = 0.0;
    double P_coexist = 0.0;
    std::string line;
};

std::map<std::string, AvgAllParsedRecord> read_avg_all_mu_records(const fs::path& avg_all_mu_path) {
    std::map<std::string, AvgAllParsedRecord> records;
    if (!fs::exists(avg_all_mu_path)) return records;

    std::ifstream fin(avg_all_mu_path);
    if (!fin.is_open()) return records;

    std::string header_line;
    if (!std::getline(fin, header_line)) return records;
    auto header = split_csv_simple(trim(header_line));
    int mu_col = find_column_index(header, "mu");
    int rho_col = find_column_index(header, "avg_rho_total");
    int p_col = find_column_index(header, "P_coexist");
    if (mu_col < 0 || rho_col < 0 || p_col < 0) return records;

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        auto parts = split_csv_simple(line);
        if (static_cast<int>(parts.size()) <= std::max({mu_col, rho_col, p_col})) continue;
        try {
            AvgAllParsedRecord rec;
            rec.mu = std::stod(parts[mu_col]);
            rec.avg_rho_total = std::stod(parts[rho_col]);
            rec.P_coexist = std::stod(parts[p_col]);
            rec.line = line;
            records[path_token_from_mu(rec.mu)] = rec;
        } catch (...) {
            continue;
        }
    }
    return records;
}

bool existing_mu_has_valid_nonzero_result(
    const std::map<std::string, AvgAllParsedRecord>& existing_records,
    double mu
) {
    auto it = existing_records.find(path_token_from_mu(mu));
    if (it == existing_records.end()) return false;
    return it->second.avg_rho_total > 0.0;
}

// ===============================
// 处理单个 sigma 文件夹
// sigma 按顺序处理；在同一个 sigma 内，多个 mu 文件并行处理。
// 每个 mu 写入自己的独立输出文件夹，避免并行写同一个 CSV 导致结果混乱。
// 所有 mu 完成后，再汇总 avg_all_mu。
// ===============================
void process_one_sigma_folder(
    const SigmaMuInfo& sigma_info,
    const std::vector<double>& selected_mu_values,
    const std::vector<std::vector<int>>& neighbors,
    double recovery_rate,
    double cooperativity_xi,
    bool use_activation_seed,
    const InitialConditionConfig& initial_config,
    const RAssignmentConfig& r_assignment_config,
    int realization_count,
    int mu_parallel_workers
) {
    double sigma = sigma_info.sigma;
    const fs::path& sigma_input_dir = sigma_info.sigma_input_dir;
    const auto& mu_file_list = sigma_info.mu_file_list;

    if (mu_file_list.empty()) {
        std::cout << "\n[sigma = " << format_sigma(sigma) << "] No usable mu files found. Skipping.\n";
        return;
    }

    std::vector<std::pair<double, fs::path>> selected_files =
        filter_mu_files_by_selected_values(mu_file_list, selected_mu_values);
    print_missing_mu_for_sigma(sigma, mu_file_list, selected_mu_values);

    if (selected_files.empty()) {
        std::cout << "[sigma = " << format_sigma(sigma) << "] None of the selected mu values exist in this folder. Skipping.\n";
        return;
    }

    const bool is_uniform_input = is_uniform_folder_name(sigma_input_dir.filename().string());
    const std::string xi_token = "xi_" + path_token_from_double(cooperativity_xi);
    const std::string group_label = group_label_for_output(is_uniform_input, sigma, r_assignment_config);
    const std::string branch_label = branch_label_for_output(initial_config);
    const std::string R_distribution = distribution_label_for_output(is_uniform_input, sigma);
    const std::string file_tag = xi_token + "_" + group_label + "_" + branch_label;

    // New compact output structure:
    // sis_double_er_k4_mu_output / xi_* / group / branch / avg_all_mu.csv
    // The aggregate avg_all_mu.csv is updated cumulatively: new mu rows are added,
    // existing non-overlapping mu rows are kept, and duplicate mu rows are replaced by the new result.
    fs::path output_dir = fs::path(base_output_dir) / xi_token / group_label / branch_label;
    fs::create_directories(output_dir);

    fs::path avg_all_mu_path = output_dir / "avg_all_mu.csv";
    fs::path run_history_path = output_dir / "run_history.csv";

    // Mu-level checkpoint/resume rule:
    // - If this mu already has avg_rho_total > 0 in avg_all_mu.csv, skip it.
    // - If this mu is missing or has avg_rho_total == 0, run it and replace/update the row.
    auto existing_records_for_skip = read_avg_all_mu_records(avg_all_mu_path);
    int skipped_valid_mu_count = 0;
    int rerun_zero_mu_count = 0;
    std::vector<std::pair<double, fs::path>> files_to_run;
    files_to_run.reserve(selected_files.size());
    for (const auto& item : selected_files) {
        double mu = item.first;
        auto it = existing_records_for_skip.find(path_token_from_mu(mu));
        if (it != existing_records_for_skip.end()) {
            if (it->second.avg_rho_total > 0.0) {
                ++skipped_valid_mu_count;
                continue;
            }
            ++rerun_zero_mu_count;
        }
        files_to_run.push_back(item);
    }

    int originally_selected_file_count = static_cast<int>(selected_files.size());
    selected_files = std::move(files_to_run);

    std::cout << "\n========================================\n";
    std::cout << "Start processing sigma = " << format_sigma(sigma) << "\n";
    std::cout << "Input directory: " << sigma_input_dir.string() << "\n";
    std::cout << "Output directory: " << output_dir.string() << "\n";
    std::cout << "Output group: " << group_label << "\n";
    std::cout << "Output branch: " << branch_label << "\n";
    std::cout << "Input distribution: " << (is_uniform_input ? "uniform" : "sigma_scan") << "\n";
    std::cout << "Initial condition: " << initial_config.description << "\n";
    std::cout << "R assignment mode: " << r_assignment_config.description << "\n";
    std::cout << "mu file count under this input folder: " << mu_file_list.size() << "\n";
    std::cout << "mu values requested in this scan level: " << originally_selected_file_count << "\n";
    std::cout << "mu values skipped because avg_rho_total > 0 already exists: " << skipped_valid_mu_count << "\n";
    std::cout << "mu values with old avg_rho_total == 0, scheduled for rerun: " << rerun_zero_mu_count << "\n";
    std::cout << "mu values to process in this run: " << selected_files.size() << "\n";
    std::cout << "Mu parallel workers for this sigma: " << mu_parallel_workers << "\n";
    std::cout << "Each mu will be written into its own subfolder under this output directory.\n";

    if (selected_files.empty()) {
        std::cout << "All requested mu values already have avg_rho_total > 0. Nothing to run for this scan level.\n";
        return;
    }

    int total_files = static_cast<int>(selected_files.size());
    mu_parallel_workers = std::max(1, std::min(mu_parallel_workers, total_files));
    set_openmp_thread_count_safe(mu_parallel_workers);

    std::vector<unsigned long long> simulation_seeds(total_files, 0ULL);
    if (FIX_SIMULATION_SEED) {
        for (int idx = 0; idx < total_files; ++idx) {
            simulation_seeds[idx] = make_deterministic_run_seed(
                SIMULATION_SEED,
                sigma,
                cooperativity_xi,
                selected_files[idx].first,
                idx + 1
            );
        }
    } else {
        std::random_device rd;
        for (int idx = 0; idx < total_files; ++idx) {
            simulation_seeds[idx] =
                (static_cast<unsigned long long>(rd()) << 32) ^
                static_cast<unsigned long long>(rd()) ^
                static_cast<unsigned long long>(idx + 1);
        }
    }

    std::vector<SimulationResult> sim_results(total_files);
    std::vector<char> success(total_files, 0);
    std::vector<std::string> error_messages(total_files);
    std::vector<fs::path> mu_output_dirs(total_files);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mu_parallel_workers)
#endif
    for (int idx = 0; idx < total_files; ++idx) {
        double mu = selected_files[idx].first;
        fs::path file = selected_files[idx].second;
        const std::string mu_token = "mu_" + path_token_from_mu(mu);
        const std::string mu_file_tag = file_tag + "_" + mu_token;
        fs::path mu_output_dir = output_dir / mu_token;
        mu_output_dirs[idx] = mu_output_dir;

        try {
            fs::create_directories(mu_output_dir);

            fs::path avg_mu_path = mu_output_dir / "avg_mu.csv";
            fs::path avg_each_realization_path = mu_output_dir / "avg_each_realization.csv";

            {
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    std::cout << "\n==== [sigma=" << format_sigma(sigma) << "] Start processing mu = "
                              << format_mu(mu) << " [" << (idx + 1) << "/" << total_files << "] ===="
                              << "\nOutput subfolder: " << mu_output_dir.string() << "\n";
                }
            }

            auto R_values = load_R_values(file);
            if (static_cast<int>(R_values.size()) != N) {
                std::ostringstream err;
                err << "Data error: " << file.string()
                    << "; Read length = " << R_values.size()
                    << ", required length = " << N;
                throw std::runtime_error(err.str());
            }

            std::ofstream fout_avg_mu(avg_mu_path);
            std::ofstream fout_avg_each_realization(avg_each_realization_path);

            if (!fout_avg_mu.is_open() || !fout_avg_each_realization.is_open()) {
                throw std::runtime_error("Cannot create output files in: " + mu_output_dir.string());
            }

            fout_avg_mu << avg_all_header() << "\n";
            fout_avg_each_realization << avg_each_realization_header() << "\n";

            std::mt19937_64 local_rng(simulation_seeds[idx]);
            SimulationResult sim_result = run_simulation(
                R_values,
                mu,
                recovery_rate,
                cooperativity_xi,
                realization_count,
                fout_avg_each_realization,
                idx + 1,
                total_files,
                neighbors,
                local_rng,
                sigma,
                R_distribution,
                use_activation_seed,
                initial_config,
                r_assignment_config
            );

            fout_avg_mu << avg_all_row_from_result(R_distribution, cooperativity_xi, mu, sim_result) << "\n";

            sim_results[idx] = std::move(sim_result);
            success[idx] = 1;

            {
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    std::cout << "==== [sigma=" << format_sigma(sigma) << "] Finished mu = "
                              << format_mu(mu) << " [" << (idx + 1) << "/" << total_files << "] ====\n";
                }
            }
        } catch (const std::exception& e) {
            error_messages[idx] = e.what();
            {
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    std::cerr << "[sigma=" << format_sigma(sigma) << "] mu=" << format_mu(mu)
                              << " failed: " << e.what() << "\n";
                }
            }
        }
    }

    std::vector<AvgAllLineRecord> new_avg_all_records;
    int success_count = 0;
    for (int idx = 0; idx < total_files; ++idx) {
        if (!success[idx]) continue;
        ++success_count;
        double mu = selected_files[idx].first;
        const SimulationResult& sim_result = sim_results[idx];
        new_avg_all_records.push_back({
            mu,
            avg_all_row_from_result(R_distribution, cooperativity_xi, mu, sim_result)
        });
    }

    merge_avg_all_mu_file(avg_all_mu_path, new_avg_all_records);

    const int failed_count = total_files - success_count;
    append_run_history(
        run_history_path,
        sigma,
        cooperativity_xi,
        is_uniform_input,
        group_label,
        branch_label,
        initial_config,
        r_assignment_config,
        selected_files,
        success_count,
        failed_count,
        realization_count,
        mu_parallel_workers
    );

    std::cout << "\n[sigma = " << format_sigma(sigma) << "] Processing completed.\n";
    std::cout << "Successful mu runs: " << success_count << "/" << total_files << "\n";
    std::cout << "Aggregate avg_all_mu file:\n";
    std::cout << "1. " << avg_all_mu_path.string() << "\n";
    std::cout << "Per-mu output folders are under:\n";
    std::cout << "2. " << output_dir.string() << "/mu_*\n";

    bool has_errors = false;
    for (int idx = 0; idx < total_files; ++idx) {
        if (!error_messages[idx].empty()) {
            if (!has_errors) {
                std::cout << "\nFailed mu runs under sigma = " << format_sigma(sigma) << ":\n";
                has_errors = true;
            }
            std::cout << "mu = " << format_mu(selected_files[idx].first)
                      << " -> " << error_messages[idx] << "\n";
        }
    }
}


// ===============================
// 新的前期选择流程：xi -> group -> branch -> mu -> auto realization -> parallel workers
// ===============================
struct InteractiveRunTask {
    double cooperativity_xi = 1.0;
    std::string group_label;
    std::string branch_label;
    SigmaMuInfo sigma_info;
    std::vector<double> selected_mu_values;
    InitialConditionConfig initial_config;
    RAssignmentConfig r_assignment_config;
    int realization_count = DEFAULT_REALIZATION;
};

bool is_uniform_sigma_info(const SigmaMuInfo& info) {
    return is_uniform_folder_name(info.sigma_input_dir.filename().string());
}

bool is_sigma0_sigma_info(const SigmaMuInfo& info) {
    return !is_uniform_sigma_info(info) && std::abs(info.sigma) < 1e-12;
}

bool find_sigma_info_for_group(
    const std::vector<SigmaMuInfo>& sigma_infos,
    const std::string& group_label,
    SigmaMuInfo& out_info
) {
    for (const auto& info : sigma_infos) {
        if (group_label == "sigma0_shared" && is_sigma0_sigma_info(info)) {
            out_info = info;
            return true;
        }
        if ((group_label == "uniform_shared" || group_label == "uniform_independent") && is_uniform_sigma_info(info)) {
            out_info = info;
            return true;
        }
    }
    return false;
}

RAssignmentConfig r_assignment_for_group(const std::string& group_label) {
    if (group_label == "uniform_independent") {
        return make_independent_r_assignment();
    }
    return make_shared_r_assignment();
}

std::vector<std::string> choose_experiment_groups() {
    const std::vector<std::string> all_groups = {
        "sigma0_shared",
        "uniform_shared",
        "uniform_independent"
    };

    while (true) {
        std::cout << "\nSelect experiment group:\n";
        std::cout << "  1. sigma0_shared          homogeneous sigma=0, shared R\n";
        std::cout << "  2. uniform_shared         uniform heterogeneous R, shared R\n";
        std::cout << "  3. uniform_independent    uniform heterogeneous R, independent R\n";
        std::cout << "  4. all                    all three groups\n";
        std::cout << "> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        if (line == "all" || line == "ALL" || line == "4") {
            return all_groups;
        }

        std::vector<std::string> selected;
        std::set<std::string> seen;
        bool ok = true;
        for (const auto& token : split(line, ',')) {
            std::string group;
            if (token == "1" || token == "sigma0_shared") group = "sigma0_shared";
            else if (token == "2" || token == "uniform_shared") group = "uniform_shared";
            else if (token == "3" || token == "uniform_independent") group = "uniform_independent";
            else {
                std::cout << "Unrecognized group selection: " << token << "\n";
                ok = false;
                break;
            }
            if (!seen.count(group)) {
                selected.push_back(group);
                seen.insert(group);
            }
        }

        if (ok && !selected.empty()) return selected;
        std::cout << "No valid group selected. Please try again.\n";
    }
}

std::vector<InitialConditionConfig> choose_branch_configs() {
    while (true) {
        std::cout << "\nSelect branch:\n";
        std::cout << "  1. outbreak      low initial infection: random 0.2% AB\n";
        std::cout << "  2. extinction    high initial infection: all nodes AB\n";
        std::cout << "  3. both          outbreak and extinction\n";
        std::cout << "> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        if (line == "3" || line == "both" || line == "BOTH") {
            return {make_random_ab_fraction_initial_condition(), make_all_ab_initial_condition()};
        }

        std::vector<InitialConditionConfig> selected;
        std::set<std::string> seen;
        bool ok = true;
        for (const auto& token : split(line, ',')) {
            InitialConditionConfig cfg;
            if (token == "1" || token == "outbreak") cfg = make_random_ab_fraction_initial_condition();
            else if (token == "2" || token == "extinction") cfg = make_all_ab_initial_condition();
            else {
                std::cout << "Unrecognized branch selection: " << token << "\n";
                ok = false;
                break;
            }
            std::string branch = branch_label_for_output(cfg);
            if (!seen.count(branch)) {
                selected.push_back(cfg);
                seen.insert(branch);
            }
        }

        if (ok && !selected.empty()) return selected;
        std::cout << "No valid branch selected. Please try again.\n";
    }
}

int choose_realization_count() {
    while (true) {
        std::cout << "\nSelect realization count:\n";
        std::cout << "  20     quick/coarse scan\n";
        std::cout << "  100    critical region\n";
        std::cout << "  300    final high-precision run\n";
        std::cout << "Press Enter to use default " << DEFAULT_REALIZATION << ", or enter a positive integer:\n> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Using default realization count = " << DEFAULT_REALIZATION << "\n";
            return DEFAULT_REALIZATION;
        }

        try {
            int value = std::stoi(line);
            if (value <= 0) {
                std::cout << "Realization count must be greater than 0. Please try again.\n";
                continue;
            }
            return value;
        } catch (...) {
            std::cout << "Unrecognized input. Please enter a positive integer.\n";
        }
    }
}

std::string describe_mu_values_compact(const std::vector<double>& values) {
    if (values.empty()) return "none";
    std::ostringstream oss;
    if (values.size() <= 12) {
        for (size_t i = 0; i < values.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << format_mu(values[i]);
        }
    } else {
        oss << format_mu(values.front()) << " ... " << format_mu(values.back())
            << " (" << values.size() << " values)";
    }
    return oss.str();
}

int count_decimal_digits_in_mu_token(const std::string& token) {
    size_t dot_pos = token.find('.');
    if (dot_pos == std::string::npos) return 0;

    std::string frac;
    for (size_t i = dot_pos + 1; i < token.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(token[i]))) {
            frac.push_back(token[i]);
        } else {
            break;
        }
    }

    // For auto-realization classification, trailing zeros do not increase precision.
    // Examples:
    //   mu_0.500 -> 0.5   -> 1 decimal digit -> 20 realizations
    //   mu_0.510 -> 0.51  -> 2 decimal digits -> 40 realizations
    //   mu_0.512 -> 0.512 -> 3 decimal digits -> 50 realizations
    while (!frac.empty() && frac.back() == '0') {
        frac.pop_back();
    }

    return static_cast<int>(frac.size());
}

int extract_mu_decimal_digits_from_filename(const std::string& filename) {
    static const std::regex pattern(R"(mu_(\d+(?:\.\d+)?))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        return count_decimal_digits_in_mu_token(match[1].str());
    }
    return -1;
}

int infer_decimal_digits_from_mu_value(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << mu;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') return 0;
    size_t dot_pos = s.find('.');
    if (dot_pos == std::string::npos) return 0;
    return static_cast<int>(s.size() - dot_pos - 1);
}

int infer_mu_decimal_precision(
    const SigmaMuInfo& sigma_info,
    const std::vector<double>& selected_mu_values
) {
    int max_digits = 0;

    for (double selected_mu : selected_mu_values) {
        int digits_from_file = -1;
        for (const auto& item : sigma_info.mu_file_list) {
            if (std::abs(item.first - selected_mu) < 1e-12) {
                digits_from_file = extract_mu_decimal_digits_from_filename(item.second.filename().string());
                break;
            }
        }

        if (digits_from_file >= 0) {
            max_digits = std::max(max_digits, digits_from_file);
        } else {
            max_digits = std::max(max_digits, infer_decimal_digits_from_mu_value(selected_mu));
        }
    }

    return max_digits;
}

int auto_realization_count_from_mu_precision(int mu_decimal_precision) {
    if (mu_decimal_precision <= 1) return 20;
    if (mu_decimal_precision == 2) return 40;
    return 50;
}

int auto_realization_count_for_mu_selection(
    const SigmaMuInfo& sigma_info,
    const std::vector<double>& selected_mu_values
) {
    int precision = infer_mu_decimal_precision(sigma_info, selected_mu_values);
    return auto_realization_count_from_mu_precision(precision);
}

std::vector<InteractiveRunTask> collect_interactive_run_tasks(const std::vector<SigmaMuInfo>& sigma_infos) {
    std::vector<InteractiveRunTask> tasks;

    std::cout << "\n========================================\n";
    std::cout << "New selection flow:\n";
    std::cout << "  1) xi\n";
    std::cout << "  2) experiment group\n";
    std::cout << "  3) branch\n";
    std::cout << "  4) mu values\n";
    std::cout << "  5) auto realization count based on selected mu precision\n";
    std::cout << "  6) mu parallel workers\n";
    std::cout << "========================================\n";

    std::vector<double> xi_values = choose_cooperativity_xi_values("Step 1: xi selection");

    for (double xi : xi_values) {
        std::cout << "\n========================================\n";
        std::cout << "Plan tasks for xi = " << format_sigma(xi) << "\n";
        std::cout << "========================================\n";

        std::vector<std::string> groups = choose_experiment_groups();
        std::vector<InitialConditionConfig> branch_configs = choose_branch_configs();

        for (const auto& group : groups) {
            SigmaMuInfo info;
            if (!find_sigma_info_for_group(sigma_infos, group, info)) {
                std::cout << "[Skip] group " << group << " cannot be used because its input folder was not found.\n";
                continue;
            }
            if (info.mu_file_list.empty()) {
                std::cout << "[Skip] group " << group << " has no usable mu files.\n";
                continue;
            }

            RAssignmentConfig r_cfg = r_assignment_for_group(group);
            for (const auto& init_cfg : branch_configs) {
                std::string branch = branch_label_for_output(init_cfg);
                std::string context = "xi=" + format_sigma(xi) + " / " + group + " / " + branch;

                std::vector<double> mu_values = choose_mu_values_for_one_sigma(info, context);
                if (mu_values.empty()) {
                    std::cout << "[Skip] " << context << " has no selected mu values.\n";
                    continue;
                }

                int mu_decimal_precision = infer_mu_decimal_precision(info, mu_values);
                int realization_count = auto_realization_count_from_mu_precision(mu_decimal_precision);
                std::cout << "\nAuto realization count based on selected mu precision:\n";
                std::cout << "  selected mu max decimal digits after trimming trailing zeros = " << mu_decimal_precision << "\n";
                std::cout << "  realization count = " << realization_count << "\n";
                std::cout << "  zero-density threshold rule: zero_count > realization_count / 2 triggers avg_rho_* = 0\n";

                InteractiveRunTask task;
                task.cooperativity_xi = xi;
                task.group_label = group;
                task.branch_label = branch;
                task.sigma_info = info;
                task.selected_mu_values = mu_values;
                task.initial_config = init_cfg;
                task.r_assignment_config = r_cfg;
                task.realization_count = realization_count;
                tasks.push_back(task);
            }
        }
    }

    return tasks;
}

void print_interactive_run_plan_summary(const std::vector<InteractiveRunTask>& tasks, int mu_parallel_workers) {
    std::cout << "\n========================================\n";
    std::cout << "Final run plan summary:\n";
    if (tasks.empty()) {
        std::cout << "No runnable tasks.\n";
        std::cout << "========================================\n";
        return;
    }

    long long total_mu_jobs = 0;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto& task = tasks[i];
        const std::string xi_token = "xi_" + path_token_from_double(task.cooperativity_xi);
        fs::path output_dir = fs::path(base_output_dir) / xi_token / task.group_label / task.branch_label;
        total_mu_jobs += static_cast<long long>(task.selected_mu_values.size());

        std::cout << "\nTask " << (i + 1) << "/" << tasks.size() << "\n";
        std::cout << "  xi          : " << format_sigma(task.cooperativity_xi) << "\n";
        std::cout << "  group       : " << task.group_label << "\n";
        std::cout << "  branch      : " << task.branch_label << "\n";
        std::cout << "  distribution: " << distribution_label_for_output(is_uniform_sigma_info(task.sigma_info), task.sigma_info.sigma) << "\n";
        std::cout << "  R mode      : " << task.r_assignment_config.label << "\n";
        std::cout << "  init state  : " << task.initial_config.description << "\n";
        std::cout << "  mu count    : " << task.selected_mu_values.size() << "\n";
        std::cout << "  mu values   : " << describe_mu_values_compact(task.selected_mu_values) << "\n";
        std::cout << "  realization : " << task.realization_count << " (auto from mu precision)\n";
        std::cout << "  output dir  : " << output_dir.string() << "\n";
    }

    std::cout << "\nMu parallel workers: " << mu_parallel_workers << "\n";
    std::cout << "Total mu jobs      : " << total_mu_jobs << "\n";
    std::cout << "avg_all_mu update  : append new mu, replace duplicate mu, keep non-overlapping old mu, then sort by mu.\n";
    std::cout << "========================================\n";
}

bool confirm_run_plan() {
    while (true) {
        std::cout << "\nContinue with this run plan? [y/n, default y]:\n> ";
        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty() || line == "y" || line == "Y" || line == "yes" || line == "YES") return true;
        if (line == "n" || line == "N" || line == "no" || line == "NO") return false;
        std::cout << "Please enter y or n.\n";
    }
}


// ===============================
// Auto adaptive scan settings and helpers
// ===============================
const double AUTO_INITIAL_MU_START = 0.5;
const double AUTO_INITIAL_MU_END = 1.5;
const double AUTO_MIN_MU_LIMIT = 0.0;
const double AUTO_MAX_MU_LIMIT = 5.0;
const double AUTO_THRESHOLD_P = 0.5;
const int AUTO_MAX_RANGE_EXTENSIONS_PER_LEVEL = 30;
// You said this job has 24 usable CPUs. Each scan level uses as many mu-parallel
// workers as there are mu points, capped at 24.
const int AUTO_MAX_MU_PARALLEL_WORKERS = 24;
const unsigned long long AUTO_UNIFORM_BASE_SEED = 20260515ULL;
const double AUTO_UNIFORM_BASE_MU = 1.0;
const double AUTO_UNIFORM_HALF_WIDTH = 0.5;

struct AutoTaskConfig {
    std::string group_label;
    InitialConditionConfig initial_config;
    RAssignmentConfig r_assignment_config;
};

struct CpuDetectionResult {
    int detected_cpus = 1;
    std::string source = "fallback";
};

std::string format_decimal_clean(double x, int precision = 10) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << x;
    std::string out = oss.str();
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    if (out == "-0") out = "0";
    return out;
}

std::vector<double> generate_mu_range_values(double start, double end, double step) {
    std::vector<double> values;
    if (step <= 0.0 || end < start) return values;
    const double eps = step * 1e-6 + 1e-12;
    for (double x = start; x <= end + eps; x += step) {
        double rounded = std::round(x * 10000000000.0) / 10000000000.0;
        values.push_back(rounded);
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), values.end());
    return values;
}

void save_R_values_precise(const fs::path& filepath, const std::vector<double>& values) {
    std::ofstream fout(filepath);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write R file: " + filepath.string());
    }
    fout << std::fixed << std::setprecision(12);
    for (double v : values) fout << v << "\n";
}

fs::path sigma0_input_dir() {
    return fs::path("scan_mu_truncnorm_sigma_0");
}

fs::path uniform_input_dir() {
    return fs::path("uniform");
}

void generate_sigma0_R_files(const std::vector<double>& mu_values) {
    fs::path outdir = sigma0_input_dir();
    fs::create_directories(outdir);
    for (double mu : mu_values) {
        std::vector<double> values(N, mu);
        std::ostringstream filename;
        filename << "mu_" << std::fixed << std::setprecision(3) << mu
                 << "_range_" << std::fixed << std::setprecision(3) << mu
                 << "_" << std::fixed << std::setprecision(3) << mu << ".csv";
        save_R_values_precise(outdir / filename.str(), values);
    }
}

std::vector<double> generate_uniform_base_exact_mean(std::size_t n, unsigned long long seed) {
    std::vector<double> values;
    values.reserve(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, AUTO_UNIFORM_HALF_WIDTH);
    std::size_t pair_count = n / 2;
    for (std::size_t i = 0; i < pair_count; ++i) {
        double d = dist(rng);
        values.push_back(AUTO_UNIFORM_BASE_MU - d);
        values.push_back(AUTO_UNIFORM_BASE_MU + d);
    }
    if (n % 2 == 1) values.push_back(AUTO_UNIFORM_BASE_MU);
    return values;
}

void generate_uniform_R_files(const std::vector<double>& mu_values) {
    fs::path outdir = uniform_input_dir();
    fs::create_directories(outdir);
    std::vector<double> base = generate_uniform_base_exact_mean(static_cast<std::size_t>(N), AUTO_UNIFORM_BASE_SEED);
    for (double mu : mu_values) {
        std::vector<double> values = base;
        double shift = mu - AUTO_UNIFORM_BASE_MU;
        for (double& v : values) v += shift;
        std::sort(values.begin(), values.end());

        double lower = mu - AUTO_UNIFORM_HALF_WIDTH;
        double upper = mu + AUTO_UNIFORM_HALF_WIDTH;
        std::string filename = "mu_" + format_decimal_clean(mu)
                             + "_range_" + format_decimal_clean(lower)
                             + "_" + format_decimal_clean(upper)
                             + "_uniform.csv";
        save_R_values_precise(outdir / filename, values);
    }
}

bool group_uses_uniform(const std::string& group_label) {
    return group_label == "uniform_shared"
        || group_label == "uniform_independent"
        || starts_with_ignore_case(group_label, "uniform_independent_corr_");
}

void generate_R_files_for_group(const std::string& group_label, const std::vector<double>& mu_values) {
    if (group_label == "sigma0_shared") {
        generate_sigma0_R_files(mu_values);
    } else if (group_uses_uniform(group_label)) {
        generate_uniform_R_files(mu_values);
    } else {
        throw std::runtime_error("Unknown group for R-file generation: " + group_label);
    }
}

SigmaMuInfo refresh_sigma_info_for_group(const std::string& group_label) {
    SigmaMuInfo info;
    if (group_label == "sigma0_shared") {
        info.sigma = 0.0;
        info.sigma_input_dir = sigma0_input_dir();
    } else if (group_uses_uniform(group_label)) {
        info.sigma = 0.0;
        info.sigma_input_dir = uniform_input_dir();
    } else {
        throw std::runtime_error("Unknown group: " + group_label);
    }
    info.mu_file_list = scan_input_files(info.sigma_input_dir);
    return info;
}

fs::path output_dir_for_task(double xi, const std::string& group_label, const InitialConditionConfig& initial_config) {
    return fs::path(base_output_dir)
         / ("xi_" + path_token_from_double(xi))
         / group_label
         / branch_label_for_output(initial_config);
}

CpuDetectionResult detect_current_job_cpus() {
    // Priority 1: manual override. Use this when the scheduler/OpenMP reports too few threads.
    // Example: export SIS_CPU_WORKERS=24
    const std::vector<std::string> env_names = {
        "SIS_CPU_WORKERS",
        "SIS_CPUS",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "PBS_NP",
        "NSLOTS",
        "OMP_NUM_THREADS"
    };
    for (const auto& name : env_names) {
        const char* raw = std::getenv(name.c_str());
        if (!raw) continue;
        try {
            int value = std::stoi(std::string(raw));
            if (value > 0) return {value, name};
        } catch (...) {
            continue;
        }
    }

    // Priority 2: physical/logical hardware threads. In some servers omp_get_max_threads()
    // may default to 8 even when the node has 24 usable CPUs, so check hardware first.
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw > 0) return {static_cast<int>(hw), "std::thread::hardware_concurrency"};

#ifdef _OPENMP
    int omp_threads = omp_get_max_threads();
    if (omp_threads > 0) return {omp_threads, "omp_get_max_threads"};
#endif
    return {1, "fallback_1"};
}

int select_mu_parallel_workers_from_job_cpus(int mu_count, const CpuDetectionResult& cpu_info) {
#ifndef _OPENMP
    (void)cpu_info;
    (void)mu_count;
    return 1;
#else
    // Fixed policy for this project: use one worker per mu point, capped at 24.
    // Examples: 21 mu points -> 21 workers; 11 mu points -> 11 workers; 30 points -> 24 workers.
    (void)cpu_info;
    int cap = std::max(1, AUTO_MAX_MU_PARALLEL_WORKERS);
    return std::max(1, std::min(mu_count, cap));
#endif
}

void append_cpu_parallel_log(
    const fs::path& output_dir,
    const CpuDetectionResult& cpu_info,
    int mu_count,
    int selected_workers
) {
    fs::create_directories(output_dir);
    fs::path log_path = output_dir / "cpu_parallel_log.csv";
    const bool need_header = !fs::exists(log_path) || fs::file_size(log_path) == 0;
    std::ofstream fout(log_path, std::ios::app);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write cpu_parallel_log.csv: " + log_path.string());
    }
    if (need_header) {
        fout << "time,detected_source,detected_cpus,mu_count,selected_mu_parallel_workers\n";
    }
    fout << current_time_string()
         << "," << cpu_info.source
         << "," << cpu_info.detected_cpus
         << "," << mu_count
         << "," << selected_workers << "\n";
}

void append_auto_scan_log(
    const fs::path& output_dir,
    int scan_level,
    double step,
    double scan_start,
    double scan_end,
    const std::string& status,
    double lower_mu,
    double upper_mu,
    double next_start,
    double next_end,
    double next_step,
    const std::string& reason
) {
    fs::create_directories(output_dir);
    fs::path log_path = output_dir / "auto_scan_log.csv";
    const bool need_header = !fs::exists(log_path) || fs::file_size(log_path) == 0;
    std::ofstream fout(log_path, std::ios::app);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write auto_scan_log.csv: " + log_path.string());
    }
    if (need_header) {
        fout << "time,scan_level,step,scan_start,scan_end,status,lower_mu,upper_mu,next_start,next_end,next_step,reason\n";
    }
    fout << current_time_string()
         << "," << scan_level
         << "," << std::fixed << std::setprecision(3) << step
         << "," << std::setprecision(3) << scan_start
         << "," << std::setprecision(3) << scan_end
         << "," << status
         << "," << std::setprecision(3) << lower_mu
         << "," << std::setprecision(3) << upper_mu
         << "," << std::setprecision(3) << next_start
         << "," << std::setprecision(3) << next_end
         << "," << std::setprecision(3) << next_step
         << "," << reason << "\n";
}


struct AutoTaskResumeState {
    bool final_precision_completed = false;
    size_t start_level_index = 0;  // 0 -> 0.1, 1 -> 0.01, 2 -> 0.001
    double current_start = AUTO_INITIAL_MU_START;
    double current_end = AUTO_INITIAL_MU_END;
    std::string reason = "no previous auto_scan_log.csv; start from coarse scan";
};

bool is_final_precision_step(double step) {
    return std::abs(step - 0.001) < 5e-7;
}

AutoTaskResumeState read_auto_task_resume_state(const fs::path& output_dir) {
    AutoTaskResumeState state;
    fs::path log_path = output_dir / "auto_scan_log.csv";
    if (!fs::exists(log_path)) return state;

    std::ifstream fin(log_path);
    if (!fin.is_open()) return state;

    std::string header_line;
    if (!std::getline(fin, header_line)) return state;
    auto header = split_csv_simple(trim(header_line));
    int level_col = find_column_index(header, "scan_level");
    int step_col = find_column_index(header, "step");
    int status_col = find_column_index(header, "status");
    int next_start_col = find_column_index(header, "next_start");
    int next_end_col = find_column_index(header, "next_end");
    int next_step_col = find_column_index(header, "next_step");
    if (level_col < 0 || step_col < 0 || status_col < 0 ||
        next_start_col < 0 || next_end_col < 0 || next_step_col < 0) {
        state.reason = "auto_scan_log.csv exists but header is incompatible; start from coarse scan";
        return state;
    }

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        auto parts = split_csv_simple(line);
        int max_col = std::max({level_col, step_col, status_col, next_start_col, next_end_col, next_step_col});
        if (static_cast<int>(parts.size()) <= max_col) continue;

        try {
            int scan_level = std::stoi(parts[level_col]);
            double step = std::stod(parts[step_col]);
            std::string status = trim(parts[status_col]);

            if (status == "final_bracket" && is_final_precision_step(step)) {
                state.final_precision_completed = true;
                state.start_level_index = 3;
                state.reason = "final 0.001 precision bracket already exists in auto_scan_log.csv";
                continue;
            }

            if (status == "bracket_found") {
                double next_start = std::stod(parts[next_start_col]);
                double next_end = std::stod(parts[next_end_col]);
                double next_step = std::stod(parts[next_step_col]);

                size_t candidate_level = 0;
                if (scan_level == 1 && std::abs(next_step - 0.01) < 5e-6) {
                    candidate_level = 1;
                } else if (scan_level == 2 && is_final_precision_step(next_step)) {
                    candidate_level = 2;
                } else {
                    continue;
                }

                if (!state.final_precision_completed && candidate_level > state.start_level_index) {
                    state.start_level_index = candidate_level;
                    state.current_start = next_start;
                    state.current_end = next_end;
                    std::ostringstream oss;
                    oss << "resume from scan level " << (candidate_level + 1)
                        << " using previous bracket [" << format_mu(next_start)
                        << ", " << format_mu(next_end) << "]";
                    state.reason = oss.str();
                }
            }
        } catch (...) {
            continue;
        }
    }

    return state;
}

struct CrossoverSearchResult {
    bool found = false;
    bool extend_up = false;
    bool extend_down = false;
    double lower_mu = std::numeric_limits<double>::quiet_NaN();
    double upper_mu = std::numeric_limits<double>::quiet_NaN();
    std::string reason;
};

std::vector<AvgAllParsedRecord> records_in_range(
    const std::map<std::string, AvgAllParsedRecord>& records,
    double start,
    double end
) {
    std::vector<AvgAllParsedRecord> out;
    const double eps = 1e-9;
    for (const auto& item : records) {
        const auto& rec = item.second;
        if (rec.mu >= start - eps && rec.mu <= end + eps) out.push_back(rec);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.mu < b.mu;
    });
    return out;
}

CrossoverSearchResult find_Pcoexist_crossover(
    const std::map<std::string, AvgAllParsedRecord>& records,
    double start,
    double end
) {
    CrossoverSearchResult res;
    auto vec = records_in_range(records, start, end);
    if (vec.size() < 2) {
        res.reason = "not enough data points in current scan range";
        return res;
    }

    for (size_t i = 0; i + 1 < vec.size(); ++i) {
        if (vec[i].P_coexist < AUTO_THRESHOLD_P && vec[i + 1].P_coexist >= AUTO_THRESHOLD_P) {
            res.found = true;
            res.lower_mu = vec[i].mu;
            res.upper_mu = vec[i + 1].mu;
            std::ostringstream oss;
            oss << "P_coexist crosses " << AUTO_THRESHOLD_P << " between "
                << format_mu(res.lower_mu) << " and " << format_mu(res.upper_mu);
            res.reason = oss.str();
            return res;
        }
    }

    bool all_below = true;
    bool all_above_or_equal = true;
    for (const auto& rec : vec) {
        if (rec.P_coexist >= AUTO_THRESHOLD_P) all_below = false;
        if (rec.P_coexist < AUTO_THRESHOLD_P) all_above_or_equal = false;
    }

    if (all_below) {
        res.extend_up = true;
        res.reason = "all P_coexist values are below 0.5 in current scan range; extend to larger mu";
        return res;
    }
    if (all_above_or_equal) {
        res.extend_down = true;
        res.reason = "all P_coexist values are >= 0.5 in current scan range; extend to smaller mu";
        return res;
    }

    // Non-monotonic fallback: choose the adjacent interval whose two endpoints are closest to 0.5.
    double best_score = std::numeric_limits<double>::infinity();
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < vec.size(); ++i) {
        double score = std::abs(vec[i].P_coexist - AUTO_THRESHOLD_P)
                     + std::abs(vec[i + 1].P_coexist - AUTO_THRESHOLD_P);
        if (score < best_score) {
            best_score = score;
            best_i = i;
        }
    }
    res.found = true;
    res.lower_mu = vec[best_i].mu;
    res.upper_mu = vec[best_i + 1].mu;
    std::ostringstream oss;
    oss << "non-monotonic P_coexist; selected closest interval around 0.5: "
        << format_mu(res.lower_mu) << " to " << format_mu(res.upper_mu);
    res.reason = oss.str();
    return res;
}

int realization_count_for_scan_step(double step) {
    if (step >= 0.099) return 20;
    if (step >= 0.0099) return 40;
    return 50;
}

std::string branch_name_simple(const InitialConditionConfig& cfg) {
    return branch_label_for_output(cfg);
}

std::vector<AutoTaskConfig> make_auto_task_list(const std::vector<double>& target_correlations) {
    std::vector<AutoTaskConfig> tasks;
    for (double corr : target_correlations) {
        RAssignmentConfig r_cfg = make_correlated_independent_r_assignment(corr);
        std::string group = "uniform_independent_corr_" + path_token_from_double(r_cfg.target_correlation);
        tasks.push_back({group, make_random_ab_fraction_initial_condition(), r_cfg});
        tasks.push_back({group, make_all_ab_initial_condition(), r_cfg});
    }
    return tasks;
}

double ask_single_xi_value() {
    while (true) {
        std::cout << "Input cooperativity coefficient xi, for example 1, 4, or 10:\n> ";
        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Empty input. Please enter one xi value.\n";
            continue;
        }
        try {
            double xi = std::stod(line);
            if (xi < 0.0) {
                std::cout << "xi must not be negative.\n";
                continue;
            }
            return xi;
        } catch (...) {
            std::cout << "Unrecognized xi value. Please try again.\n";
        }
    }
}

void run_one_auto_task_complete_scan(
    double cooperativity_xi,
    const AutoTaskConfig& task,
    const std::vector<std::vector<int>>& neighbors,
    double recovery_rate
) {
    const std::string branch_label = branch_label_for_output(task.initial_config);
    fs::path task_output_dir = output_dir_for_task(cooperativity_xi, task.group_label, task.initial_config);
    fs::create_directories(task_output_dir);

    std::cout << "\n########################################\n";
    std::cout << "Auto task start: xi=" << format_sigma(cooperativity_xi)
              << ", group=" << task.group_label
              << ", branch=" << branch_label << "\n";
    std::cout << "Output directory: " << task_output_dir.string() << "\n";
    std::cout << "########################################\n";

    const std::vector<double> scan_steps = {0.1, 0.01, 0.001};

    AutoTaskResumeState resume_state = read_auto_task_resume_state(task_output_dir);
    if (resume_state.final_precision_completed) {
        std::cout << "[Resume] This task already reached final 0.001 precision. Skip whole task.\n";
        std::cout << "[Resume] " << resume_state.reason << "\n";
        return;
    }

    double current_start = resume_state.current_start;
    double current_end = resume_state.current_end;
    size_t first_level = std::min(resume_state.start_level_index, scan_steps.size());
    std::cout << "[Resume] " << resume_state.reason << "\n";

    for (size_t level = first_level; level < scan_steps.size(); ++level) {
        double step = scan_steps[level];
        int extension_count = 0;

        while (true) {
            std::vector<double> mu_values = generate_mu_range_values(current_start, current_end, step);
            if (mu_values.empty()) {
                append_auto_scan_log(task_output_dir, static_cast<int>(level + 1), step,
                                     current_start, current_end, "failed", 0.0, 0.0, 0.0, 0.0, 0.0,
                                     "no mu values generated for current range");
                return;
            }

            std::cout << "\n[Auto scan] level " << (level + 1)
                      << ", step=" << format_mu(step)
                      << ", range=[" << format_mu(current_start) << ", " << format_mu(current_end) << "]"
                      << ", mu_count=" << mu_values.size() << "\n";

            generate_R_files_for_group(task.group_label, mu_values);
            SigmaMuInfo info = refresh_sigma_info_for_group(task.group_label);
            int realization_count = realization_count_for_scan_step(step);
            CpuDetectionResult cpu_info = detect_current_job_cpus();
            int selected_workers = select_mu_parallel_workers_from_job_cpus(static_cast<int>(mu_values.size()), cpu_info);
            append_cpu_parallel_log(task_output_dir, cpu_info, static_cast<int>(mu_values.size()), selected_workers);

            std::cout << "Detected job CPU source: " << cpu_info.source
                      << ", cpus=" << cpu_info.detected_cpus
                      << ", selected mu parallel workers=" << selected_workers << "\n";
            std::cout << "Realization count for this scan step = " << realization_count << "\n";

            process_one_sigma_folder(
                info,
                mu_values,
                neighbors,
                recovery_rate,
                cooperativity_xi,
                USE_ACTIVATION_SEED,
                task.initial_config,
                task.r_assignment_config,
                realization_count,
                selected_workers
            );

            fs::path avg_all_mu_path = task_output_dir / "avg_all_mu.csv";
            auto records = read_avg_all_mu_records(avg_all_mu_path);
            CrossoverSearchResult cross = find_Pcoexist_crossover(records, current_start, current_end);

            if (cross.found) {
                bool final_level = (level + 1 == scan_steps.size());
                double next_step = final_level ? 0.0 : scan_steps[level + 1];
                append_auto_scan_log(task_output_dir, static_cast<int>(level + 1), step,
                                     current_start, current_end,
                                     final_level ? "final_bracket" : "bracket_found",
                                     cross.lower_mu, cross.upper_mu,
                                     final_level ? 0.0 : cross.lower_mu,
                                     final_level ? 0.0 : cross.upper_mu,
                                     next_step,
                                     cross.reason);

                std::cout << "[Auto scan] " << cross.reason << "\n";
                if (final_level) {
                    std::cout << "[Auto scan] final precision reached. Estimated mu_c interval: ["
                              << format_mu(cross.lower_mu) << ", " << format_mu(cross.upper_mu) << "]\n";
                    return;
                }
                current_start = cross.lower_mu;
                current_end = cross.upper_mu;
                break;  // go to next finer scan step
            }

            append_auto_scan_log(task_output_dir, static_cast<int>(level + 1), step,
                                 current_start, current_end,
                                 cross.extend_up ? "extend_up" : (cross.extend_down ? "extend_down" : "no_bracket"),
                                 0.0, 0.0, 0.0, 0.0, step, cross.reason);

            if (!cross.extend_up && !cross.extend_down) {
                std::cout << "[Auto scan] Cannot determine a valid bracket: " << cross.reason << "\n";
                return;
            }
            if (extension_count >= AUTO_MAX_RANGE_EXTENSIONS_PER_LEVEL) {
                std::cout << "[Auto scan] Maximum range extensions reached at this level. Stop this task.\n";
                return;
            }

            double width = current_end - current_start;
            if (width <= 0.0) width = step * 10.0;
            if (cross.extend_up) {
                double new_start = current_end;
                double new_end = std::min(AUTO_MAX_MU_LIMIT, current_end + width);
                if (new_end <= current_end + 1e-12) {
                    std::cout << "[Auto scan] Reached AUTO_MAX_MU_LIMIT without finding P_coexist >= 0.5.\n";
                    return;
                }
                current_start = new_start;
                current_end = new_end;
            } else if (cross.extend_down) {
                double new_end = current_start;
                double new_start = std::max(AUTO_MIN_MU_LIMIT, current_start - width);
                if (new_start >= current_start - 1e-12) {
                    std::cout << "[Auto scan] Reached AUTO_MIN_MU_LIMIT without finding P_coexist < 0.5.\n";
                    return;
                }
                current_start = new_start;
                current_end = new_end;
            }
            ++extension_count;
        }
    }
}

// ===============================
// 主程序：auto adaptive scan version
// ===============================
int main() {
    configure_console_encoding();
    try {
        const double recovery_rate = RECOVERY_RATE;
        if (recovery_rate < 0.0 || recovery_rate > 1.0) {
            throw std::runtime_error("RECOVERY_RATE must be in the range [0, 1].");
        }

        fs::create_directories(base_output_dir);

        // This special version is fixed to the two xi values you requested.
        // To run other xi values later, edit this vector.
        std::vector<double> selected_xi_values = {1.0, 4.0};

        std::vector<double> selected_corr_values = choose_target_correlation_values(
            "uniform_independent correlation list"
        );

        std::mt19937_64 network_rng(ER_NETWORK_SEED);
        const auto neighbors = build_er_neighbors(N, ER_MEAN_DEGREE, network_rng);
        const double actual_average_degree = compute_average_degree(neighbors);
        const auto [min_degree, max_degree] = compute_min_max_degree(neighbors);

        std::cout << "\nAuto adaptive SIS-2R run\n";
        std::cout << "Input root directory: " << fs::absolute(input_root_dir).string() << "\n";
        std::cout << "Output root directory: " << fs::absolute(base_output_dir).string() << "\n";
        std::cout << "Current network: ER simple graph, N = " << N
                  << ", target <k> = " << ER_MEAN_DEGREE
                  << ", actual <k> = " << actual_average_degree
                  << ", min degree = " << min_degree
                  << ", max degree = " << max_degree << "\n";
        std::cout << "recovery_rate = " << recovery_rate << "\n";
        std::cout << "Selected xi count = " << selected_xi_values.size() << "\n";
        std::cout << "Selected target correlation count = " << selected_corr_values.size() << "\n";
        std::cout << "Only correlated uniform_independent tasks will run.\n";
        std::cout << "Activation seed is disabled. timeseries.csv is not generated.\n";
        std::cout << "Auto scan rule: P_coexist crosses 0.5; steps 0.1 -> 0.01 -> 0.001.\n";
        std::cout << "Existing avg_all_mu rule: avg_rho_total > 0 means skip; avg_rho_total == 0 means rerun and replace.\n";
        std::cout << "Task resume rule: if auto_scan_log.csv already contains final_bracket at step 0.001, skip the whole task.\n";
        std::cout << "Mu parallel rule: workers = min(current scan mu_count, 24).\n";

        auto tasks = make_auto_task_list(selected_corr_values);
        std::cout << "\nFor each xi, tasks will run sequentially by correlation and branch:\n";
        for (size_t i = 0; i < tasks.size(); ++i) {
            std::cout << "  " << (i + 1) << ". " << tasks[i].group_label
                      << " + " << branch_label_for_output(tasks[i].initial_config) << "\n";
        }

        for (size_t xi_index = 0; xi_index < selected_xi_values.size(); ++xi_index) {
            double cooperativity_xi = selected_xi_values[xi_index];
            std::cout << "\n============================================================\n";
            std::cout << "Start xi " << (xi_index + 1) << "/" << selected_xi_values.size()
                      << ": xi = " << format_sigma(cooperativity_xi) << "\n";
            std::cout << "============================================================\n";

            for (const auto& task : tasks) {
                run_one_auto_task_complete_scan(cooperativity_xi, task, neighbors, recovery_rate);
            }

            std::cout << "\nAll correlated uniform_independent auto adaptive scan tasks completed for xi = "
                      << format_sigma(cooperativity_xi) << ".\n";
        }

        std::cout << "\nAll selected xi values completed.\n";
    } catch (const std::exception& e) {
        std::cerr << "Program error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
