#ifdef _MSC_VER
#pragma execution_character_set("utf-8")
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <clocale>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

// ============================================================
//  双疾病 ER 网络三阶拓扑核心散点实验版
//
//  与 lattice 版本保持相同的统计指标：
//  RA_Cu_mean、RB_Cu_mean、dA、dB、W_AB_R_u、B_AB_u、
//  rho_AB_Cu、I_AB_u，以及 repeat_all / repeat_mean / summary。
//
//  ER 网络适配规则：
//  1) 底层网络为固定简单无向 ER G(N,M)，N=10000，<k>=4；
//  2) 每个中心节点使用最短路径距离不超过 3 的拓扑邻域；
//  3) 三阶邻域节点数少于 20 的中心不参与核心统计，但仍参与传播；
//  4) 局部 R 与 lattice 版本一样直接求算术平均，不做度修正；
//  5) 每个任务固定一张 ER 网络和一套 R_A/R_B 分配，传播重复 10 次。
// ============================================================

void configure_console_encoding() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    if (!std::setlocale(LC_ALL, ".UTF-8")) {
        std::setlocale(LC_ALL, "C.UTF-8");
    }
}

// ===============================
// 基本参数
// ===============================
const int N = 10000;

// 与 SIS_2R_xi.cpp 完全一致：固定边数的简单无向 ER G(N,M) 网络。
// M = N * ER_MEAN_DEGREE / 2 = 20000，因此实际全局平均度严格为 4。
const double ER_MEAN_DEGREE = 4.0;
const unsigned long long ER_NETWORK_SEED = 20240508ULL;

const int T_RELAX = 10000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;
const double RECOVERY_RATE = 0.5;

// 本实验固定 xi=4。
const double TARGET_XI = 4.0;

// ER 网络中的“局部”定义为固定拓扑半径，而不是强制凑够固定节点数。
// 主实验使用三阶邻域 C_u={v: d(u,v)<=3}，包含中心节点自身。
// 若邻域节点数少于 20，则该中心不参与核心统计。
const int CORE_RADIUS = 3;
const int MIN_CORE_SIZE = 20;
const double ETA_AB = 0.03;

// 稳定点选择：mu_stable = round3(mu_out + STABLE_DELTA_MU)。
const double STABLE_DELTA_MU = 0.05;

// 共同稳定点默认值：四个 group 全部使用同一个 mu。
// 程序运行时会询问；直接回车使用这个默认值。
const double DEFAULT_COMMON_STABLE_MU = 1.00;

// 旧 mu-rho 扫描结果根目录。只读取，不覆盖。
const std::string old_result_root_dir = "sis_double_er_k4_mu_output";

// 新实验输出目录。
const std::string core_output_root_dir = "sis_double_er_xi4_core_radius3_output";

// R 文件输入/生成目录。
const fs::path sigma0_input_dir = "scan_mu_truncnorm_sigma_0";
const fs::path uniform_input_dir = "uniform";

// 每个 task 固定一套 R_A/R_B，然后重复传播 REPEAT_COUNT 次。
// 每个 repeat 最多尝试 MAX_ATTEMPTS_PER_REPEAT 次，超过仍失败则舍弃该 repeat。
const int REPEAT_COUNT = 10;
const int MAX_ATTEMPTS_PER_REPEAT = 100;
const int DEFAULT_WORKER_COUNT = 8;

// 随机种子设置。
const bool FIX_SIMULATION_SEED = false;
const unsigned long long SIMULATION_SEED = 20240509ULL;

// 与 ER 主扫描代码一致：所有 uniform mu 共用同一套成对对称基础样本，
// 再整体平移到目标 mu，从而保证样本均值严格等于 mu。
const unsigned long long UNIFORM_BASE_SEED = 20260515ULL;
const double UNIFORM_BASE_MU = 1.0;
const double UNIFORM_HALF_WIDTH = 0.5;

// ===============================
// 字符串与路径工具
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
        tokens.push_back(trim(item));
    }
    return tokens;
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

std::string format_mu(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << mu;
    return oss.str();
}

std::string format_sigma(double x) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << x;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

std::string token_from_mu(double mu) {
    std::string token = format_mu(mu);
    std::replace(token.begin(), token.end(), '.', 'p');
    std::replace(token.begin(), token.end(), '-', 'm');
    return token;
}

std::string token_from_double(double value) {
    std::string token = format_sigma(value);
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

// 保留三位小数，0.8645 -> 0.865。
double round3(double x) {
    return std::floor(x * 1000.0 + 0.5 + 1e-12) / 1000.0;
}

unsigned long long fnv1a_hash64(const std::string& s) {
    unsigned long long h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<unsigned long long>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

unsigned long long random_attempt_seed(int task_index, int attempt) {
    if (FIX_SIMULATION_SEED) {
        std::ostringstream oss;
        oss << SIMULATION_SEED << "|task=" << task_index << "|attempt=" << attempt;
        return fnv1a_hash64(oss.str());
    }
    std::random_device rd;
    unsigned long long seed = (static_cast<unsigned long long>(rd()) << 32)
                            ^ static_cast<unsigned long long>(rd())
                            ^ static_cast<unsigned long long>(task_index + 1)
                            ^ (static_cast<unsigned long long>(attempt + 1) << 16);
    return seed;
}

unsigned long long random_repeat_attempt_seed(int task_index, int repeat_index, int attempt) {
    if (FIX_SIMULATION_SEED) {
        std::ostringstream oss;
        oss << SIMULATION_SEED << "|task=" << task_index
            << "|repeat=" << repeat_index << "|attempt=" << attempt;
        return fnv1a_hash64(oss.str());
    }
    std::random_device rd;
    unsigned long long seed = (static_cast<unsigned long long>(rd()) << 32)
                            ^ static_cast<unsigned long long>(rd())
                            ^ (static_cast<unsigned long long>(task_index + 1) << 1)
                            ^ (static_cast<unsigned long long>(repeat_index + 1) << 17)
                            ^ (static_cast<unsigned long long>(attempt + 1) << 33);
    return seed;
}

unsigned long long fixed_R_assignment_seed(
    int task_index,
    const std::string& group,
    double mu
) {
    (void)task_index;

    // 对相同 mu，三个 uniform group 使用相同的 R_A 节点排列；
    // 这样 shared / independent / negative 的差异只来自 R_B 与 R_A 的对应关系，
    // 不再混入不同 R_A 空间实现造成的额外差异。
    std::string distribution = (group == "sigma0_shared") ? "sigma0" : "uniform";
    std::ostringstream oss;
    oss << SIMULATION_SEED
        << "|ER_core_R_assignment|distribution=" << distribution
        << "|mu=" << format_mu(mu);
    return fnv1a_hash64(oss.str());
}

// ===============================
// 固定 ER G(N,M) 网络与拓扑核心邻域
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

        if (edges.insert({u, v}).second) {
            neighbors[u].push_back(v);
            neighbors[v].push_back(u);
        }
    }

    // 排序后 BFS 选择在相同拓扑距离上的节点顺序可重复。
    for (auto& nbs : neighbors) {
        std::sort(nbs.begin(), nbs.end());
    }
    return neighbors;
}

struct NetworkStats {
    long long edge_count = 0;
    double average_degree = 0.0;
    int min_degree = 0;
    int max_degree = 0;
    int isolated_count = 0;
    int component_count = 0;
    int largest_component_size = 0;
};

NetworkStats compute_network_stats(const std::vector<std::vector<int>>& neighbors) {
    NetworkStats s;
    if (neighbors.empty()) return s;

    long long degree_sum = 0;
    s.min_degree = static_cast<int>(neighbors.front().size());
    s.max_degree = s.min_degree;

    for (const auto& nbs : neighbors) {
        int degree = static_cast<int>(nbs.size());
        degree_sum += degree;
        s.min_degree = std::min(s.min_degree, degree);
        s.max_degree = std::max(s.max_degree, degree);
        if (degree == 0) ++s.isolated_count;
    }
    s.edge_count = degree_sum / 2;
    s.average_degree = static_cast<double>(degree_sum) / static_cast<double>(neighbors.size());

    std::vector<unsigned char> visited(neighbors.size(), 0);
    std::queue<int> q;
    for (int root = 0; root < static_cast<int>(neighbors.size()); ++root) {
        if (visited[root]) continue;
        ++s.component_count;
        int component_size = 0;
        visited[root] = 1;
        q.push(root);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            ++component_size;
            for (int v : neighbors[u]) {
                if (!visited[v]) {
                    visited[v] = 1;
                    q.push(v);
                }
            }
        }
        s.largest_component_size = std::max(s.largest_component_size, component_size);
    }
    return s;
}

void write_network_files(
    const fs::path& xi_dir,
    const std::vector<std::vector<int>>& neighbors,
    const NetworkStats& stats
) {
    fs::create_directories(xi_dir);

    {
        std::ofstream fout(xi_dir / "er_network_edges.csv");
        if (!fout.is_open()) {
            throw std::runtime_error("Cannot write er_network_edges.csv");
        }
        fout << "source,target\n";
        for (int u = 0; u < static_cast<int>(neighbors.size()); ++u) {
            for (int v : neighbors[u]) {
                if (u < v) fout << u << "," << v << "\n";
            }
        }
    }

    {
        std::ofstream fout(xi_dir / "er_network_nodes.csv");
        if (!fout.is_open()) {
            throw std::runtime_error("Cannot write er_network_nodes.csv");
        }
        fout << "node,degree\n";
        for (int u = 0; u < static_cast<int>(neighbors.size()); ++u) {
            fout << u << "," << neighbors[u].size() << "\n";
        }
    }

    {
        std::ofstream fout(xi_dir / "er_network_summary.txt");
        if (!fout.is_open()) {
            throw std::runtime_error("Cannot write er_network_summary.txt");
        }
        fout << "network_type = simple undirected ER G(N,M)\n";
        fout << "N = " << N << "\n";
        fout << "target_mean_degree = " << ER_MEAN_DEGREE << "\n";
        fout << "edge_count = " << stats.edge_count << "\n";
        fout << "actual_mean_degree = " << std::fixed << std::setprecision(12)
             << stats.average_degree << "\n";
        fout << "min_degree = " << stats.min_degree << "\n";
        fout << "max_degree = " << stats.max_degree << "\n";
        fout << "isolated_count = " << stats.isolated_count << "\n";
        fout << "component_count = " << stats.component_count << "\n";
        fout << "largest_component_size = " << stats.largest_component_size << "\n";
        fout << "network_seed = " << ER_NETWORK_SEED << "\n";
        fout << "core_neighborhood_method = BFS fixed topological radius\n";
        fout << "core_radius = " << CORE_RADIUS << "\n";
        fout << "minimum_valid_core_size = " << MIN_CORE_SIZE << "\n";
    }
}

// 对每个中心节点 u，构造固定三阶拓扑邻域：
// C_u = {v | shortest_path_distance(u,v) <= CORE_RADIUS}。
// 中心节点自身始终包含在邻域中，不再为了达到固定节点数向更远处扩展。
std::vector<std::vector<int>> build_er_core_neighborhoods(
    const std::vector<std::vector<int>>& neighbors
) {
    const int node_count = static_cast<int>(neighbors.size());
    std::vector<std::vector<int>> core_neighborhoods(node_count);

    std::vector<int> visit_stamp(node_count, -1);
    std::vector<int> distance(node_count, 0);
    std::queue<int> q;

    for (int root = 0; root < node_count; ++root) {
        auto& core = core_neighborhoods[root];
        while (!q.empty()) q.pop();

        visit_stamp[root] = root;
        distance[root] = 0;
        q.push(root);

        while (!q.empty()) {
            int u = q.front();
            q.pop();
            core.push_back(u);

            if (distance[u] >= CORE_RADIUS) continue;

            for (int v : neighbors[u]) {
                if (visit_stamp[v] == root) continue;
                visit_stamp[v] = root;
                distance[v] = distance[u] + 1;
                q.push(v);
            }
        }
    }
    return core_neighborhoods;
}

bool is_valid_core_neighborhood(const std::vector<int>& core) {
    return static_cast<int>(core.size()) >= MIN_CORE_SIZE;
}

int count_valid_core_centers(
    const std::vector<std::vector<int>>& core_neighborhoods
) {
    int count = 0;
    for (const auto& core : core_neighborhoods) {
        if (is_valid_core_neighborhood(core)) ++count;
    }
    return count;
}

void write_core_neighborhood_summary(
    const fs::path& xi_dir,
    const std::vector<std::vector<int>>& core_neighborhoods
) {
    std::ofstream fout(xi_dir / "er_core_neighborhoods.csv");
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write er_core_neighborhoods.csv");
    }
    fout << "node,core_radius,core_size,valid_core\n";
    for (int u = 0; u < static_cast<int>(core_neighborhoods.size()); ++u) {
        const bool valid = is_valid_core_neighborhood(core_neighborhoods[u]);
        fout << u << "," << CORE_RADIUS << ","
             << core_neighborhoods[u].size() << ","
             << (valid ? 1 : 0) << "\n";
    }
}

// ===============================
// group / branch 设置
// ===============================
enum class InitialConditionMode { ALL_AB, RANDOM_AB_FRACTION };
enum class RAssignmentMode { SHARED_R, INDEPENDENT_R, ANTI_CORRELATED_R };

struct InitialConditionConfig {
    InitialConditionMode mode = InitialConditionMode::ALL_AB;
    double ab_fraction = 1.0;
};

InitialConditionConfig make_all_ab_initial_condition() {
    return {InitialConditionMode::ALL_AB, 1.0};
}

InitialConditionConfig make_random_ab_fraction_initial_condition() {
    return {InitialConditionMode::RANDOM_AB_FRACTION, 0.002};
}

std::string branch_for_mu_type(const std::string& mu_type) {
    if (mu_type == "ext" || mu_type == "mid") return "extinction";
    return "outbreak";
}

InitialConditionConfig init_cfg_for_branch(const std::string& branch) {
    if (branch == "extinction") return make_all_ab_initial_condition();
    return make_random_ab_fraction_initial_condition();
}

struct RAssignmentConfig {
    RAssignmentMode mode = RAssignmentMode::SHARED_R;
};

RAssignmentConfig r_assignment_for_group(const std::string& group) {
    if (group == "uniform_independent") return {RAssignmentMode::INDEPENDENT_R};
    if (group == "uniform_negative") return {RAssignmentMode::ANTI_CORRELATED_R};
    return {RAssignmentMode::SHARED_R};
}

fs::path R_input_dir_for_group(const std::string& group) {
    if (group == "sigma0_shared") return sigma0_input_dir;
    return uniform_input_dir;
}

std::string group_short_label(const std::string& group) {
    if (group == "uniform_shared") return "corr1";
    if (group == "uniform_independent") return "corr0";
    if (group == "uniform_negative") return "corrm1";
    if (group == "sigma0_shared") return "hom";
    return group;
}

// ===============================
// avg_all_mu.csv 读取：优先 avg_rho_AB，若没有则使用 avg_rho_total
// ===============================
struct AvgAllRecord {
    double mu = 0.0;
    double metric_value = 0.0;
};

struct AvgRecordsWithMetric {
    std::vector<AvgAllRecord> records;
    std::string metric_name;
};

AvgRecordsWithMetric read_avg_all_mu_records_sorted(const fs::path& avg_all_mu_path) {
    AvgRecordsWithMetric out;
    if (!fs::exists(avg_all_mu_path)) return out;

    std::ifstream fin(avg_all_mu_path);
    if (!fin.is_open()) return out;

    std::string header_line;
    if (!std::getline(fin, header_line)) return out;
    auto header = split_csv_simple(trim(header_line));

    int mu_col = find_column_index(header, "mu");
    int rho_ab_col = find_column_index(header, "avg_rho_AB");
    int rho_total_col = find_column_index(header, "avg_rho_total");
    int metric_col = -1;

    if (rho_ab_col >= 0) {
        metric_col = rho_ab_col;
        out.metric_name = "avg_rho_AB";
    } else if (rho_total_col >= 0) {
        metric_col = rho_total_col;
        out.metric_name = "avg_rho_total";
    }

    if (mu_col < 0 || metric_col < 0) return out;

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        auto parts = split_csv_simple(line);
        if (static_cast<int>(parts.size()) <= std::max(mu_col, metric_col)) continue;
        try {
            AvgAllRecord rec;
            rec.mu = std::stod(parts[mu_col]);
            rec.metric_value = std::stod(parts[metric_col]);
            out.records.push_back(rec);
        } catch (...) {
            continue;
        }
    }

    std::sort(out.records.begin(), out.records.end(), [](const auto& a, const auto& b) {
        return a.mu < b.mu;
    });
    return out;
}

bool find_first_positive_mu(const fs::path& avg_all_mu_path, double& out_mu, double& out_metric, std::string& out_metric_name) {
    auto data = read_avg_all_mu_records_sorted(avg_all_mu_path);
    out_metric_name = data.metric_name;
    for (const auto& rec : data.records) {
        if (std::isfinite(rec.metric_value) && rec.metric_value > 0.0) {
            out_mu = round3(rec.mu);
            out_metric = rec.metric_value;
            return true;
        }
    }
    return false;
}

// ===============================
// R 文件读取、查找、生成
// ===============================
bool extract_mu_from_filename(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_?([0-9]+(?:[\.p][0-9]+)?))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        std::string token = match[1].str();
        std::replace(token.begin(), token.end(), 'p', '.');
        mu = std::stod(token);
        return true;
    }
    return false;
}

std::vector<std::pair<double, fs::path>> scan_input_R_files(const fs::path& input_dir) {
    std::vector<std::pair<double, fs::path>> out;
    if (!fs::exists(input_dir)) return out;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;
        double mu = 0.0;
        if (extract_mu_from_filename(entry.path().filename().string(), mu)) {
            out.push_back({round3(mu), entry.path()});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

bool find_R_file_for_mu(const fs::path& input_dir, double target_mu, fs::path& out_path) {
    auto files = scan_input_R_files(input_dir);
    target_mu = round3(target_mu);
    for (const auto& item : files) {
        if (std::abs(item.first - target_mu) < 5e-7) {
            out_path = item.second;
            return true;
        }
    }
    return false;
}

std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) throw std::runtime_error("Cannot open R file: " + path.string());

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        for (const auto& p : split(line, ',')) {
            if (!trim(p).empty()) values.push_back(std::stod(p));
        }
    }
    if (static_cast<int>(values.size()) != N) {
        std::ostringstream oss;
        oss << "R file length mismatch: " << path.string()
            << ", got " << values.size() << ", expected " << N;
        throw std::runtime_error(oss.str());
    }
    return values;
}

void write_R_values(const fs::path& path, const std::vector<double>& values) {
    fs::create_directories(path.parent_path());
    std::ofstream fout(path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write generated R file: " + path.string());
    fout << std::fixed << std::setprecision(12);
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (i > 0) fout << ",";
        fout << values[i];
        if ((i + 1) % 100 == 0) fout << "\n";
    }
    if (values.size() % 100 != 0) fout << "\n";
}

std::vector<double> generate_uniform_base_exact_mean() {
    std::vector<double> values;
    values.reserve(N);
    std::mt19937_64 rng(UNIFORM_BASE_SEED);
    std::uniform_real_distribution<double> dist(0.0, UNIFORM_HALF_WIDTH);

    for (int i = 0; i < N / 2; ++i) {
        double d = dist(rng);
        values.push_back(UNIFORM_BASE_MU - d);
        values.push_back(UNIFORM_BASE_MU + d);
    }
    if (N % 2 == 1) values.push_back(UNIFORM_BASE_MU);
    return values;
}

std::vector<double> generate_base_R_values_for_group(const std::string& group, double mu) {
    if (group == "sigma0_shared") {
        return std::vector<double>(N, mu);
    }

    // 与 SIS_2R_xi.cpp 的自动 ER 扫描一致：
    // 所有 uniform mu 使用同一套成对对称基础样本，再整体平移。
    // 因而不同 mu 之间仅相差常数平移，且样本均值严格等于目标 mu。
    std::vector<double> values = generate_uniform_base_exact_mean();
    double shift = mu - UNIFORM_BASE_MU;
    for (double& v : values) v += shift;
    std::sort(values.begin(), values.end());
    return values;
}

fs::path ensure_R_file_for_mu(const std::string& group, double mu, bool& generated) {
    generated = false;
    mu = round3(mu);
    fs::path input_dir = R_input_dir_for_group(group);
    fs::path found;
    if (find_R_file_for_mu(input_dir, mu, found)) return found;

    std::string file_name = "R_mu_" + format_mu(mu) + ".csv";
    fs::path out_path = input_dir / file_name;
    auto values = generate_base_R_values_for_group(group, mu);
    write_R_values(out_path, values);
    generated = true;
    return out_path;
}

// ===============================
// 状态、密度、传播规则
// 状态编码：0=S, 1=A, 2=B, 3=AB
// ===============================
struct CountsAndDensity {
    int count_S = 0;
    int count_A = 0;
    int count_B = 0;
    int count_AB = 0;
    double rho_AB = 0.0;

    bool both_diseases_present() const {
        return (count_A + count_AB) > 0 && (count_B + count_AB) > 0;
    }
};

CountsAndDensity count_state(const std::vector<unsigned char>& state) {
    CountsAndDensity d;
    for (unsigned char x : state) {
        if (x == 0) ++d.count_S;
        else if (x == 1) ++d.count_A;
        else if (x == 2) ++d.count_B;
        else if (x == 3) ++d.count_AB;
    }
    d.rho_AB = static_cast<double>(d.count_AB) / N;
    return d;
}

std::string death_reason_from_counts(const CountsAndDensity& d) {
    bool A_present = (d.count_A + d.count_AB) > 0;
    bool B_present = (d.count_B + d.count_AB) > 0;
    if (!A_present && !B_present) return "both_extinct";
    if (!A_present) return "A_extinct";
    if (!B_present) return "B_extinct";
    return "none";
}

void initialize_state(std::vector<unsigned char>& state, const InitialConditionConfig& cfg, std::mt19937_64& rng) {
    if (cfg.mode == InitialConditionMode::ALL_AB) {
        std::fill(state.begin(), state.end(), static_cast<unsigned char>(3));
        return;
    }

    std::fill(state.begin(), state.end(), static_cast<unsigned char>(0));
    int seed_count = std::max(1, static_cast<int>(std::round(N * cfg.ab_fraction)));
    seed_count = std::min(seed_count, N);

    std::vector<int> node_indices(N);
    std::iota(node_indices.begin(), node_indices.end(), 0);
    std::shuffle(node_indices.begin(), node_indices.end(), rng);
    for (int i = 0; i < seed_count; ++i) state[node_indices[i]] = 3;
}

double bounded_edge_probability(double p) {
    return std::clamp(p, 0.0, 1.0);
}

double infection_probability(double edge_prob, int infected_neighbors) {
    if (infected_neighbors <= 0) return 0.0;
    edge_prob = bounded_edge_probability(edge_prob);
    return 1.0 - std::pow(1.0 - edge_prob, infected_neighbors);
}

void assign_R_for_two_diseases(
    const std::vector<double>& R_values,
    const RAssignmentConfig& r_cfg,
    std::mt19937_64& rng,
    std::vector<double>& R_perm_A,
    std::vector<double>& R_perm_B
) {
    R_perm_A = R_values;
    std::shuffle(R_perm_A.begin(), R_perm_A.end(), rng);

    if (r_cfg.mode == RAssignmentMode::SHARED_R) {
        R_perm_B = R_perm_A;
    } else if (r_cfg.mode == RAssignmentMode::INDEPENDENT_R) {
        R_perm_B = R_values;
        std::shuffle(R_perm_B.begin(), R_perm_B.end(), rng);
    } else {
        std::vector<int> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            if (R_perm_A[lhs] == R_perm_A[rhs]) return lhs < rhs;
            return R_perm_A[lhs] < R_perm_A[rhs];
        });
        std::vector<double> sorted_R = R_values;
        std::sort(sorted_R.begin(), sorted_R.end());
        R_perm_B.assign(N, 0.0);
        for (int rank = 0; rank < N; ++rank) {
            R_perm_B[order[rank]] = sorted_R[N - 1 - rank];
        }
    }
}

// ===============================
// 任务构建
// ===============================
struct GroupMuInfo {
    std::string group;
    double mu_ext = std::numeric_limits<double>::quiet_NaN();
    double mu_out = std::numeric_limits<double>::quiet_NaN();
    double mu_mid = std::numeric_limits<double>::quiet_NaN();
    double mu_stable = std::numeric_limits<double>::quiet_NaN();
    double metric_ext = 0.0;
    double metric_out = 0.0;
    std::string metric_name_ext;
    std::string metric_name_out;
    fs::path avg_ext_path;
    fs::path avg_out_path;
};

struct CoreTask {
    double xi = TARGET_XI;
    std::string group;
    std::string mu_type;   // ext / mid / out / stable / common_stable
    std::string branch;    // extinction / outbreak
    double mu = 0.0;
    InitialConditionConfig init_cfg;
    RAssignmentConfig r_cfg;
    fs::path R_file_path;
    bool R_file_generated = false;
    fs::path output_dir;
    fs::path repeat_all_path;
    fs::path repeat_mean_path;
};

std::vector<std::string> experiment_groups() {
    return {"uniform_shared", "uniform_independent", "uniform_negative", "sigma0_shared"};
}

double median_of_values(std::vector<double> values) {
    if (values.empty()) throw std::runtime_error("Cannot compute median of empty vector.");
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::vector<GroupMuInfo> determine_group_mu_infos(double xi) {
    std::vector<GroupMuInfo> infos;
    std::string xi_token = "xi_" + token_from_double(xi);

    for (const auto& group : experiment_groups()) {
        GroupMuInfo info;
        info.group = group;
        info.avg_ext_path = fs::path(old_result_root_dir) / xi_token / group / "extinction" / "avg_all_mu.csv";
        info.avg_out_path = fs::path(old_result_root_dir) / xi_token / group / "outbreak" / "avg_all_mu.csv";

        if (!find_first_positive_mu(info.avg_ext_path, info.mu_ext, info.metric_ext, info.metric_name_ext)) {
            throw std::runtime_error("Cannot find mu_ext from: " + info.avg_ext_path.string());
        }
        if (!find_first_positive_mu(info.avg_out_path, info.mu_out, info.metric_out, info.metric_name_out)) {
            throw std::runtime_error("Cannot find mu_out from: " + info.avg_out_path.string());
        }

        info.mu_mid = round3((info.mu_ext + info.mu_out) / 2.0);
        info.mu_stable = round3(info.mu_out + STABLE_DELTA_MU);
        infos.push_back(info);
    }
    return infos;
}

double compute_R_star_AB(const std::vector<GroupMuInfo>& infos) {
    std::vector<double> critical_values;
    for (const auto& info : infos) {
        critical_values.push_back(info.mu_ext);
        critical_values.push_back(info.mu_out);
    }
    return round3(median_of_values(critical_values));
}

std::string scatter_base_file_name(const CoreTask& task) {
    return "xi" + token_from_double(task.xi)
        + "_" + task.group
        + "_" + task.branch
        + "_mu" + token_from_mu(task.mu);
}

std::string scatter_repeat_all_file_name(const CoreTask& task) {
    return scatter_base_file_name(task) + "_repeat_all.csv";
}

std::string scatter_repeat_mean_file_name(const CoreTask& task) {
    return scatter_base_file_name(task) + "_repeat_mean.csv";
}

std::vector<CoreTask> build_core_tasks(
    double xi,
    double R_star_AB,
    const std::vector<GroupMuInfo>& infos,
    double common_stable_mu
) {
    (void)R_star_AB;
    std::vector<CoreTask> tasks;
    fs::path xi_dir = fs::path(core_output_root_dir) / ("xi_" + token_from_double(xi));

    common_stable_mu = round3(common_stable_mu);

    for (const auto& info : infos) {
        std::vector<std::pair<std::string, double>> mu_items = {
            {"ext", info.mu_ext},
            {"mid", info.mu_mid},
            {"out", info.mu_out},
            {"stable", info.mu_stable},
            {"common_stable", common_stable_mu}
        };

        for (const auto& item : mu_items) {
            CoreTask task;
            task.xi = xi;
            task.group = info.group;
            task.mu_type = item.first;
            task.mu = round3(item.second);
            task.branch = branch_for_mu_type(task.mu_type);
            task.init_cfg = init_cfg_for_branch(task.branch);
            task.r_cfg = r_assignment_for_group(task.group);

            bool generated = false;
            task.R_file_path = ensure_R_file_for_mu(task.group, task.mu, generated);
            task.R_file_generated = generated;

            task.output_dir = xi_dir / ("mu_" + task.mu_type);
            task.repeat_all_path = task.output_dir / scatter_repeat_all_file_name(task);
            task.repeat_mean_path = task.output_dir / scatter_repeat_mean_file_name(task);
            tasks.push_back(task);
        }
    }
    return tasks;
}

// ===============================
// 模拟与核心计算
// ===============================
struct AttemptResult {
    bool success = false;
    int stop_time = -1;
    std::string status = "dead";
    std::string death_reason = "none";
    CountsAndDensity stop_density;
    std::vector<double> Xbar_AB_i;
    double rho_AB_global = 0.0;
};

AttemptResult run_one_core_attempt(
    const std::vector<double>& R_perm_A,
    const std::vector<double>& R_perm_B,
    double cooperativity_xi,
    const std::vector<std::vector<int>>& neighbors,
    const InitialConditionConfig& init_cfg,
    unsigned long long seed
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<double> lambdas_A(N);
    std::vector<double> lambdas_B(N);
    for (int i = 0; i < N; ++i) {
        lambdas_A[i] = R_perm_A[i] * RECOVERY_RATE / ER_MEAN_DEGREE;
        lambdas_B[i] = R_perm_B[i] * RECOVERY_RATE / ER_MEAN_DEGREE;
    }

    std::vector<unsigned char> state(N, 0);
    std::vector<unsigned char> new_state(N, 0);
    initialize_state(state, init_cfg, rng);

    CountsAndDensity d0 = count_state(state);
    if (!d0.both_diseases_present() && T_MAX > 0) {
        AttemptResult res;
        res.success = false;
        res.stop_time = 0;
        res.death_reason = death_reason_from_counts(d0);
        res.stop_density = d0;
        return res;
    }

    std::vector<int> AB_count_i(N, 0);
    int measured_steps = 0;

    for (int t = 1; t <= T_MAX; ++t) {
        std::fill(new_state.begin(), new_state.end(), 0);

        for (int i = 0; i < N; ++i) {
            const unsigned char current = state[i];
            const bool hasA = (current & 1) != 0;
            const bool hasB = (current & 2) != 0;

            int neighbors_with_A = 0;
            int neighbors_with_B = 0;
            for (int nb : neighbors[i]) {
                if ((state[nb] & 1) != 0) ++neighbors_with_A;
                if ((state[nb] & 2) != 0) ++neighbors_with_B;
            }

            bool nextA = hasA;
            bool nextB = hasB;
            if (hasA && uni01(rng) < RECOVERY_RATE) nextA = false;
            if (hasB && uni01(rng) < RECOVERY_RATE) nextB = false;

            if (!hasA && neighbors_with_A > 0) {
                double edge_prob_A = hasB ? cooperativity_xi * lambdas_A[i] : lambdas_A[i];
                if (uni01(rng) < infection_probability(edge_prob_A, neighbors_with_A)) nextA = true;
            }
            if (!hasB && neighbors_with_B > 0) {
                double edge_prob_B = hasA ? cooperativity_xi * lambdas_B[i] : lambdas_B[i];
                if (uni01(rng) < infection_probability(edge_prob_B, neighbors_with_B)) nextB = true;
            }

            unsigned char updated = 0;
            if (nextA) updated |= 1;
            if (nextB) updated |= 2;
            new_state[i] = updated;
        }
        state.swap(new_state);

        CountsAndDensity d = count_state(state);

        // 死亡判据：最终时间 T_MAX 之前，只要 A 或 B 任一疾病消失，就丢弃本次 attempt 并重跑同一个 mu。
        if (!d.both_diseases_present()) {
            AttemptResult res;
            res.success = false;
            res.stop_time = t;
            res.death_reason = death_reason_from_counts(d);
            res.stop_density = d;
            return res;
        }

        // 只统计弛豫后的 30000 步：t=10001,...,40000。
        if (t > T_RELAX) {
            ++measured_steps;
            for (int i = 0; i < N; ++i) {
                if (state[i] == 3) ++AB_count_i[i];
            }
        }
    }

    CountsAndDensity dfinal = count_state(state);

    AttemptResult res;
    res.success = true;
    res.stop_time = T_MAX;
    res.status = "success";
    res.death_reason = "none";
    res.stop_density = dfinal;
    res.Xbar_AB_i.assign(N, 0.0);

    double sum_xbar = 0.0;
    for (int i = 0; i < N; ++i) {
        res.Xbar_AB_i[i] = static_cast<double>(AB_count_i[i]) / static_cast<double>(measured_steps);
        sum_xbar += res.Xbar_AB_i[i];
    }
    res.rho_AB_global = sum_xbar / N;
    return res;
}


struct LocalRFields {
    std::vector<double> RA_Cu_mean;
    std::vector<double> RB_Cu_mean;
    std::vector<double> dA;
    std::vector<double> dB;
    std::vector<double> W_AB_R_u;
    std::vector<double> B_AB_u;
    double RA_Cu_mean_global = 0.0;
    double RB_Cu_mean_global = 0.0;
    double dA_mean_global = 0.0;
    double dB_mean_global = 0.0;
    double W_mean_global = 0.0;
    double B_mean_global = 0.0;
};

LocalRFields compute_local_R_fields(
    const std::vector<double>& R_perm_A,
    const std::vector<double>& R_perm_B,
    const std::vector<std::vector<int>>& core_neighborhoods,
    double R_star_AB
) {
    LocalRFields f;
    f.RA_Cu_mean.assign(N, 0.0);
    f.RB_Cu_mean.assign(N, 0.0);
    f.dA.assign(N, 0.0);
    f.dB.assign(N, 0.0);
    f.W_AB_R_u.assign(N, 0.0);
    f.B_AB_u.assign(N, 0.0);

    int valid_core_count = 0;
    for (int u = 0; u < N; ++u) {
        const auto& core = core_neighborhoods[u];
        if (!is_valid_core_neighborhood(core)) continue;
        ++valid_core_count;

        double RA_Cu = 0.0;
        double RB_Cu = 0.0;
        for (int node : core) {
            RA_Cu += R_perm_A[node];
            RB_Cu += R_perm_B[node];
        }
        RA_Cu /= static_cast<double>(core.size());
        RB_Cu /= static_cast<double>(core.size());

        double dA = RA_Cu - R_star_AB;
        double dB = RB_Cu - R_star_AB;
        double W_u = std::max(0.0, dA) * std::max(0.0, dB);
        double B_u = std::min(dA, dB);

        f.RA_Cu_mean[u] = RA_Cu;
        f.RB_Cu_mean[u] = RB_Cu;
        f.dA[u] = dA;
        f.dB[u] = dB;
        f.W_AB_R_u[u] = W_u;
        f.B_AB_u[u] = B_u;

        f.RA_Cu_mean_global += RA_Cu;
        f.RB_Cu_mean_global += RB_Cu;
        f.dA_mean_global += dA;
        f.dB_mean_global += dB;
        f.W_mean_global += W_u;
        f.B_mean_global += B_u;
    }

    if (valid_core_count <= 0) {
        throw std::runtime_error("No valid ER core centers: all radius-3 neighborhoods are smaller than MIN_CORE_SIZE.");
    }

    const double denom = static_cast<double>(valid_core_count);
    f.RA_Cu_mean_global /= denom;
    f.RB_Cu_mean_global /= denom;
    f.dA_mean_global /= denom;
    f.dB_mean_global /= denom;
    f.W_mean_global /= denom;
    f.B_mean_global /= denom;
    return f;
}

void compute_local_AB_fields(
    const std::vector<double>& Xbar_AB_i,
    const std::vector<std::vector<int>>& core_neighborhoods,
    std::vector<double>& rho_AB_Cu,
    std::vector<int>& I_AB_u
) {
    rho_AB_Cu.assign(N, 0.0);
    I_AB_u.assign(N, 0);

    for (int u = 0; u < N; ++u) {
        const auto& core = core_neighborhoods[u];
        if (!is_valid_core_neighborhood(core)) continue;

        double rho_Cu = 0.0;
        for (int node : core) rho_Cu += Xbar_AB_i[node];
        rho_Cu /= static_cast<double>(core.size());
        rho_AB_Cu[u] = rho_Cu;
        I_AB_u[u] = (rho_Cu > ETA_AB) ? 1 : 0;
    }
}

struct TaskRunSummary {
    std::string file_name;
    std::string repeat_all_file;
    std::string mu_type;
    std::string group;
    std::string branch;
    double mu = 0.0;
    double R_star_AB = 0.0;
    double eta_AB = ETA_AB;
    int window = CORE_RADIUS;
    int total_repeat_count = REPEAT_COUNT;
    int valid_repeat_count = 0;
    int failed_repeat_count = 0;
    int total_attempt_count = 0;
    int max_attempts_per_repeat = MAX_ATTEMPTS_PER_REPEAT;
    bool R_file_generated = false;
    std::string R_file;
    double RA_Cu_mean = 0.0;
    double RB_Cu_mean = 0.0;
    double dA_mean = 0.0;
    double dB_mean = 0.0;
    double W_AB_R_mean = 0.0;
    double B_AB_mean = 0.0;
    double P_AB_X_mean = 0.0;
    double rho_AB_global_mean = 0.0;
};

void append_attempt_log(
    const fs::path& log_path,
    const CoreTask& task,
    int repeat_index,
    int attempt,
    const AttemptResult& result
) {
#ifdef _OPENMP
#pragma omp critical(attempt_log_write)
#endif
    {
        bool new_file = !fs::exists(log_path);
        std::ofstream fout(log_path, std::ios::app);
        if (!fout.is_open()) throw std::runtime_error("Cannot write run_attempt_log.csv: " + log_path.string());
        if (new_file) {
            fout << "time,mu_type,group,branch,mu,repeat_index,attempt,status,death_time,death_reason,count_S,count_A,count_B,count_AB\n";
        }
        fout << current_time_string()
             << "," << task.mu_type
             << "," << task.group
             << "," << task.branch
             << "," << format_mu(task.mu)
             << "," << repeat_index
             << "," << attempt
             << "," << (result.success ? "success" : "dead")
             << "," << result.stop_time
             << "," << result.death_reason
             << "," << result.stop_density.count_S
             << "," << result.stop_density.count_A
             << "," << result.stop_density.count_B
             << "," << result.stop_density.count_AB
             << "\n";
    }
}

TaskRunSummary run_one_core_task_repeat10(
    const CoreTask& task,
    int task_index,
    int total_tasks,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<std::vector<int>>& core_neighborhoods,
    double R_star_AB,
    const fs::path& attempt_log_path
) {
    std::vector<double> R_values = load_R_values(task.R_file_path);

    // 一个 task 固定一套 R_A/R_B 节点分配；10 次 repeat 只改变传播随机过程。
    std::vector<double> fixed_R_perm_A;
    std::vector<double> fixed_R_perm_B;
    std::mt19937_64 r_assignment_rng(
        fixed_R_assignment_seed(task_index, task.group, task.mu)
    );
    assign_R_for_two_diseases(
        R_values,
        task.r_cfg,
        r_assignment_rng,
        fixed_R_perm_A,
        fixed_R_perm_B
    );

    LocalRFields local_R = compute_local_R_fields(
        fixed_R_perm_A,
        fixed_R_perm_B,
        core_neighborhoods,
        R_star_AB
    );

    const int valid_core_center_count = count_valid_core_centers(core_neighborhoods);
    if (valid_core_center_count <= 0) {
        throw std::runtime_error("No valid ER core centers for this task.");
    }

    fs::create_directories(task.output_dir);

    std::ofstream fout_all(task.repeat_all_path);
    if (!fout_all.is_open()) {
        throw std::runtime_error("Cannot write repeat_all file: " + task.repeat_all_path.string());
    }
    fout_all << "repeat_index,node,RA_Cu_mean,RB_Cu_mean,dA,dB,W_AB_R_u,B_AB_u,rho_AB_Cu,I_AB_u\n";
    fout_all << std::fixed << std::setprecision(12);

    std::vector<double> rho_sum(N, 0.0);
    std::vector<double> rho_sq_sum(N, 0.0);
    std::vector<double> I_sum(N, 0.0);
    int valid_repeat_count = 0;
    int failed_repeat_count = 0;
    int total_attempt_count = 0;
    double rho_AB_global_sum = 0.0;

    for (int repeat_index = 1; repeat_index <= REPEAT_COUNT; ++repeat_index) {
        bool repeat_success = false;
        AttemptResult success_result;

        for (int attempt = 1; attempt <= MAX_ATTEMPTS_PER_REPEAT; ++attempt) {
            ++total_attempt_count;
            unsigned long long seed = random_repeat_attempt_seed(task_index, repeat_index, attempt);

#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
            {
                std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                          << task.mu_type << "/" << task.group << "/" << task.branch
                          << ", mu=" << format_mu(task.mu)
                          << ", repeat=" << repeat_index << "/" << REPEAT_COUNT
                          << ", attempt=" << attempt << " start\n";
            }

            AttemptResult result = run_one_core_attempt(
                fixed_R_perm_A,
                fixed_R_perm_B,
                task.xi,
                neighbors,
                task.init_cfg,
                seed
            );

            append_attempt_log(attempt_log_path, task, repeat_index, attempt, result);

            if (result.success) {
                success_result = std::move(result);
                repeat_success = true;
#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
                {
                    std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                              << task.mu_type << "/" << task.group
                              << ", repeat=" << repeat_index
                              << " success after " << attempt << " attempt(s).\n";
                }
                break;
            }
        }

        if (!repeat_success) {
            ++failed_repeat_count;
#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
            {
                std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                          << task.mu_type << "/" << task.group
                          << ", repeat=" << repeat_index
                          << " failed after " << MAX_ATTEMPTS_PER_REPEAT
                          << " attempts; discard this repeat.\n";
            }
            continue;
        }

        ++valid_repeat_count;
        rho_AB_global_sum += success_result.rho_AB_global;

        std::vector<double> rho_AB_Cu;
        std::vector<int> I_AB_u;
        compute_local_AB_fields(
            success_result.Xbar_AB_i,
            core_neighborhoods,
            rho_AB_Cu,
            I_AB_u
        );

        for (int u = 0; u < N; ++u) {
            if (!is_valid_core_neighborhood(core_neighborhoods[u])) continue;

            rho_sum[u] += rho_AB_Cu[u];
            rho_sq_sum[u] += rho_AB_Cu[u] * rho_AB_Cu[u];
            I_sum[u] += static_cast<double>(I_AB_u[u]);

            fout_all << repeat_index << ","
                     << u << ","
                     << local_R.RA_Cu_mean[u] << ","
                     << local_R.RB_Cu_mean[u] << ","
                     << local_R.dA[u] << ","
                     << local_R.dB[u] << ","
                     << local_R.W_AB_R_u[u] << ","
                     << local_R.B_AB_u[u] << ","
                     << rho_AB_Cu[u] << ","
                     << I_AB_u[u] << "\n";
        }
    }

    std::ofstream fout_mean(task.repeat_mean_path);
    if (!fout_mean.is_open()) {
        throw std::runtime_error("Cannot write repeat_mean file: " + task.repeat_mean_path.string());
    }
    fout_mean << "node,RA_Cu_mean,RB_Cu_mean,dA,dB,W_AB_R_u,B_AB_u,rho_AB_Cu_mean,rho_AB_Cu_std,I_AB_u_mean,valid_repeat_count,failed_repeat_count,total_repeat_count\n";
    fout_mean << std::fixed << std::setprecision(12);

    double P_AB_X_mean_sum = 0.0;
    for (int u = 0; u < N; ++u) {
        if (!is_valid_core_neighborhood(core_neighborhoods[u])) continue;

        double rho_mean = 0.0;
        double rho_std = 0.0;
        double I_mean = 0.0;

        if (valid_repeat_count > 0) {
            rho_mean = rho_sum[u] / static_cast<double>(valid_repeat_count);
            double mean_sq = rho_sq_sum[u] / static_cast<double>(valid_repeat_count);
            double var = std::max(0.0, mean_sq - rho_mean * rho_mean);
            rho_std = std::sqrt(var);
            I_mean = I_sum[u] / static_cast<double>(valid_repeat_count);
        }
        P_AB_X_mean_sum += I_mean;

        fout_mean << u << ","
                  << local_R.RA_Cu_mean[u] << ","
                  << local_R.RB_Cu_mean[u] << ","
                  << local_R.dA[u] << ","
                  << local_R.dB[u] << ","
                  << local_R.W_AB_R_u[u] << ","
                  << local_R.B_AB_u[u] << ","
                  << rho_mean << ","
                  << rho_std << ","
                  << I_mean << ","
                  << valid_repeat_count << ","
                  << failed_repeat_count << ","
                  << REPEAT_COUNT << "\n";
    }

    TaskRunSummary summary;
    summary.file_name = task.repeat_mean_path.string();
    summary.repeat_all_file = task.repeat_all_path.string();
    summary.mu_type = task.mu_type;
    summary.group = task.group;
    summary.branch = task.branch;
    summary.mu = task.mu;
    summary.R_star_AB = R_star_AB;
    summary.eta_AB = ETA_AB;
    summary.window = CORE_RADIUS;
    summary.total_repeat_count = REPEAT_COUNT;
    summary.valid_repeat_count = valid_repeat_count;
    summary.failed_repeat_count = failed_repeat_count;
    summary.total_attempt_count = total_attempt_count;
    summary.max_attempts_per_repeat = MAX_ATTEMPTS_PER_REPEAT;
    summary.R_file_generated = task.R_file_generated;
    summary.R_file = task.R_file_path.string();
    summary.RA_Cu_mean = local_R.RA_Cu_mean_global;
    summary.RB_Cu_mean = local_R.RB_Cu_mean_global;
    summary.dA_mean = local_R.dA_mean_global;
    summary.dB_mean = local_R.dB_mean_global;
    summary.W_AB_R_mean = local_R.W_mean_global;
    summary.B_AB_mean = local_R.B_mean_global;
    summary.P_AB_X_mean = P_AB_X_mean_sum / static_cast<double>(valid_core_center_count);
    summary.rho_AB_global_mean = valid_repeat_count > 0
        ? rho_AB_global_sum / static_cast<double>(valid_repeat_count)
        : 0.0;

#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
    {
        std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] finished: "
                  << task.mu_type << "/" << task.group << "/" << task.branch
                  << ", mu=" << format_mu(task.mu)
                  << ", valid_repeat=" << valid_repeat_count
                  << ", failed_repeat=" << failed_repeat_count
                  << ". Mean output: " << task.repeat_mean_path.string() << "\n";
    }

    return summary;
}

// ===============================
// 输出配置与汇总表
// ===============================
void write_R_star_file(
    const fs::path& xi_dir,
    double R_star_AB,
    double common_stable_mu
) {
    fs::create_directories(xi_dir);
    fs::path path = xi_dir / "R_star_AB.txt";
    std::ofstream fout(path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write R_star_AB.txt: " + path.string());
    fout << "xi = " << format_sigma(TARGET_XI) << "\n";
    fout << "network = simple undirected ER G(N,M)\n";
    fout << "N = " << N << "\n";
    fout << "ER_mean_degree = " << ER_MEAN_DEGREE << "\n";
    fout << "ER_network_seed = " << ER_NETWORK_SEED << "\n";
    fout << "core_neighborhood_method = BFS fixed topological radius\n";
    fout << "window = " << CORE_RADIUS << "\n";
    fout << "minimum_valid_core_size = " << MIN_CORE_SIZE << "\n";
    fout << "eta_AB = " << std::fixed << std::setprecision(6) << ETA_AB << "\n";
    fout << "R_star_AB = " << std::fixed << std::setprecision(6) << R_star_AB << "\n";
    fout << "R_star_AB_source = median of mu_ext and mu_out of four ER groups\n";
    fout << "common_stable_mu = " << std::fixed << std::setprecision(6) << common_stable_mu << "\n";
    fout << "REPEAT_COUNT = " << REPEAT_COUNT << "\n";
    fout << "MAX_ATTEMPTS_PER_REPEAT = " << MAX_ATTEMPTS_PER_REPEAT << "\n";
    fout << "T_RELAX = " << T_RELAX << "\n";
    fout << "T_MEASURE = " << T_MEASURE << "\n";
    fout << "T_MAX = " << T_MAX << "\n";
}

void write_experiment_config(
    const fs::path& xi_dir,
    const std::vector<GroupMuInfo>& infos,
    const std::vector<CoreTask>& tasks,
    double R_star_AB
) {
    fs::create_directories(xi_dir);
    fs::path path = xi_dir / "core_experiment_config.csv";
    std::ofstream fout(path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write core_experiment_config.csv: " + path.string());

    fout << "group,mu_type,branch,mu,target_reason,R_star_AB,eta_AB,window,R_file,R_file_generated,metric_used_ext,metric_used_out,avg_ext_path,avg_out_path\n";

    auto find_info = [&](const std::string& group) -> const GroupMuInfo& {
        for (const auto& info : infos) if (info.group == group) return info;
        throw std::runtime_error("Group info not found: " + group);
    };

    for (const auto& task : tasks) {
        const auto& info = find_info(task.group);
        std::string reason;
        if (task.mu_type == "ext") reason = "first positive extinction point";
        else if (task.mu_type == "mid") reason = "round3 midpoint of mu_ext and mu_out";
        else if (task.mu_type == "out") reason = "first positive outbreak point";
        else if (task.mu_type == "stable") reason = "round3 mu_out plus stable delta";
        else if (task.mu_type == "common_stable") reason = "common stable mu shared by all groups";
        else reason = "unknown";

        fout << task.group
             << "," << task.mu_type
             << "," << task.branch
             << "," << format_mu(task.mu)
             << "," << reason
             << "," << std::fixed << std::setprecision(6) << R_star_AB
             << "," << ETA_AB
             << "," << CORE_RADIUS
             << "," << task.R_file_path.string()
             << "," << (task.R_file_generated ? 1 : 0)
             << "," << info.metric_name_ext
             << "," << info.metric_name_out
             << "," << info.avg_ext_path.string()
             << "," << info.avg_out_path.string()
             << "\n";
    }
}

void write_core_metrics_summary(
    const fs::path& xi_dir,
    const std::vector<TaskRunSummary>& summaries
) {
    fs::path path = xi_dir / "core_metrics_summary.csv";
    std::ofstream fout(path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write core_metrics_summary.csv: " + path.string());

    fout << "file_name,repeat_all_file,mu_type,group,branch,mu,R_star_AB,eta_AB,window,total_repeat_count,valid_repeat_count,failed_repeat_count,total_attempt_count,max_attempts_per_repeat,R_file_generated,R_file,RA_Cu_mean,RB_Cu_mean,dA_mean,dB_mean,W_AB_R_mean,B_AB_mean,P_AB_X_mean,rho_AB_global_mean\n";
    fout << std::fixed << std::setprecision(12);

    for (const auto& s : summaries) {
        fout << s.file_name
             << "," << s.repeat_all_file
             << "," << s.mu_type
             << "," << s.group
             << "," << s.branch
             << "," << format_mu(s.mu)
             << "," << s.R_star_AB
             << "," << s.eta_AB
             << "," << s.window
             << "," << s.total_repeat_count
             << "," << s.valid_repeat_count
             << "," << s.failed_repeat_count
             << "," << s.total_attempt_count
             << "," << s.max_attempts_per_repeat
             << "," << (s.R_file_generated ? 1 : 0)
             << "," << s.R_file
             << "," << s.RA_Cu_mean
             << "," << s.RB_Cu_mean
             << "," << s.dA_mean
             << "," << s.dB_mean
             << "," << s.W_AB_R_mean
             << "," << s.B_AB_mean
             << "," << s.P_AB_X_mean
             << "," << s.rho_AB_global_mean
             << "\n";
    }
}

int detect_worker_count() {
    const std::vector<std::string> env_names = {
        "SIS_CORE_WORKERS",
        "SIS_SPACE_WORKERS",
        "SIS_CPU_WORKERS",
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
            int v = std::stoi(std::string(raw));
            if (v > 0) return v;
        } catch (...) {}
    }
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw > 0) return static_cast<int>(hw);
#ifdef _OPENMP
    int omp_threads = omp_get_max_threads();
    if (omp_threads > 0) return omp_threads;
#endif
    return 1;
}



double ask_common_stable_mu() {
    std::cout << "\nPlease input common stable mu for all groups [default "
              << format_mu(DEFAULT_COMMON_STABLE_MU) << "]: ";
    std::string line;
    std::getline(std::cin, line);
    line = trim(line);
    if (line.empty()) return round3(DEFAULT_COMMON_STABLE_MU);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::stringstream ss(line);
    double value = DEFAULT_COMMON_STABLE_MU;
    if (!(ss >> value) || !std::isfinite(value)) {
        std::cout << "[WARNING] Invalid input. Use default common stable mu = "
                  << format_mu(DEFAULT_COMMON_STABLE_MU) << "\n";
        return round3(DEFAULT_COMMON_STABLE_MU);
    }
    return round3(value);
}


int ask_worker_count(int detected_workers, int task_count) {
    int default_workers = std::max(1, std::min({DEFAULT_WORKER_COUNT, detected_workers, task_count}));
    std::cout << "Please input parallel worker count [default " << default_workers << "]: ";
    std::string line;
    std::getline(std::cin, line);
    line = trim(line);
    int requested = default_workers;
    if (!line.empty()) {
        try {
            requested = std::stoi(line);
        } catch (...) {
            std::cout << "[WARNING] Invalid worker input. Use default workers = " << default_workers << "\n";
            requested = default_workers;
        }
    }
    if (requested <= 0) requested = default_workers;
    int workers = std::max(1, std::min({requested, detected_workers, task_count}));
    if (workers < requested) {
        std::cout << "[WARNING] Requested workers=" << requested
                  << " adjusted to " << workers
                  << " because detected_workers=" << detected_workers
                  << ", task_count=" << task_count << ".\n";
    }
    return workers;
}

int main() {
    configure_console_encoding();

    try {
        if (CORE_RADIUS < 0) {
            throw std::runtime_error("CORE_RADIUS must be non-negative.");
        }
        if (MIN_CORE_SIZE <= 0) {
            throw std::runtime_error("MIN_CORE_SIZE must be positive.");
        }
        fs::create_directories(core_output_root_dir);
        fs::path xi_dir =
            fs::path(core_output_root_dir)
            / ("xi_" + token_from_double(TARGET_XI));
        fs::create_directories(xi_dir);

        std::cout << "SIS-2R ER radius-3 core-scatter experiment\n";
        std::cout << "xi = " << format_sigma(TARGET_XI) << "\n";
        std::cout << "Network: fixed simple undirected ER G(N,M), N=" << N
                  << ", target mean degree=" << ER_MEAN_DEGREE
                  << ", seed=" << ER_NETWORK_SEED << "\n";
        std::cout << "T_RELAX=" << T_RELAX
                  << ", T_MEASURE=" << T_MEASURE
                  << ", T_MAX=" << T_MAX << "\n";
        std::cout << "ER core neighborhood: fixed BFS radius = "
                  << CORE_RADIUS << ", minimum valid size = "
                  << MIN_CORE_SIZE << ".\n";
        std::cout << "Core statistics use the same indicators as the lattice version.\n";
        std::cout << "Actual core threshold: rho_AB_Cu > "
                  << ETA_AB << "\n";
        std::cout << "Read old ER avg tables from: "
                  << fs::absolute(old_result_root_dir).string() << "\n";
        std::cout << "Write ER core outputs to: "
                  << fs::absolute(core_output_root_dir).string() << "\n";
        std::cout << "Repeat rule: each task fixes one ER network and one "
                  << "R_A/R_B assignment, runs " << REPEAT_COUNT
                  << " successful-repeat targets; each repeat has at most "
                  << MAX_ATTEMPTS_PER_REPEAT
                  << " attempts. Failed repeats are discarded.\n";

        double common_stable_mu = ask_common_stable_mu();
        std::cout << "Common stable mu used by all groups: "
                  << format_mu(common_stable_mu) << "\n";

        // 与 SIS_2R_xi.cpp 相同的固定 ER 网络。
        std::mt19937_64 network_rng(ER_NETWORK_SEED);
        auto neighbors =
            build_er_neighbors(N, ER_MEAN_DEGREE, network_rng);
        NetworkStats network_stats = compute_network_stats(neighbors);

        std::cout << "\nER network statistics:\n";
        std::cout << "  edges = " << network_stats.edge_count << "\n";
        std::cout << "  actual mean degree = "
                  << network_stats.average_degree << "\n";
        std::cout << "  min degree = " << network_stats.min_degree
                  << ", max degree = " << network_stats.max_degree << "\n";
        std::cout << "  isolated nodes = "
                  << network_stats.isolated_count << "\n";
        std::cout << "  connected components = "
                  << network_stats.component_count << "\n";
        std::cout << "  largest component size = "
                  << network_stats.largest_component_size << "\n";

        auto core_neighborhoods =
            build_er_core_neighborhoods(neighbors);

        int valid_core_center_count = 0;
        int invalid_core_center_count = 0;
        int min_observed_core_size = N;
        int max_observed_core_size = 0;
        long long core_size_sum = 0;
        long long valid_core_size_sum = 0;

        for (const auto& core : core_neighborhoods) {
            int size = static_cast<int>(core.size());
            core_size_sum += size;
            min_observed_core_size = std::min(min_observed_core_size, size);
            max_observed_core_size = std::max(max_observed_core_size, size);
            if (is_valid_core_neighborhood(core)) {
                ++valid_core_center_count;
                valid_core_size_sum += size;
            } else {
                ++invalid_core_center_count;
            }
        }

        std::cout << "\nER radius-" << CORE_RADIUS
                  << " neighborhood statistics:\n";
        std::cout << "  valid core centers (size >= " << MIN_CORE_SIZE
                  << ") = " << valid_core_center_count << "/" << N << "\n";
        std::cout << "  excluded small-neighborhood centers = "
                  << invalid_core_center_count << "\n";
        std::cout << "  observed neighborhood size range = ["
                  << min_observed_core_size << ", " << max_observed_core_size << "]\n";
        std::cout << "  mean neighborhood size over all centers = "
                  << static_cast<double>(core_size_sum) / N << "\n";
        if (valid_core_center_count > 0) {
            std::cout << "  mean neighborhood size over valid centers = "
                      << static_cast<double>(valid_core_size_sum)
                         / static_cast<double>(valid_core_center_count)
                      << "\n";
        }

        write_network_files(
            xi_dir,
            neighbors,
            network_stats
        );
        write_core_neighborhood_summary(
            xi_dir,
            core_neighborhoods
        );

        std::cout << "\nDetermine ER target mu values...\n";
        std::vector<GroupMuInfo> infos =
            determine_group_mu_infos(TARGET_XI);

        for (const auto& info : infos) {
            std::cout << "  " << info.group
                      << ": mu_ext=" << format_mu(info.mu_ext)
                      << ", mu_mid=" << format_mu(info.mu_mid)
                      << ", mu_out=" << format_mu(info.mu_out)
                      << ", mu_stable=" << format_mu(info.mu_stable)
                      << ", mu_common_stable="
                      << format_mu(common_stable_mu)
                      << "\n";
        }

        double R_star_AB = compute_R_star_AB(infos);
        std::cout << "Unified R_star_AB = "
                  << format_mu(R_star_AB) << "\n";

        std::vector<CoreTask> tasks = build_core_tasks(
            TARGET_XI,
            R_star_AB,
            infos,
            common_stable_mu
        );

        write_R_star_file(
            xi_dir,
            R_star_AB,
            common_stable_mu
        );
        write_experiment_config(
            xi_dir,
            infos,
            tasks,
            R_star_AB
        );

        std::cout << "Runnable core tasks: "
                  << tasks.size() << "\n";
        for (size_t i = 0; i < tasks.size(); ++i) {
            std::cout << "  " << (i + 1) << ". "
                      << tasks[i].mu_type << "/"
                      << tasks[i].group << "/"
                      << tasks[i].branch
                      << ", mu=" << format_mu(tasks[i].mu)
                      << ", R_file="
                      << tasks[i].R_file_path.string()
                      << (tasks[i].R_file_generated
                              ? " [generated]"
                              : "")
                      << "\n";
        }

        fs::path attempt_log_path =
            xi_dir / "run_attempt_log.csv";
        if (fs::exists(attempt_log_path)) {
            fs::remove(attempt_log_path);
        }

        int detected_workers = detect_worker_count();
        int workers = ask_worker_count(
            detected_workers,
            static_cast<int>(tasks.size())
        );

        std::cout << "Parallel rule: detected_workers="
                  << detected_workers
                  << ", selected_workers=" << workers << "\n";

        std::vector<TaskRunSummary> summaries(tasks.size());

#ifdef _OPENMP
        omp_set_num_threads(workers);
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
        for (int i = 0;
             i < static_cast<int>(tasks.size());
             ++i) {
            summaries[i] = run_one_core_task_repeat10(
                tasks[i],
                i,
                static_cast<int>(tasks.size()),
                neighbors,
                core_neighborhoods,
                R_star_AB,
                attempt_log_path
            );
        }

        write_core_metrics_summary(
            xi_dir,
            summaries
        );

        std::cout << "\nAll ER radius-3 core-scatter tasks completed.\n";
        std::cout << "Summary: "
                  << (xi_dir / "core_metrics_summary.csv").string()
                  << "\n";
        std::cout << "Attempt log: "
                  << attempt_log_path.string() << "\n";
        std::cout << "Network edges: "
                  << (xi_dir / "er_network_edges.csv").string()
                  << "\n";
        std::cout << "Core neighborhoods: "
                  << (xi_dir / "er_core_neighborhoods.csv").string()
                  << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Program error: "
                  << e.what() << "\n";
        return 1;
    }

    return 0;
}
